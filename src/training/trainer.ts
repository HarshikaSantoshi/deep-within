import { budget, distribution, features, moments, traceBytes, type Checkpoint } from './trace';
import { lossIssue } from './loss';
import * as tf from '@tensorflow/tfjs';
import { checkResourceLimits, hashSeed, inferArchitecture, ModelRuntime, mulberry32 } from '../engine';
import { createInputLayer, createLayerNode } from '../lib/layerDefaults';
import { trainingConfigSchema, type Architecture, type DatasetBundle, type DatasetSample,
  type WeightsFile, type DatasetManifest, type TrainingConfig, type TrainingStatus } from '../types';

export function digitModel(seed: number, data?: DatasetManifest): Architecture {
  const [height,width,channels]=data?.imageShape ?? [28,28,1];
  const now = new Date().toISOString();
  const layers = [createInputLayer(height, width, channels as 1|3)];
  const conv = createLayerNode('conv2d', layers);
  if (conv.type === 'conv2d') {
    conv.config.kernelSize = [5, 5];
    conv.config.strides = [2, 2];
    conv.config.padding = Math.min(height,width)<7?'same':'valid';
  }
  layers.push(conv);
  for (const type of ['relu', 'maxPool2d', 'flatten', 'dense'] as const) layers.push(createLayerNode(type, layers));
  const pool=layers.find(l=>l.type==='maxPool2d');
  if (pool && Math.min(height,width)<3) pool.config.padding='same';
  const last=layers.at(-1);
  if (last?.type==='dense') last.config.units=data?.numClasses ?? 10;
  return { schemaVersion: 1, id: (data?.id ?? 'mnist')+'-cnn', name: (data?.title ?? 'MNIST')+' · Compact CNN', seed, layers, createdAt: now, updatedAt: now };
}

export function estimate(config:TrainingConfig, model=digitModel(config.seed), data?:DatasetManifest) {
  const report=inferArchitecture(model);
  const guard=checkResourceLimits(model,report,{training:true,batchSize:config.batchSize});
  const issues=[...report.issues,...guard.issues];
  const block=(message:string)=>issues.push({severity:'error' as const,code:'INCOMPATIBLE_CLASSIFIER',message,layerId:null});
  const expected=data?.imageShape??[28,28,1];
  if (report.layers[0]?.outputShape.join()!==expected.join()) block('Expected input '+expected.join(' × ')+'. Edit the input in Architect or change dataset settings.');
  if (report.outputShape?.length!==1 || report.outputShape[0]!== (data?.numClasses??10))
    block('Expected a flat output with '+(data?.numClasses??10)+' classes. Check Flatten and the final Dense units.');
  if (!report.totals.trainable) block('This architecture has no trainable parameters.');
  const loss=lossIssue(model);
  if(loss)block(loss);
  const activationBytes=report.layers.reduce((n,l)=>n+4*config.batchSize*l.outputShape.reduce((a,b)=>a*b,1),0);
  const working=guard.estimate.estimatedWorkingBytes+2*activationBytes+guard.estimate.parameterBytes;
  if (working>384*1024*1024) block('Training working set exceeds 384 MiB. Reduce the batch size or network.');
  return {issues,ok:!issues.some(i=>i.severity==='error'),estimate:{...guard.estimate,estimatedWorkingBytes:working}};
}

function optimizer(c: TrainingConfig): tf.Optimizer {
  switch (c.optimizer) {
    case 'adam': return tf.train.adam(c.learningRate);
    case 'sgd': return tf.train.sgd(c.learningRate);
    case 'rmsprop': return tf.train.rmsprop(c.learningRate);
    case 'momentum': return tf.train.momentum(c.learningRate, c.momentum ?? 0.9);
  }
}

function shuffle(pool: DatasetSample[], seed: number) {
  const result = pool.slice();
  const random = mulberry32(seed);
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [result[i], result[j]] = [result[j]!, result[i]!];
  }
  return result;
}

interface Scores { loss: number; accuracy: number }
export interface Point extends Scores {
  epoch: number;
  step: number;
  validation?: Scores;
}

export interface Progress {
  status: TrainingStatus;
  stage: 'train' | 'val' | 'test';
  done: number;
  total: number;
  epoch: number;
  step: number;
  points: Point[];
  test?: Scores;
  error?: string;
  gradientNorm?: number;
  trainMs?: number;
}

export function initial(): Progress {
  return { status: 'idle', stage: 'train', done: 0, total: 0, epoch: 0, step: 0, points: [] };
}

export class Trainer {
  readonly runtime: ModelRuntime;
  readonly history: Checkpoint[]=[];
  adamEpsilon?:number;
  private probe?:Float32Array;
  readonly before: Float32Array;
  readonly config: TrainingConfig;
  private state = initial();
  private wake?: () => void;
  private disposed = false;

  readonly featureId:string;
  readonly weightName:string;
  readonly classes:number;
  readonly startSource:string;
  constructor(settings: TrainingConfig, private emit: (progress: Progress) => void,
    model=digitModel(settings.seed), data?:DatasetManifest, initialWeights?:WeightsFile) {
    this.config = trainingConfigSchema.parse(settings);
    const check = estimate(this.config,model,data);
    if (!check.ok) throw Error(check.issues.map(i => i.message).join(' '));
    this.classes=data?.numClasses??10;
    this.runtime = new ModelRuntime(model);
    try {
      if (initialWeights) {
        if(initialWeights.architectureFingerprint!==this.runtime.fingerprint) throw Error('Saved weights do not match this model.');
        this.runtime.weights.applySnapshot(initialWeights.parameters);
      }
      this.startSource=initialWeights?(initialWeights.parameters.some(w=>w.origin==='trained')?'Learned checkpoint':'Saved parameters'):'Seeded initialization';
      const records=this.runtime.weights.list();
      const first=records.find(w=>w.kind==='kernel')??records.find(w=>w.trainable)!;
      this.featureId=first.layerId;
      this.weightName=first.name;
      this.before = this.kernel();
    } catch (error) {
      this.runtime.dispose();
      throw error;
    }
  }

  kernel() { return this.runtime.weights.getValues(this.featureId, this.weightName); }

  private publish(status: TrainingStatus = this.state.status) {
    this.state.status = status;
    if (!this.disposed) this.emit({ ...this.state, points: this.state.points.slice() });
  }

  pause() { if (this.state.status === 'running') this.publish('paused'); }
  resume() {
    if (this.state.status !== 'paused') return;
    this.publish('running');
    this.wake?.();
  }
  stop() {
    if (['running', 'paused'].includes(this.state.status)) {
      this.publish('stopping');
      this.wake?.();
    }
  }
  dispose() {
    this.disposed = true;
    this.stop();
    this.runtime.dispose();
    this.history.length=0;
    this.probe=undefined;
  }

  predict(pixels: Float32Array, capture = false) {
    const input = tf.tensor4d(pixels, [1, ...this.runtime.inputShape]);
    try {
      const pass = this.runtime.forward(input, { capture: capture ? [this.featureId] : 'none' });
      try {
        const probabilities = tf.tidy(() => Array.from((this.runtime.architecture.layers.at(-1)?.type==='softmax'?pass.output:tf.softmax(pass.output)).dataSync()));
        if (!probabilities.every(Number.isFinite)) throw Error('Invalid predictions. Reset and lower the learning rate.');
        return { probabilities, activation: pass.snapshots.get(this.featureId) };
      } finally { pass.dispose(); }
    } finally { input.dispose(); }
  }

  private batch(samples: DatasetSample[], opt?: tf.Optimizer, frame?:Checkpoint): Scores {
    const size=this.runtime.inputShape.reduce((a,b)=>a*b,1);
    const pixels = new Float32Array(samples.length * size);
    samples.forEach((s, i) => pixels.set(s.pixels, i * size));
    const labels = samples.map(s => s.label);
    return tf.tidy(() => {
      const input = tf.tensor4d(pixels, [samples.length, ...this.runtime.inputShape]);
      if (!opt) {
        const pass = this.runtime.forward(input, { logits: true });
        try {
          const targets = tf.tensor1d(labels, 'int32');
          const loss = tf.losses.softmaxCrossEntropy(tf.oneHot(targets, this.classes), pass.output);
          return { loss: loss.dataSync()[0]!, accuracy: pass.output.argMax(1).equal(targets).cast('float32').mean().dataSync()[0]! };
        } finally { pass.dispose(); }
      }
      const result = this.runtime.lossAndGradients(input, labels, {
        rngSeed: hashSeed(this.config.seed, this.state.step),
        onActivationGradient:frame?(layerId,dy)=>{
          frame.signals.push({layerId,shape:dy.shape.slice(),...distribution(dy.dataSync())});
        }:undefined,
      });
      try {
        const loss = result.loss.dataSync()[0]!, accuracy = result.accuracy.dataSync()[0]!;
        const gradient = result.gradients.find(g => g.layerId === this.featureId && g.name === this.weightName)!;
        this.state.gradientNorm = tf.norm(gradient.grad).dataSync()[0]!;
        if (!Number.isFinite(loss + this.state.gradientNorm)) throw Error('Training diverged. Reset and lower the learning rate.');
        if(frame){
          frame.loss=loss;
          frame.changes=result.gradients.map(({layerId,name,variableName,grad})=>{
            const gradient=new Float32Array(grad.dataSync());
            const before=this.runtime.weights.getValues(layerId,name);
            return {layerId,name,variable:variableName,before,after:before,gradient,shape:grad.shape.slice(),...distribution(gradient)};
          });
          if(frame.changes.some(c=>c.invalid))throw Error('Non-finite parameter gradient. Lower the learning rate.');
        }
        opt.applyGradients(result.gradsByName);
        if(frame)for(const c of frame.changes)c.after=this.runtime.weights.getValues(c.layerId,c.name);
        for (const g of result.gradients) this.runtime.weights.markTrained(g.layerId, g.name);
        this.state.step++;
        return { loss, accuracy };
      } finally { result.dispose(); }
    });
  }

  private async canContinue() {
    while (this.state.status === 'paused') {
      await new Promise<void>(resolve => { this.wake = resolve; });
      this.wake = undefined;
    }
    return !this.disposed && this.state.status !== 'stopping';
  }

  private async split(stage: Progress['stage'], samples: DatasetSample[], opt?: tf.Optimizer) {
    const p = this.state;
    const { batchSize } = this.config;
    p.stage = stage;
    p.total = samples.length;
    p.done = 0;
    let loss = 0, correct = 0;
    // Bound the number of chart points even for batch size one.
    const interval = Math.ceil(samples.length / batchSize / 30);
    let last = performance.now();
    for (let i = 0; i < samples.length; i += batchSize) {
      if (this.disposed || p.status === 'stopping') return null;
      const chunk = samples.slice(i, i + batchSize);
      const started=performance.now();
      const steps=Math.ceil(samples.length/batchSize);
      const next=p.step+1;
      const period=Math.ceil(steps*this.config.epochs/16);
      const capture=opt && (next===1 || next%period===0 || next===steps*this.config.epochs ||
        (this.config.epochs<=12 && next%steps===0));
      const previous=this.history.at(-1);
      const frame:Checkpoint|undefined=capture?{
        step:next,epoch:p.epoch,batch:chunk.length,loss:0,signals:[],changes:[],
        before:previous?.step===next-1?previous.after:features(this.runtime,this.probe!),after:{},
      }:undefined;
      const score = this.batch(chunk, opt, frame);
      if(frame&&opt){
        if(this.config.optimizer==='adam')await moments(opt,frame.changes);
        if(this.disposed)return null;
        frame.after=features(this.runtime,this.probe!);
        this.history.push(frame);
        while(this.history.length>16 || this.history.reduce((n,f)=>n+traceBytes(f),0)>budget){
          this.history.splice(this.history.length>2?1:0,1);
        }
      }
      if(opt)p.trainMs=(p.trainMs??0)+performance.now()-started;
      if (!Number.isFinite(score.loss + score.accuracy)) throw Error('Non-finite metrics. Reset and lower the learning rate.');
      loss += score.loss * chunk.length;
      correct += score.accuracy * chunk.length;
      p.done += chunk.length;
      const end = p.done === samples.length;
      if (opt && (end || (i / batchSize) % interval === 0)) {
        p.points.push({ epoch: p.epoch, step: p.step, loss: loss / p.done, accuracy: correct / p.done });
      }
      if (end || performance.now() - last >= 80 || (p.step === 1 && opt)) {
        this.publish();
        await new Promise(resolve => setTimeout(resolve, 8));
        if (!await this.canContinue()) return null;
        last = performance.now();
      }
    }
    return { loss: loss / p.done, accuracy: correct / p.done };
  }

  async run({ splits,manifest }: DatasetBundle) {
    if (this.disposed || this.state.status !== 'idle') return;
    const p = this.state, c = this.config;
    const pool = splits.train.slice(0, Math.max(1, Math.floor(splits.train.length * (c.trainSubsetFraction ?? 1))));
    let opt: tf.Optimizer | undefined;
    try {
      if (manifest.id!==c.dataset || manifest.imageShape.join()!==this.runtime.inputShape.join() || manifest.numClasses!==this.classes)
        throw Error('Dataset and model are incompatible.');
      for(const split of Object.values(splits)) {
        if (!split.length || split.some(s=>!Number.isInteger(s.label)||s.label<0||s.label>=this.classes||s.pixels.length!==this.runtime.inputShape.reduce((a,b)=>a*b,1)))
          throw Error('Invalid image dimensions or class labels.');
      }
      this.probe=splits.val[0]!.pixels;
      if(c.optimizer==='adam')this.adamEpsilon=tf.backend().epsilon();
      opt = optimizer(c);
      this.publish('running');
      for (let epoch = 1; epoch <= c.epochs; epoch++) {
        p.epoch = epoch;
        if (!await this.split('train', shuffle(pool, hashSeed(c.seed, epoch)), opt)) return;
        const validation = await this.split('val', splits.val);
        if (!validation) return;
        const i = p.points.length - 1;
        p.points[i] = { ...p.points[i]!, validation };
        this.publish();
      }
      const test = await this.split('test', splits.test);
      if (test) p.test = test;
    } catch (error) {
      p.error = error instanceof Error ? error.message : String(error);
    } finally {
      opt?.dispose();
      // TF.js 4.22 Momentum releases slots but skips its inherited SGD scalar.
      if (opt && c.optimizer === 'momentum') tf.SGDOptimizer.prototype.dispose.call(opt);
      this.publish(p.error ? 'error' : p.status === 'stopping' ? 'stopped' : 'completed');
    }
  }
}
