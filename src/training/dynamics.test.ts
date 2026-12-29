// @vitest-environment node
import { compare } from './compare';
import * as tf from '@tensorflow/tfjs';
import { expect, it, beforeAll } from 'vitest';
import { ModelRuntime } from '../engine';
import { activationNode, bnNode, convNode, denseNode, dropoutNode, ensureCpuBackend,
  flattenNode, inputNode, makeArchitecture, softmaxNode } from '../engine/testUtils';
import { createExperimentSession, createExperimentTabs } from '../state/experimentSession';
import { defaults, prepare, loadDataset } from './datasets';
import { initial, Trainer } from './trainer';
import { budget, diagnosis, distribution, traceBytes } from './trace';

beforeAll(ensureCpuBackend);
const samples=Array.from({length:6},(_,i)=>({index:i,pixels:new Float32Array([.5]),label:i%2}));
const data=prepare(samples,{...defaults('custom'),shape:[1,1,1]},['a','b'],[]);
const config={dataset:'custom',seed:7,epochs:2,batchSize:1,learningRate:.01,optimizer:'sgd'} as const;
const model=makeArchitecture([inputNode(1,1),flattenNode(),denseNode('fc',2,false),softmaxNode()]);

it('pauses on mode switches and resets only the selected run',async()=>{
  const base=tf.memory().numTensors;
  const tabs=createExperimentTabs();
  const {single,comparison}=tabs.sessions;
  const trainer=new Trainer(config,progress=>single.store.setState({progress}),model,data.manifest);
  single.store.setState({dataset:data,config,trainer});
  const pending=trainer.run(data);
  try {
    tabs.switchTo('comparison');
    expect(single.store.getState().progress?.status).toBe('paused');
    expect(comparison.store.getState().dataset).toBe(data);
    expect(comparison.store.getState().trainer).toBeUndefined();
    const plan={model,settings:config};
    await compare(comparison,[plan,plan],config);
    tabs.switchTo('single');
    trainer.resume();
    await pending;
    const result=single.store.getState().progress;
    expect(result?.status).toBe('completed');
    const weights=trainer.kernel();
    tabs.switchTo('comparison');
    expect(comparison.store.getState().trials?.[1].progress.status).toBe('completed');
    comparison.reset();
    tabs.switchTo('single');
    expect(single.store.getState().progress).toBe(result);
    expect(trainer.kernel()).toEqual(weights);
  } finally {
    tabs.dispose();
    await pending;
  }
  expect(tf.memory().numTensors).toBe(base);
},30000);

it('uses signed histogram counts, zero counts and relative warnings',()=>{
  const s=distribution([-2,-1,0,0,1,2]);
  expect(s.bins.reduce((a,b)=>a+b)).toBe(6);
  expect(s.bins[12]).toBe(2);
  expect(s.rms).toBeCloseTo(Math.sqrt(10/6));
  expect(diagnosis(1e-6,.1)).toBe('Vanishing risk');
  expect(diagnosis(100, .01)).toBe('Exploding risk');
  expect(diagnosis(0,1)).toBe('Zero');
});

it('observes the same tape through BN, dropout and fused softmax without changing parameter gradients',()=>{
  const base=tf.memory().numTensors;
  const arch=makeArchitecture([inputNode(4,4),convNode('conv',2,2,1,'valid'),bnNode('bn'),
    activationNode('tanh'),dropoutNode('drop',.2),flattenNode(),denseNode('fc',2),softmaxNode()]);
  const runtime=new ModelRuntime(arch);
  const input=tf.tensor4d(Float32Array.from({length:32},(_,i)=>Math.sin(i)),[2,4,4,1]);
  const opts={rngSeed:51,updateMovingStats:false};
  const seen:string[]=[];
  const a=runtime.lossAndGradients(input,[0,1],opts);
  const b=runtime.lossAndGradients(input,[0,1],{...opts,onActivationGradient:(id,dy)=>{
    seen.push(id);
    expect(dy.dataSync().every(Number.isFinite)).toBe(true);
  }});
  expect(seen).toEqual(arch.layers.slice(0,-1).reverse().map(l=>l.id));
  expect(a.loss.dataSync()).toEqual(b.loss.dataSync());
  a.gradients.forEach((g,i)=>expect(b.gradients[i]!.grad.dataSync()).toEqual(g.grad.dataSync()));
  a.dispose();b.dispose();input.dispose();runtime.dispose();
  expect(tf.memory().numTensors).toBe(base);
});

it.each(['sgd','adam'] as const)('measures %s updates and input derivatives across steps',async optimizer=>{
  const base=tf.memory().numTensors;
  let progress=initial();
  const run=new Trainer({...config,optimizer},p=>{progress=p;},model,data.manifest);
  await run.run(data);
  expect(progress.status).toBe('completed');
  expect(run.history).toHaveLength(4);
  let m=0,v=0;
  for(const f of run.history){
    const c=f.changes[0]!;
    const g=c.gradient[0]!;
    const [a,b]=c.before;
    // x=.5. dL/dW0=x(p0−y0). Two logit derivatives sum to zero.
    const p0=1/(1+Math.exp((b!-a!)*.5));
    expect(Math.min(Math.abs(g-.5*p0),Math.abs(g-.5*(p0-1)))).toBeLessThan(1e-6);
    expect(f.signals[0]!.rms).toBeCloseTo(Math.abs(2*g),6);
    expect(f.signals.at(-1)!.mean).toBeCloseTo(2*g*(a!-b!),6);
    let update=-.01*g;
    if(optimizer==='adam'){
      m=.9*m+.1*g;v=.999*v+.001*g*g;
      expect(c.m![0]).toBeCloseTo(m,7);
      expect(c.v![0]).toBeCloseTo(v,7);
      update=-.01*(m/(1-.9**f.step))/(Math.sqrt(v/(1-.999**f.step))+tf.backend().epsilon());
    }
    expect(c.after[0]!-a!).toBeCloseTo(update,5);
  }
  expect(run.history.at(-1)!.changes[0]!.after).toEqual(run.kernel());
  run.dispose();
  expect(tf.memory().numTensors).toBe(base);
});

it('matches A/B seeds and subsets, isolates updates and bounds retained captures',async()=>{
  const base=tf.memory().numTensors;
  const session=createExperimentSession();
  session.store.setState({dataset:data});
  const a={model,settings:{...config,epochs:10}};
  const b={model:{...model,seed:19},settings:{...a.settings,optimizer:'adam' as const,seed:55}};
  await compare(session,[a,b],config);
  const pair=session.store.getState().trials!;
  for(const t of pair){
    expect(t.progress.test).toBeDefined();
    expect(t.progress.step).toBe(20);
    expect(t.settings.seed).toBe(config.seed);
    expect(t.run!.history.length).toBeLessThanOrEqual(16);
    expect(t.run!.history.reduce((s,f)=>s+traceBytes(f),0)).toBeLessThanOrEqual(budget);
  }
  const [one,two]=pair;
  expect(two.matched).toEqual(['fc/kernel']);
  expect(one.run!.before).toEqual(two.run!.before);
  expect(one.run!.history[0]!.changes[0]!.gradient).toEqual(two.run!.history[0]!.changes[0]!.gradient);
  expect(one.run!.kernel()).not.toEqual(two.run!.kernel());
  session.select(0);
  expect(session.store.getState().trainer).toBe(one.run);
  session.reset();
  const stopped=compare(session,[a,b],config);
  session.store.getState().trainer!.stop();
  await stopped;
  expect(session.store.getState().trials![1].run).toBeUndefined();
  session.reset();
  expect(tf.memory().numTensors).toBe(base);
},30000);

it('reconstructs the two binary patch labels and deterministic noisy inputs',async()=>{
  const load=()=>loadDataset(defaults('xor-patches'),[],new AbortController().signal,()=>{});
  const first=await load(),second=await load();
  expect(first.manifest.counts).toEqual({train:560,val:120,test:120});
  expect(first.recipe.splits).toEqual(second.recipe.splits);
  expect(first.splits.val[0]!.pixels).toEqual(second.splits.val[0]!.pixels);
  for(const {pixels,label} of first.splits.test){
    expect(Number(pixels[34]!>.5)^Number(pixels[153]!>.5)).toBe(label);
  }
});
