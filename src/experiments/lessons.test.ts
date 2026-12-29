// @vitest-environment node
import { readFileSync } from 'node:fs';
import { afterEach, beforeAll, expect, it, vi } from 'vitest';
import * as tf from '@tensorflow/tfjs';
import { architectureSchema, experimentIdSchema } from '../types';
import { inferArchitecture, ModelRuntime } from '../engine';
import { Trainer, initial } from '../training/trainer';
import { useGuide } from '../state/guide';
import { useProjectStore } from '../state/projectStore';
import { useRuntimeStore } from '../state/runtimeStore';
import { useInputStore } from '../state/inputStore';
import { generateCode } from '../codegen/generate';
import { resize } from '../training/images';
import { digitAlternative, lessons, pooling } from './lessons';
import { closeGuide, filters, launch } from './launch';

beforeAll(async()=>{await tf.setBackend('cpu');});
afterEach(()=>{
  vi.stubGlobal('window',{confirm:()=>true});
  closeGuide();
  vi.unstubAllGlobals();
});
function setup(){
  const confirm=vi.fn(()=>true);
  vi.stubGlobal('window',{confirm});
  vi.stubGlobal('fetch',async(path:string)=>new Response(readFileSync('public'+path)));
  return confirm;
}
const open=(i:number)=>launch(lessons[i]!,new AbortController().signal,()=>{});

it('covers all eight IDs with valid stacks, layer targets and comparison pairs',()=>{
  expect(lessons.map(l=>l.id)).toEqual(experimentIdSchema.options);
  for(const l of [...lessons,digitAlternative]){
    expect(l.focus).toBe(l.steps[0]?.workspace);
    for(const s of l.steps)if(s.layer)expect(l.architecture.layers.some(n=>n.id===s.layer)).toBe(true);
    for(const model of [l.architecture,...(l.pair??[]).map(p=>p.model)]){
      expect(inferArchitecture(architectureSchema.parse(model)).ok).toBe(true);
    }
    if(l.pair)expect(l.pair[0].settings.seed).toBe(l.pair[1].settings.seed);
  }
  for(const mode of ['mean','max','stride'] as const){
    const report=inferArchitecture(pooling(mode));
    expect(report.layers.find(l=>l.outputShape.join()==='14,14,4')).toBeDefined();
    expect(report.outputShape).toEqual([10]);
  }
});

it('runs the manual filters, protects an existing project and restores its input and inspection',async()=>{
  const confirm=setup();
  const before=useProjectStore.getState();
  const source=useInputStore.getState().source;
  const prior=new ModelRuntime(before.project.architecture);
  const weights=prior.exportWeights();
  prior.dispose();
  useRuntimeStore.setState({inspection:weights});
  await open(0);
  const runtime=new ModelRuntime(useProjectStore.getState().project.architecture);
  const input=tf.ones([1,32,32,1]);
  try{
    runtime.weights.applySnapshot(useRuntimeStore.getState().inspection!.parameters);
    expect(Array.from(runtime.weights.getValues('conv2d-1','kernel'))).toEqual(filters['Sobel X']);
    for(const values of Object.values(filters)){
      runtime.weights.setValues('conv2d-1','kernel',values);
      const pass=runtime.forward(input);
      try{expect(pass.output.dataSync()[33]).toBeCloseTo(values.reduce((a,b)=>a+b,0));}
      finally{pass.dispose();}
    }
  }finally{runtime.dispose();input.dispose();}
  const active=useGuide.getState().active;
  confirm.mockReturnValue(false);
  expect(await open(1)).toBe(false);
  expect(closeGuide()).toBe(false);
  expect(useGuide.getState().active).toBe(active);
  confirm.mockReturnValue(true);
  await open(1);
  expect(closeGuide()).toBe(true);
  expect(useProjectStore.getState().project).toBe(before.project);
  expect(useRuntimeStore.getState().inspection).toBe(weights);
  expect(useInputStore.getState().source).toBe(source);
  useRuntimeStore.setState({inspection:null});
});

it('executes actual forward, backward, evaluation and generation for every training plan',async()=>{
  setup();
  const baseline=tf.memory().numTensors;
  for(const lesson of [...lessons.slice(1),digitAlternative]){
    await launch(lesson,new AbortController().signal,()=>{});
    const guide=useGuide.getState().active!;
    const session=guide.tabs.sessions[guide.tabs.mode.getState().active].store.getState();
    const dataset=session.dataset!;
    const small={...dataset,splits:{train:dataset.splits.train.slice(0,2),val:dataset.splits.val.slice(0,2),test:dataset.splits.test.slice(0,2)}};
    for(const plan of session.plans??[{model:lesson.architecture,settings:session.config!}]){
      let progress=initial();
      const run=new Trainer({...plan.settings,epochs:1,batchSize:2,trainSubsetFraction:1},p=>{progress=p;},plan.model,dataset.manifest);
      try{
        await run.run(small);
        expect(progress.error).toBeUndefined();
        expect(progress.test?.accuracy).toBeDefined();
        expect(run.history[0]?.signals.length).toBeGreaterThan(0);
        const probabilities=run.predict(small.splits.test[0]!.pixels).probabilities;
        expect(probabilities.reduce((a,b)=>a+b)).toBeCloseTo(1);
        for(const target of ['pytorch','keras'] as const){
          const file=generateCode(plan.model,run.runtime.report,{target,mode:'training'},plan.settings,{recipe:dataset.recipe,checkpoint:true}).files[0]!;
          expect(file.content).toContain('BORDER = '+(lesson.id==='inside-lenet-5'?2:0));
        }
      }finally{run.dispose();}
    }
    if(lesson.id==='inside-lenet-5'){
      const pixels=small.splits.train[0]!.pixels;
      expect(pixels.length).toBe(1024);
      expect(pixels.some(v=>v>0)).toBe(true);
      expect(pixels.every((v,i)=>!v||(i%32>=2&&i%32<30&&i>=64&&i<960))).toBe(true);
      const white=resize(new Uint8Array(784).fill(255),28,28,1,[32,32,1],2);
      expect(white.reduce((a,b)=>a+b)).toBe(784);
    }
  }
  expect(tf.memory().numTensors).toBe(baseline);
},90000);
