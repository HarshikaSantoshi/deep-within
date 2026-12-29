// @vitest-environment node
import * as tf from '@tensorflow/tfjs';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, rmSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { expect, it } from 'vitest';
import { activationNode, bnNode, convNode, denseNode, dropoutNode, ensureCpuBackend,
  flattenNode, inputNode, makeArchitecture, softmaxNode } from '../engine/testUtils';
import { architectureFileSchema, datasetManifestSchema, weightsFileSchema } from '../types';
import { catalogs, defaults, discover, prepare, stratify, validateSize, type Options } from './datasets';
import { resize } from './images';
import { bundle, learned } from './export';
import { openZip, zipText } from './zip';
import { estimate, initial, Trainer } from './trainer';

const names=['Bee','Cat','Dog'];
const paths=Array.from({length:15},(_,i)=>names[i%3]+'/'+i+'.png');
const config={dataset:'custom',seed:741,epochs:1,optimizer:'adam',batchSize:4,learningRate:.002} as const;

it('discovers sorted classes and partitions disjoint stratified sets reproducibly',async()=>{
  const entries=await openZip(zipText(Object.fromEntries(paths.map(path=>['root/'+path,'test']))));
  const found=discover(entries);
  expect(found.names).toEqual(names);
  expect(discover(entries.reverse())).toEqual(found);
  const o=defaults('custom'),parts=stratify(found.labels,3,o);
  expect(stratify(found.labels,3,o)).toEqual(parts);
  expect(stratify(found.labels,3,{...o,seed:7})).not.toEqual(parts);
  expect(new Set(Object.values(parts).flat()).size).toBe(15);
  for(const ids of Object.values(parts))expect(new Set(ids.map(i=>found.labels[i])).size).toBe(3);
  expect(()=>zipText({'../bad.png':'a'})).toThrow();
  expect(()=>validateSize(3000,[256,256,3])).toThrow();
  expect(()=>stratify([0,0,1],2,o)).toThrow();
});

it.each(['custom','cifar10'] as const)('learns, exports and restores identical predictions on %s',async id=>{
  await ensureCpuBackend();
  const start=tf.memory().numTensors;
  const custom=id==='custom';
  const o:Options={...defaults(id),shape:custom?[8,10,3]:[12,12,3],normalization:custom?'standard':'signed'};
  const read=(file:string)=>readFileSync('public/data/'+file);
  const source=custom?undefined:datasetManifestSchema.parse(JSON.parse(read('cifar10.json').toString()));
  const labels:number[]=custom?paths.map((_,i)=>i%3):JSON.parse(read('cifar10.labels.json').toString());
  const rgb=custom?undefined:gunzipSync(read('cifar10.bin'));
  const samples=labels.map((label,index)=>{
    const pixels=rgb?resize(rgb.subarray(index*3072,(index+1)*3072),32,32,3,o.shape):
      resize(Uint8Array.from({length:9*7*3},(_,i)=>(i*7+index*13)%256),9,7,3,o.shape);
    return {label,index,pixels};
  });
  const data=prepare(samples,o,custom?names:[...catalogs.cifar10.classes],custom?paths:[],source);
  expect(datasetManifestSchema.parse(data.manifest)).toEqual(data.manifest);
  if(custom){
    const pixels=data.splits.train.flatMap(s=>Array.from(s.pixels));
    expect(pixels.reduce((s,v)=>s+v,0)/pixels.length).toBeCloseTo(0,6);
  }else expect(data.splits.test.every(s=>s.index>=3000)).toBe(true);
  const model=makeArchitecture([inputNode(...o.shape),convNode('edge',3,3,2,'same'),bnNode('bn'),activationNode('relu'),
    flattenNode(),dropoutNode('drop',.1),denseNode('classifier',data.manifest.numClasses),...(custom?[softmaxNode()]:[])]);
  const settings={...config,dataset:id,batchSize:32,trainSubsetFraction:custom?1:.01};
  expect(estimate(settings,model,{...data.manifest,numClasses:20}).ok).toBe(false);
  expect(estimate(settings,model,{...data.manifest,imageShape:[8,8,1]}).ok).toBe(false);
  expect(estimate(settings,{...model,layers:[...model.layers,activationNode('sigmoid')]},data.manifest).ok).toBe(false);
  let p=initial();
  const run=new Trainer(settings,state=>{p=state;},model,data.manifest);
  const folder=mkdtempSync(join(tmpdir(),'dw-dataset-'));
  try{
    expect(()=>learned(run,p)).toThrow();
    await run.run(data);
    expect(p.error).toBeUndefined();
    expect(p.status).toBe('completed');
    const pixels=data.splits.test[0]!.pixels;
    const expected=run.predict(pixels).probabilities;
    const entries=await openZip(bundle(run,data,p));
    const files:Record<string,string>={};
    for(const entry of entries)files[entry.path]=await (await entry.read()).text();
    expect(files['README.md']).toContain(data.manifest.source.citation);
    const weights=weightsFileSchema.parse(JSON.parse(files['model.weights.json']!));
    const arch=architectureFileSchema.parse(JSON.parse(files['architecture.json']!)).architecture;
    expect(arch).toEqual(model);
    const restored=new Trainer(settings,()=>{},arch,data.manifest,weights);
    try{expect(restored.predict(pixels).probabilities).toEqual(expected);}finally{restored.dispose();}
    for(const target of ['keras','pytorch']){
      const code=files['deep_within_'+target+'_training.py']!;
      expect(code).toContain('weights=CHECKPOINT');
      expect(code).toContain('splits.json');
      expect(code).not.toMatch(/mnist|urllib/i);
    }
    if(process.env.DW_VERIFY_CODEGEN==='1'){
      for(const [name,content] of Object.entries(files))writeFileSync(join(folder,name),content);
      writeFileSync(join(folder,'expected.json'),JSON.stringify({pixels:Array.from(pixels),expected}));
      execFileSync(process.env.DW_PYTHON||'python',['scripts/verify-classification.py',folder],{stdio:'inherit',timeout:180000});
    }
  }finally{run.dispose();rmSync(folder,{recursive:true,force:true});}
  expect(tf.memory().numTensors).toBe(start);
},210000);
