// @vitest-environment node
import {readFileSync} from 'node:fs';
import {expect,it,vi} from 'vitest';
import * as tf from '@tensorflow/tfjs';
import {loadDemo} from './demo';

it('computes distinct held-out predictions with real maps and releases tensors',async()=>{
  await tf.setBackend('cpu');
  vi.stubGlobal('fetch',async()=>new Response(readFileSync('public/data/demo.json','utf8')));
  try{
    const baseline=tf.memory().numTensors;
    const run=await loadDemo(new AbortController().signal);
    const a=run(8),b=run(0);
    expect(a.maps.map(m=>m.shape)).toEqual([[28,28,1],[12,12,8],[12,12,8],[6,6,8],[288],[10]]);
    expect(a.probabilities.reduce((u,v)=>u+v)).toBeCloseTo(1);
    expect(a.probabilities).not.toEqual(b.probabilities);
    expect(a.maps[3]!.data).toEqual(a.maps[4]!.data);
    expect(tf.memory().numTensors).toBe(baseline);
  }finally{vi.unstubAllGlobals()}
});
