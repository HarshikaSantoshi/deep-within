import * as tf from '@tensorflow/tfjs';
import type { ModelRuntime } from '../engine';

export function distribution(values: ArrayLike<number>) {
  let sum=0, square=0, max=0, zeros=0, invalid=0;
  const bins=Array<number>(25).fill(0);
  for(let i=0;i<values.length;i++){
    const v=values[i]!;
    if(!Number.isFinite(v)){invalid++;continue;}
    sum+=v; square+=v*v; max=Math.max(max,Math.abs(v));
    if(v===0)zeros++;
  }
  for(let i=0;i<values.length;i++){
    const v=values[i]!;
    if(!Number.isFinite(v))continue;
    const bin=max?Math.min(24,Math.floor((v/max+1)*12.5)):12;
    bins[bin]=bins[bin]!+1;
  }
  const count=values.length-invalid;
  return {count,invalid,zeros,bins,max,l2:Math.sqrt(square),mean:sum/count,rms:Math.sqrt(square/count)};
}

export type Signal = ReturnType<typeof distribution> & {layerId:string;shape:number[]};
export interface Change extends Signal {
  name:string;
  variable:string;
  before:Float32Array;
  gradient:Float32Array;
  after:Float32Array;
  m?:Float32Array;
  v?:Float32Array;
}
export interface MapSample {
  data:Float32Array;
  width:number;
  height:number;
  stride:number;
  channels:number;
}
export interface Checkpoint {
  step:number;
  epoch:number;
  batch:number;
  loss:number;
  signals:Signal[];
  changes:Change[];
  before:Record<string,MapSample>;
  after:Record<string,MapSample>;
}

export const budget=48*1024*1024;
export function traceBytes(frame:Checkpoint){
  const maps=[...Object.values(frame.before),...Object.values(frame.after)];
  return frame.changes.reduce((n,c)=>n+c.gradient.byteLength*(c.m?5:3),0)+
    maps.reduce((n,m)=>n+m.data.byteLength,0);
}

// Cap each side at 512k values total. Sample the same spatial locations
// across checkpoints, keeping all output channels independently inspectable.
export function features(runtime:ModelRuntime,pixels:Float32Array){
  const layers=runtime.architecture.layers.filter(l=>l.type==='conv2d');
  const maps:Record<string,MapSample>={};
  if(!layers.length)return maps;
  const x=tf.tensor4d(pixels,[1,...runtime.inputShape]);
  try{
    const pass=runtime.forward(x,{capture:layers.map(l=>l.id)});
    try{
      for(const layer of layers){
        const {data,shape}=pass.snapshots.get(layer.id)!;
        const [h,w,channels]=shape as [number,number,number];
        let stride=Math.ceil(Math.max(h,w)/32);
        while(Math.ceil(h/stride)*Math.ceil(w/stride)*channels*layers.length>524288)stride++;
        const width=Math.ceil(w/stride),height=Math.ceil(h/stride);
        const sampled=new Float32Array(width*height*channels);
        for(let i=0;i<width*height;i++){
          const start=(Math.floor(i/width)*w+i%width)*stride*channels;
          sampled.set(data.subarray(start,start+channels),i*channels);
        }
        maps[layer.id]={width,height,stride,channels,data:sampled};
      }
    }finally{pass.dispose();}
  }finally{x.dispose();}
  return maps;
}

// TF.js Adam exposes live m/v variables through getWeights. Copy values
// before the next batch. Only the temporary iteration scalar belongs to us.
export async function moments(opt:tf.Optimizer,changes:Change[]){
  const slots=await opt.getWeights();
  try{
    const byName=new Map(slots.map(s=>[s.name,s.tensor]));
    for(const c of changes){
      c.m=new Float32Array(byName.get(c.variable+'/m')!.dataSync());
      c.v=new Float32Array(byName.get(c.variable+'/v')!.dataSync());
    }
  }finally{slots[0]!.tensor.dispose();}
}

export function diagnosis(value:number,reference:number){
  if(!Number.isFinite(value+reference))return 'Non-finite';
  if(value===0)return 'Zero';
  if(!reference)return 'No reference';
  if(value/reference<=.001)return 'Vanishing risk';
  if(value/reference>=1000)return 'Exploding risk';
  return '';
}
