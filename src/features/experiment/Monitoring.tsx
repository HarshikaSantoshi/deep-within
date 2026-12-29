import {Axes} from './Axes';
import {plotX,plotY} from './coordinates';
import { useState } from 'react';
import type { Checkpoint } from '../../training/trace';
import type { Trainer, Point } from '../../training/trainer';
import { useThemeStore } from '../../state/themeStore';
import { signedColor } from '../microscope/colors';

import { percent } from '../../lib/format';

export function Chart({ points, metric }: { points: Point[]; metric: 'loss' | 'accuracy' }) {
  const valid = points.filter(p => p.validation);
  const last = points.at(-1);
  const score = valid.at(-1);
  const fmt = metric === 'loss' ? (n: number) => n.toFixed(3) : percent;
  const top = metric === 'accuracy' ? 1 : Math.max(.01, ...points.map(p => Math.max(p.loss, p.validation?.loss ?? 0)));
  const x = (p: Point) => plotX(p.step,last?.step||1);
  const y = (v: number) => plotY(v,top);
  return <div className="exp-chart">
    <h3>{metric === 'loss' ? 'Cross-entropy loss' : 'Accuracy'}</h3>
    <div className="exp-row">
      <strong>Train {last ? fmt(last[metric]) : '—'}</strong>
      <strong>Validation {score ? fmt(score.validation![metric]) : '—'} {score && '· E' + score.epoch}</strong>
    </div>
    {last ? <>
      <svg viewBox="0 0 384 178" role="img" aria-label={metric + ' by optimizer step'}>
        <Axes end={last.step} top={top} label="Optimizer step" percent={metric==='accuracy'}/>
        <polyline points={points.map(p => x(p) + ',' + y(p[metric])).join(' ')} fill="none" stroke="var(--color-accent)" strokeWidth="2" />
        <circle cx={x(last)} cy={y(last[metric])} r="3" fill="var(--color-accent)" />
        <polyline points={valid.map(p => x(p) + ',' + y(p.validation![metric])).join(' ')}
          fill="none" stroke="var(--color-signal)" strokeWidth="2" strokeDasharray="5 3" />
        {valid.map(p => <circle key={p.step} cx={x(p)} cy={y(p.validation![metric])} r="3" fill="var(--color-signal)">
          <title>Epoch {p.epoch} · {fmt(p.validation![metric])}</title></circle>)}
      </svg>
      <small>Solid training · dashed validation at epoch ends</small>
    </> : <p className="exp-empty">Waiting for the first batch</p>}
  </div>;
}

export function Evolution({run,frame,label}:{run:Trainer;frame:Checkpoint;label:string}){
  const theme=useThemeStore(s=>s.theme);
  const [layer,choose]=useState(0);
  const [channel,input]=useState(0);
  const [filter,output]=useState(0);
  const [base,setBase]=useState(-1);
  const kernels=frame.changes.filter(c=>c.shape.length===4);
  const change=kernels[layer];
  if(!change)return <p>No convolution layer. Choose parameter gradients to inspect dense or normalization updates.</p>;
  const id=change.layerId;
  const earlier=run.history.filter(f=>f.step<frame.step);
  const start=earlier.find(f=>f.step===base);
  const before=base===0?run.history[0]!:start??frame;
  const previous=before.changes.find(c=>c.layerId===id&&c.name===change.name)!;
  const [h,w,channels,n]=change.shape as [number,number,number,number];
  const slice=(values:Float32Array)=>Array.from({length:h*w},(_,i)=>values[(i*channels+channel)*n+filter]!);
  const a=slice(start?previous.after:previous.before),b=slice(change.after);
  const diff=b.map((v,i)=>v-a[i]!);
  const maps=[(start?before.after:before.before)[id]!,frame.after[id]!];
  const [x,y]=maps.map(m=>Array.from({length:m.height*m.width},(_,i)=>m.data[i*n+filter]!)) as [number[],number[]];
  const peak=(...arrays:number[][])=>Math.max(...arrays.flat().map(Math.abs));
  const weights=peak(a,b),responses=peak(x,y);
  function grid(title:string,values:number[],columns:number,bound:number,stride=1){
    return <figure><div className="exp-matrix" style={{aspectRatio:String(columns*columns/values.length),gridTemplateColumns:'repeat('+columns+',1fr)'}}>
      {values.map((v,i)=><span key={i} title={'['+Math.floor(i/columns)*stride+', '+i%columns*stride+'] = '+v}
        style={signedColor(v,bound,theme)}/>)}
    </div><figcaption>{title}</figcaption></figure>;
  }
  const from='Step '+(start?start.step:before.step-1),to='Step '+frame.step;
  return <div className="dw-evolution">
    <div className="exp-row"><h2>Kernel evolution</h2>
      <label>From <select value={start?base:base===0?0:-1} onChange={e=>setBase(Number(e.target.value))}>
        <option value={-1}>Before this update</option>
        <option value={0}>Earliest retained · {run.history[0]!.step-1}</option>
        {earlier.map(f=><option value={f.step} key={f.step}>Step {f.step}</option>)}
      </select></label>
      <label>Layer <select value={layer} onChange={e=>{choose(Number(e.target.value));input(0);output(0);}}>
        {kernels.map((c,i)=><option key={i} value={i}>{c.layerId}</option>)}
      </select></label>
      <label>Filter <select value={filter} onChange={e=>output(Number(e.target.value))}>
        {Array.from({length:n},(_,i)=><option key={i}>{i}</option>)}
      </select></label>
      <label>Input channel <select value={channel} onChange={e=>input(Number(e.target.value))}>
        {Array.from({length:channels},(_,i)=><option key={i}>{i}</option>)}
      </select></label>
    </div>
    <div className="dw-pair">
      <div><h3>{h} × {w} kernel slice · ±{weights.toPrecision(4)}</h3>
        <div className="exp-maps">{grid(from,a,w,weights)}{grid(to,b,w,weights)}{grid('Δ weights',diff,w,peak(diff))}</div>
        <p>Δ = later − earlier · Δ scale ±{peak(diff).toPrecision(4)} · Δ L₂ {Math.hypot(...diff).toPrecision(4)}. Each pair shares a signed scale centered at zero.</p>
      </div>
      <div><h3>Validation response · {label} · ±{responses.toPrecision(4)}</h3>
        <div className="exp-maps">{[x,y].map((values,i)=><div style={{flex:1}} key={i}>{grid(i?to:from,values,maps[i]!.width,responses,maps[i]!.stride)}</div>)}</div>
        <p>Spatial sample stride {maps[0]!.stride}. Each response sums patch × kernel over all input channels, plus any bias. Same validation image in evaluation mode. Earlier layers and BatchNorm statistics may also have changed.</p>
      </div>
    </div>
  </div>;
}
