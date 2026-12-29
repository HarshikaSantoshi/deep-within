import {Axes} from './Axes';
import {plotX,plotY} from './coordinates';
import { memo, useState } from 'react';
import { diagnosis, type Signal, type Change, type Checkpoint } from '../../training/trace';
import type { Trainer } from '../../training/trainer';
import { Evolution } from './Monitoring';
import { percent } from '../../lib/format';

const fmt=(n:number)=>Number(n.toPrecision(5)).toString();

function Histogram({signal:s}:{signal:Signal}){
  const [hover,focus]=useState(12);
  const peak=Math.max(...s.bins,1);
  const edge=(i:number)=>fmt((i/12.5-1)*s.max);
  return <>
    <div className="hist-frame"><small>Count<br/>{peak}<br/><br/>0</small>
    <div className="dw-bins" role="group" aria-label="Signed gradient distribution">
      {s.bins.map((n,i)=><button key={i} aria-pressed={hover===i}
        aria-label={edge(i)+' to '+edge(i+1)+', '+n+' values'} onFocus={()=>focus(i)} onMouseEnter={()=>focus(i)} onClick={()=>focus(i)}>
        <span style={{height:100*n/peak+'%'}}/>
      </button>)}
    </div>
    </div><div className="dw-scale hist-scale"><small>−{fmt(s.max)}</small><small>g = 0</small><small>+{fmt(s.max)}</small></div>
    <p>{edge(hover)} to {edge(hover+1)} · {s.bins[hover]} values · peak bin {peak}. Each bar counts entries in an equal-width interval.</p>
    <dl className="dw-values">
      <div><dt>RMS</dt><dd>{fmt(s.rms)}</dd></div>
      <div><dt>L₂ norm</dt><dd>{fmt(s.l2)}</dd></div>
      <div><dt>Mean</dt><dd>{fmt(s.mean)}</dd></div>
      <div><dt>Exact zeros</dt><dd>{percent(s.zeros/s.count)}</dd></div>
    </dl>
    <small>Shape [{s.shape.join(', ')}] · {s.count.toLocaleString()} finite values</small>
    {!!s.invalid&&<p role="alert">{s.invalid} non-finite entries excluded</p>}
  </>;
}

function Update({c,run,step}:{c:Change;run:Trainer;step:number}){
  const [index,set]=useState(0);
  const g=c.gradient[index]!,w=c.before[index]!,next=c.after[index]!,delta=next-w;
  const {learningRate:lr,optimizer}=run.config;
  const m=c.m?.[index],v=c.v?.[index];
  const adamUpdate=m!==undefined&&v!==undefined&&run.adamEpsilon!==undefined?
    -lr*(m/(1-.9**step))/(Math.sqrt(v/(1-.999**step))+run.adamEpsilon):undefined;
  const coords=c.shape.map((size,i)=>Math.floor(index/c.shape.slice(i+1).reduce((a,b)=>a*b,1))%size);
  const track=run.history.map(f=>{
    const change=f.changes.find(x=>x.variable===c.variable)!;
    return {step:f.step,d:change.after[index]!-change.before[index]!,g:change.gradient[index]!};
  });
  const scale=Math.max(...track.map(p=>Math.abs(p.d)))||1;
  return <>
    <h3>One scalar · {c.name} [{coords.join(', ')}]</h3>
    <div className="exp-row">
      <label>Flat index <input type="number" min={0} max={c.count-1} value={index}
        onChange={e=>{const n=Number(e.target.value);if(Number.isInteger(n)&&n>=0&&n<c.count)set(n);}}/></label>
      <input aria-label="Parameter element" type="range" min={0} max={c.count-1} value={index} onChange={e=>set(Number(e.target.value))}/>
      <button className="btn" onClick={()=>set(c.gradient.findIndex(x=>Math.abs(x)===c.max))}>Largest |g|</button>
    </div>
    <dl className="dw-values">
      {[['Before',w],['Gradient g',g],['Update Δw',delta],['After',next]].map(([k,n])=>
        <div key={k}><dt>{k}</dt><dd title={String(n)}>{fmt(Number(n))}</dd></div>)}
    </dl>
    <p>Measured Δw = w after − w before. A positive gradient means increasing this weight locally raises the batch loss.</p>
    {optimizer==='sgd'?<p>SGD follows the negative gradient. Δw ≈ −ηg = −{lr} × ({fmt(g)}) = {fmt(-lr*g)}.</p>:
      m!==undefined&&v!==undefined?<div className="dw-rule">
        <strong>Adam · step {step}</strong>
        <p>m = 0.9 m previous + 0.1 g = {fmt(m)}<br/>
          v = 0.999 v previous + 0.001 g² = {fmt(v)}</p>
        <p>Correct the initial bias toward zero. Divide m and v by 1 − βᵗ using their respective decay rates.</p>
        <p>m̂ ≈ {fmt(m/(1-.9**step))} · v̂ ≈ {fmt(v/(1-.999**step))}<br/>
          Δw ≈ −{lr} × m̂ / (√v̂ + ε) ≈ {fmt(adamUpdate!)} · ε = {run.adamEpsilon}</p>
        <small>Moments come from the optimizer, including skipped steps. Past gradients can sustain an update even when g is zero. ε is the backend stability constant. Float32 rounding and the stored decay powers can make the measured change differ slightly.</small>
      </div>:<p>{optimizer==='momentum'?'Momentum accumulates past gradient directions with decay '+(run.config.momentum??.9)+'.':'RMSProp divides by a running root mean square of gradients.'} The displayed update includes optimizer state.</p>}
    <h3>Measured updates · ±{fmt(Math.max(...track.map(p=>Math.abs(p.d))))}</h3>
    <svg viewBox="0 0 384 178" role="img" aria-label="Measured weight change by optimizer step">
      <Axes top={scale} min={-scale} end={track.at(-1)!.step} label="Optimizer step"/>
      {track.map(p=>{
        const x=plotX(p.step,track.at(-1)!.step),y=plotY(p.d,scale,-scale);
        return <g key={p.step} stroke={p.d<0?'var(--color-accent)':'var(--color-signal)'}>
          <path d={'M'+x+' 72V'+y} strokeWidth={2}/>
          <circle cx={x} cy={y} r={step===p.step?4:2} fill="currentColor"><title>Step {p.step} · g {fmt(p.g)} · Δ {fmt(p.d)}</title></circle>
        </g>;
      })}
    </svg>
    <small>Only retained steps are marked. Above zero increases this weight, below zero decreases it.</small>
    <details><summary>Captured values</summary>{track.map(p=><p key={p.step}>Step {p.step} · g {fmt(p.g)} · Δ {fmt(p.d)}</p>)}</details>
  </>;
}

function Flow({frame,run}:{frame:Checkpoint;run:Trainer}){
  const [params,toggle]=useState(false);
  const [pick,set]=useState(0);
  const rows=params?frame.changes:frame.signals;
  const active=rows[pick]!;
  const layer=run.runtime.architecture.layers.find(l=>l.id===active.layerId)!;
  const local={
    input:'This is where the backward pass reaches the normalized image.',
    conv2d:'Each input pixel receives a weighted sum from all overlapping windows and filters that used it.',
    dense:'For y = xW + b the incoming gradient multiplies Wᵀ. Each weight gradient sums xᵢ × ∂L/∂yⱼ across the batch.',
    flatten:'Reshaping restores the original pixel and channel indices. Gradient values and RMS stay the same.',
    relu:'Only positive inputs pass their derivative back. Inactive units contribute zero.',
    leakyRelu:'Negative inputs pass a derivative scaled by the configured negative slope.',
    sigmoid:'Multiply by a(1 − a). Saturation near 0 or 1 strongly attenuates the signal.',
    tanh:'Multiply by 1 − a². The derivative approaches zero near either extreme.',
    maxPool2d:'The maximum in each window receives the gradient. Overlapping contributions add.',
    avgPool2d:'Divide the gradient among real pixels in each window. Overlapping contributions add.',
    dropout:'The same training mask gates the gradient. Surviving entries receive the inverted-dropout scale.',
    batchNorm:'The mean and variance depend on the batch. Differentiating both couples the gradients within each channel.',
    softmax:'Cross-entropy differentiates the logits directly.',
  }[layer.type];
  const reference=frame.signals[0]!.rms;
  const positive=rows.map(s=>s.rms).filter(x=>x>0);
  const high=Math.ceil(Math.log10(positive.length?Math.max(...positive):1));
  const low=Math.min(high-1,Math.floor(Math.log10(positive.length?Math.min(...positive):.1))-1);
  return <div className="dw-pair">
    <div>
      <div className="exp-row">
        {['Activation gradients','Parameter gradients'].map((name,i)=>
          <button className="btn" aria-pressed={params===!!i} key={name} onClick={()=>{toggle(!!i);set(0);}}>{name}</button>)}
      </div>
      {params?<p>∂L/∂θ measures how changing a trainable parameter affects mean batch loss. Shared weights accumulate contributions from every use. Moving statistics have no optimizer gradient.</p>:
        <p>∂L/∂a measures sensitivity to each layer output across this batch. Start at logits and follow the chain rule back to the input. {run.runtime.architecture.layers.at(-1)?.type==='softmax'&&'Final Softmax is fused into cross-entropy.'} At logits the derivative is (probability − one-hot target) / batch size.</p>}
      <div className="dw-scale"><small>RMS · log₁₀</small><small>10^{low} to 10^{high}</small></div>
      <div className="dw-flow">
        <div className="rms-axis"><small>Layer</small><small>10<sup>{low}</sup> — 10<sup>{high}</sup></small><small>RMS</small></div>
        {rows.map((s,i)=>{
          const warning=params?'':diagnosis(s.rms,reference);
          const width=s.rms>0?100*(Math.log10(s.rms)-low)/(high-low):0;
          return <button key={i} aria-pressed={pick===i} onClick={()=>set(i)}>
            <span>{params?s.layerId+' / '+frame.changes[i]!.name:(i?'↓ ':'L → ')+s.layerId}</span>
            <i><b style={{width:width+'%'}}/></i>
            <span>{fmt(s.rms)}{warning&&<em>{warning}</em>}</span>
          </button>;
        })}
      </div>
      <p>RMS = √(Σg² / count) compares typical magnitudes across different tensor sizes. L₂ = √Σg² grows with the number of entries. Empty bars mean zero.</p>
      {!params&&<p>Vanishing or exploding risk flags a ≥1,000× drop or rise in RMS relative to logits. These are single-batch clues. Pooling, tensor size and gating can also change RMS. Compare several steps before drawing conclusions.</p>}
    </div>
    <div>
      <h3>{params?'∂L/∂'+frame.changes[pick]!.name:'∂L/∂a'} · {active.layerId}</h3>
      <Histogram signal={active}/>
      {params?<Update key={pick} c={frame.changes[pick]!} run={run} step={frame.step}/>:<>
        <h3>Backward through {active.layerId}</h3>
        {rows[pick+1]?<p>{local} RMS goes from {fmt(active.rms)} at this output to {fmt(rows[pick+1]!.rms)} at its input.
          {active.rms>0&&' Ratio '+fmt(rows[pick+1]!.rms/active.rms)+'×.'}</p>:
          <p>This is the loss sensitivity to normalized input pixels. The optimizer leaves those pixels unchanged.</p>}
        <button className="btn" disabled={!rows[pick+1]} onClick={()=>set(pick+1)}>Follow one layer back ↓</button>
        <button className="btn" onClick={()=>{toggle(true);set(Math.max(0,frame.changes.findIndex(c=>c.layerId===active.layerId)));}}>Inspect weight update</button>
      </>}
    </div>
  </div>;
}

export const Dynamics=memo(function Dynamics({id,run,label,latest}:{id:string;run:Trainer;label:string;latest?:Checkpoint}){
  const [step,set]=useState(0);
  const frame=run.history.find(f=>f.step===step)??latest;
  if(!frame)return <section id={id} className="dw-wide"><h2>Backward flow</h2><p>Waiting for a captured training step.</p></section>;
  return <section id={id} className="dw-wide">
    <div className="exp-row"><h2>Backward flow</h2>
      <label>Captured step <select value={step===frame.step?step:0} onChange={e=>set(Number(e.target.value))}>
        <option value="0">Latest capture</option>{run.history.map(f=><option key={f.step} value={f.step}>{f.step} · epoch {f.epoch}</option>)}
      </select></label>
    </div>
    <p>Step {frame.step} · epoch {frame.epoch} · {frame.batch} training images · mean cross-entropy {fmt(frame.loss)} · {run.config.optimizer} · LR {run.config.learningRate}. Sampled steps, up to 16 captures and 48 MiB of arrays per run. Older steps may be evicted.</p>
    <Flow frame={frame} run={run}/>
    <Evolution run={run} frame={frame} label={label}/>
  </section>;
});
