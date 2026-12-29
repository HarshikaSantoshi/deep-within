import { useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { useStore } from 'zustand';
import { type useGuide, updateGuide } from '../../state/guide';
import { useRuntimeStore } from '../../state/runtimeStore';
import { useInputStore } from '../../state/inputStore';
import { useProjectStore } from '../../state/projectStore';
import type { ExecutionView } from '../../hooks/useArchitectExecution';
import type { TensorSnapshot } from '../../types';
import { filters } from '../../experiments/launch';
import { pooling } from '../../experiments/lessons';
import { fingerprintArchitecture } from '../../engine/fingerprint';
import { percent } from '../../lib/format';
import './library.css';

type Active = NonNullable<ReturnType<typeof useGuide.getState>['active']>;

function FilterTools({execution}:{execution:ExecutionView}){
  const runtime=useRuntimeStore(s=>s.runtime);
  const layer=runtime?.architecture.layers[1];
  const snapshot=layer&&execution.snapshots.get(layer.id);
  if(!runtime||!snapshot||layer?.type!=='conv2d'||layer.config.kernelSize.join()!=='3,3'||layer.config.filters!==1||runtime.inputShape[2]!==1)
    return <p>The filter buttons need a single 3 × 3 grayscale filter in the first convolution.</p>;
  const values=runtime.weights.getValues(layer.id,'kernel');
  function apply(kernel:number[]){
    if(!runtime||!layer)return;
    if(!Object.values(filters).some(f=>f.every((v,i)=>v===values[i]))&&!window.confirm('Replace the current edited kernel?'))return;
    runtime.weights.setValues(layer.id,'kernel',kernel);
    useRuntimeStore.getState().bumpWeights();
    useProjectStore.getState().selectLayer(layer.id);
  }
  return <div className="lab-tools">
    {Object.entries(filters).map(([name,kernel])=><button className="btn" key={name}
      aria-pressed={kernel.every((v,i)=>v===values[i])} onClick={()=>apply(kernel)}>{name}</button>)}
    <small>Σ weights {values.reduce((a,b)=>a+b,0).toPrecision(4)} · output {snapshot.min.toPrecision(4)} to {snapshot.max.toPrecision(4)}</small>
  </div>;
}

function PoolTools({execution}:{execution:ExecutionView}){
  const model=useProjectStore(s=>s.project.architecture);
  const epoch=useRuntimeStore(s=>s.weightsEpoch);
  const source=useInputStore(s=>s.source);
  const [baseline,keep]=useState<{key:string;map:TensorSnapshot;revision:number}>();
  const conv=model.layers[1];
  const pooled=model.layers.find(l=>l.type==='maxPool2d'||l.type==='avgPool2d');
  const id=pooled?.id??model.layers.find(l=>l.type==='relu')?.id;
  const map=id&&execution.snapshots.get(id);
  const input=execution.snapshots.get('input');
  const convolved=conv&&execution.snapshots.get(conv.id);
  if(!input||!map||!convolved||conv?.type!=='conv2d'||input.shape.join()!=='28,28,1')
    return <p>Shift inspection needs the 28 × 28 grayscale pooling stack.</p>;
  const fingerprint=fingerprintArchitecture(model);
  const key=fingerprint+'-'+epoch;
  const macs=convolved.data.length*conv.config.kernelSize[0]*conv.config.kernelSize[1];
  const modes=['max','mean','stride'] as const;
  const defaultStack=modes.some(m=>fingerprintArchitecture(pooling(m))===fingerprint);
  const changedWeights=useRuntimeStore.getState().runtime?.weights.list().some(w=>w.origin!=='initialized');
  function variant(mode:typeof modes[number]){
    if((!defaultStack||changedWeights)&&!window.confirm('Replace the edited stack and weights with the seeded pooling variant?'))return;
    const next=pooling(mode);
    useProjectStore.getState().replaceArchitecture(next);
    useProjectStore.getState().selectLayer(next.layers[mode==='stride'?1:3]!.id);
    keep(undefined);
  }
  const revision=useInputStore.getState().revision;
  const original=source.kind==='sample'&&source.sampleId==='blocks';
  const difference=baseline?.revision===revision&&baseline.key===key
    ?map.data.reduce((sum,v,i)=>sum+Math.abs(v-baseline.map.data[i]!),0)/map.data.length:null;
  return <>
    <div className="lab-tools">
      {modes.map((mode,i)=><button key={mode} className="btn"
        aria-pressed={fingerprintArchitecture(pooling(mode))===fingerprint} onClick={()=>variant(mode)}>
        {['Max','Mean','Strided conv'][i]}</button>)}
      <button className="btn" onClick={()=>{
        if(!original){useInputStore.getState().setSample('blocks');keep(undefined);return;}
        const pixels=new Float32Array(28*28);
        const data=new Uint8ClampedArray(28*28*4);
        pixels.forEach((_,i)=>{
          const v=i%28?input.data[i-1]!:0;
          pixels[i]=v;
          data.set([v*255,v*255,v*255,255],i*4);
        });
        useInputStore.getState().setUpload('Blocks shifted right · black left edge',{width:28,height:28,data},pixels);
        keep({key,map,revision:useInputStore.getState().revision});
      }}>{original?'Shift right 1 px':'Restore blocks'}</button>
    </div>
    <p>Output after reduction [{map.shape.join(' × ')}] · {map.data.length.toLocaleString()} values · estimated first convolution {macs.toLocaleString()} multiply-adds
      {difference!==null&&<strong> · mean |shifted − original| = {difference.toPrecision(4)}</strong>}</p>
  </>;
}

function Measurements({guide}:{guide:Active}){
  const mode=useStore(guide.tabs.mode,s=>s.active);
  const {progress,trials,trainer}=useStore(guide.tabs.sessions[mode].store);
  if(!trainer||!progress)return null;
  const a=trials?.[0].progress.test,b=trials?.[1].progress.test;
  const last=progress.points.findLast(p=>p.validation);
  const frame=trainer.history.at(-1);
  return <div className="lab-tools">
    {last?.validation&&<small>Epoch {last.epoch} · train − validation accuracy {((last.accuracy-last.validation.accuracy)*100).toFixed(2)} percentage points</small>}
    {a&&b&&<small>Held-out B − A · {((b.accuracy-a.accuracy)*100).toFixed(2)} percentage points</small>}
    {progress.test&&!trials&&<small>Held-out accuracy {percent(progress.test.accuracy)}</small>}
    {frame&&<small>Captured step {frame.step} · mean loss {frame.loss.toPrecision(4)}</small>}
  </div>;
}

export function GuideBar({guide,execution}:{guide:Active;execution?:ExecutionView|null}){
  const {lesson,step,completed,collapsed}=guide;
  const current=lesson.steps[step]!;
  const navigate=useNavigate();
  const location=useLocation();
  const selected=useProjectStore(s=>s.selectedLayerId);
  const snapshot=selected&&execution?.snapshots.get(selected);
  function go(index:number){
    const next=lesson.steps[index]!;
    const project=useProjectStore.getState();
    if(next.layer&&project.project.architecture.layers.some(l=>l.id===next.layer))project.selectLayer(next.layer);
    updateGuide({step:index});
    const {progress}=guide.tabs.sessions[guide.tabs.mode.getState().active].store.getState();
    const trained=progress?.step&&['completed','stopped'].includes(progress.status);
    const search=new URLSearchParams(location.search);
    if(next.workspace==='implement'&&trained)search.set('source','trained');
    else search.delete('source');
    navigate({pathname:'/'+next.workspace,search:search.toString()});
    window.scrollTo(0,0);
  }
  return <aside className="lab-guide" aria-label="Learning guide">
    <div className="lab-line">
      <strong>{lesson.title} <small>· temporary guide · {completed.length}/{lesson.steps.length} checked</small></strong>
      <div className="lab-tools">
        <button className="btn" aria-expanded={!collapsed} onClick={()=>updateGuide({collapsed:!collapsed})}>{collapsed?'Show guide':'Hide guide'}</button>
        <Link to="/experiments">Library &amp; exit</Link>
      </div>
    </div>
    {!collapsed&&<>
      <div className="lab-columns">
        <div>
          <h2>{lesson.question}</h2>
          <p>{lesson.intuition}</p>
          {lesson.assumptions&&<p>{lesson.assumptions}</p>}
          <div className="lab-tools">
            {lesson.steps.map((s,i)=><button key={s.title} className="btn" aria-pressed={step===i} title={s.title}
              aria-label={'Step '+(i+1)+' · '+s.title} onClick={()=>go(i)}>{completed.includes(i)?'✓ ':''}{i+1}</button>)}
          </div>
        </div>
        <div>
          <h3>{step+1}. {current.title}</h3>
          <p>{current.body}</p>
          <div className="lab-tools">
            <label><input type="checkbox" checked={completed.includes(step)} onChange={e=>updateGuide({
              completed:e.target.checked?[...completed,step]:completed.filter(i=>i!==step),
            })}/> Explored</label>
            <button className="btn" onClick={()=>go(step)}>Open {current.workspace}</button>
            {step+1<lesson.steps.length?<button className="btn btn-primary" onClick={()=>go(step+1)}>Next step →</button>:
              <Link className="btn" to="/experiments">Back to library</Link>}
          </div>
        </div>
      </div>
      {execution&&lesson.id==='pixels-to-edges'&&<FilterTools execution={execution}/>}
      {execution&&lesson.id==='pooling-tradeoff'&&<PoolTools execution={execution}/>}
      {snapshot&&lesson.id!=='pixels-to-edges'&&<small>Selected · {snapshot.layerId} [{snapshot.shape.join(' × ')}] · min {snapshot.min.toPrecision(4)} · max {snapshot.max.toPrecision(4)}</small>}
      {location.pathname==='/experiment'&&<Measurements guide={guide}/>}
    </>}
  </aside>;
}
