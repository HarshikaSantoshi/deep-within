import {Axes} from './Axes';
import {plotX,plotY} from './coordinates';
import { compare } from '../../training/compare';
import type { ReactNode } from 'react';
import { useStore } from 'zustand';
import type { Architecture, TrainingConfig } from '../../types';
import { digitModel, estimate } from '../../training/trainer';
import type { ExperimentSession, Plan, Trial } from '../../state/experimentSession';
import { percent } from '../../lib/format';

const sides=['A','B'];
const fmt=(n?:number)=>n===undefined?'—':Number(n.toPrecision(4)).toString();
const score=(n?:number)=>n===undefined?'—':percent(n);
const colors=['var(--color-accent)','var(--color-signal)'];

function Curves({trials,metric}:{trials:Trial[];metric:'accuracy'|'loss'}){
  const top=metric==='accuracy'?1:Math.max(.01,...trials.flatMap(t=>t.progress.points.map(p=>Math.max(p.loss,p.validation?.loss??0))));
  const epochs=Math.max(...trials.map(t=>t.settings.epochs));
  const y=(value:number)=>plotY(value,top);
  return <div className="exp-chart">
    <h3>{metric==='accuracy'?'Accuracy':'Cross-entropy'}</h3>
    <svg viewBox="0 0 384 178" role="img" aria-label={metric+' by epoch for both trials'}>
      <Axes end={epochs} top={top} label="Epoch" percent={metric==='accuracy'}/>
      {trials.map((t,i)=>{
        const points=t.progress.points.filter(p=>p.validation);
        return <g key={i} stroke={colors[i]} fill={colors[i]}>
          {[false,true].map(val=>{
            const xy=points.map(p=>[plotX(p.epoch,epochs),y((val?p.validation!:p)[metric])]);
            return <g key={String(val)}>
              <polyline points={xy.map(pair=>pair.join(',')).join(' ')} fill="none" strokeWidth={2} strokeDasharray={val?'5 3':undefined}/>
              {xy.map(([x,y],k)=><circle key={k} cx={x} cy={y} r={val?3:2}>
                <title>{sides[i]} · epoch {k+1} · {val?'validation':'train'} {fmt((val?points[k]!.validation!:points[k]!)[metric])}</title>
              </circle>)}
            </g>;
          })}
        </g>;
      })}
    </svg>
    <small>{trials.map((t,i)=>sides[i]+' · '+t.progress.points.filter(p=>p.validation).length+' / '+t.settings.epochs+' epochs').join(' · ')}</small>
  </div>;
}

function Results({trials,session,active}:{trials:Trial[];session:ExperimentSession;active:boolean}){
  const frames=trials.map(t=>t.run?.history.at(-1));
  const ids=Array.from(new Set(frames.flatMap(f=>f?.signals.map(s=>s.layerId)??[])));
  const top=Math.max(0,...frames.flatMap(f=>f?.signals.map(s=>s.rms)??[]));
  const matched=trials[1]?.matched;
  const rows=trials.map(t=>{
    const p=t.progress;
    const last=p.points.at(-1),val=p.points.findLast(point=>point.validation);
    const frame=t.run?.history.at(-1);
    const input=frame?.signals.at(-1)?.rms,logits=frame?.signals[0]?.rms;
    return [
      p.status+' · '+p.step,
      estimate(t.settings,t.model).estimate.totalParams.toLocaleString(),
      fmt(last?.loss)+' / '+score(last?.accuracy),
      fmt(val?.validation?.loss)+' / '+score(val?.validation?.accuracy),
      fmt(p.test?.loss)+' / '+score(p.test?.accuracy),
      fmt(p.trainMs===undefined?undefined:p.trainMs/1000),
      frame?.step??'—',fmt(logits),fmt(input),fmt(logits&&input!==undefined?input/logits:undefined),
    ];
  });
  return <>
    <p><strong style={{color:colors[0]}}>A</strong> and <strong style={{color:colors[1]}}>B</strong> · solid training, dashed validation · completed epochs only.</p>
    <div className="dw-pair"><Curves trials={trials} metric="loss"/><Curves trials={trials} metric="accuracy"/></div>
    <table><thead><tr><th>Measurement</th>{trials.map((t,i)=><th key={i}>
      <button className="btn" disabled={active||!t.run} aria-pressed={session.store.getState().selected===i}
        onClick={()=>session.select(i)}>Inspect {sides[i]}</button></th>)}</tr></thead>
      <tbody>{['Status · step','Parameters','Train loss / accuracy','Last validation loss / accuracy','Held-out loss / accuracy','Training seconds','Latest captured step','Logit gradient RMS','Input gradient RMS','Input / logit RMS'].map((row,k)=>
        <tr key={row}><th>{row}</th>{rows.map((r,i)=><td key={i}>{r[k]}</td>)}</tr>)}</tbody>
    </table>
    {matched&&<details><summary>{matched.length} trainable tensors started with identical values</summary>
      <p>{matched.join(' · ')||'No exact matches'} · checked before the first update by ID, slot, shape and every scalar value.</p>
    </details>}
    {ids.length>0&&<>
      <h3>Activation gradient RMS · latest captures</h3>
      <p>Same linear scale from 0 to {fmt(top)}. Rows align layer IDs. A dash indicates an absent layer or unavailable capture.</p>
      <table><thead><tr><th>Layer output</th><th>A</th><th>B</th></tr></thead>
        <tbody>{ids.map(id=><tr key={id}><th>{id}</th>{frames.map((f,i)=>{
          const rms=f?.signals.find(s=>s.layerId===id)?.rms;
          return <td key={i}>{fmt(rms)}<div className="dw-rms" style={{background:colors[i],width:(top&&rms?100*rms/top:0)+'%'}}/></td>;
        })}</tr>)}</tbody>
      </table>
    </>}
    <p>Times include training batches and captures, excluding validation, test, pauses and scheduled yields. Warm caches and browser load affect timing. Gradient RMS uses mean batch loss, so check batch sizes and captured steps. Inspect a trial to use its predictions, gradients and exports below.</p>
  </>;
}

export function Comparison({session,config,project,blocked,active,fail,controls}:{
  session:ExperimentSession;config:TrainingConfig;project:Architecture;blocked:boolean;active:boolean;fail:(s:string)=>void;controls:ReactNode;
}){
  const {plans:saved,trials,dataset,originalConfig}=useStore(session.store);
  const shared=originalConfig??config;
  if(!dataset)return null;
  const count=dataset.splits.train.length;
  function compact(optimizer=shared.optimizer):Plan{
    return {model:digitModel(shared.seed,dataset?.manifest),settings:{...shared,optimizer}};
  }
  const plans:[Plan,Plan]=saved??[compact(),compact(shared.optimizer==='sgd'?'adam':'sgd')];
  const pair=trials??plans;
  function edit(i:number,patch:Partial<Plan>){
    const next:[Plan,Plan]=[plans[0],plans[1]];
    next[i]={...next[i]!,...patch};
    session.store.setState({plans:next});
  }
  const checks=pair.map(t=>estimate(t.settings,t.model,dataset.manifest));
  const differences=['optimizer','learningRate','batchSize','epochs'].filter(k=>
    pair[0].settings[k as keyof TrainingConfig]!==pair[1].settings[k as keyof TrainingConfig]);
  const layers=pair.map(t=>t.model.layers);
  const ids=Array.from(new Set(layers.flat().map(l=>l.id)));
  const changed=ids.filter(id=>{
    const spec=layers.map(stack=>{
      const i=stack.findIndex(l=>l.id===id);
      return JSON.stringify([i,stack[i]?.type,stack[i]?.config]);
    });
    return spec[0]!==spec[1];
  });
  return <section id="comparison-training" className="dw-wide dw-compare">
    <div className="exp-row"><h2>Controlled comparison</h2>
      {trials?controls:<a className="btn" href="#comparison-dataset">Dataset settings ↓</a>}
    </div>
    {!trials&&<fieldset className="dw-shared">
      <label>Shared seed<input type="number" required min={0} max={2147483647} form="ab-settings"
        defaultValue={shared.seed} onChange={e=>{if(e.target.validity.valid)session.store.setState({config:{...shared,seed:e.target.valueAsNumber}});}}/></label>
      <label>Train samples per trial<select value={shared.trainSubsetFraction??1}
        onChange={e=>session.store.setState({config:{...shared,trainSubsetFraction:Number(e.target.value)}})}>
        {[.01,.05,.2,.5,1].map(n=><option key={n} value={n}>{Math.max(1,Math.floor(n*count))}</option>)}
      </select></label>
    </fieldset>}
    <p>Both trials use split seed {dataset.recipe.seed}, the same {Math.max(1,Math.floor(dataset.splits.train.length*(shared.trainSubsetFraction??1)))} training samples and epoch permutations. The shared seed ({shared.seed}) overrides both copies for initialization and dropout. Same layer ID, shape, parameter name and initializer give matching starts. Existing edits to weight values are excluded.</p>
    {!trials&&<p>Copy the current Architect stack into A, edit depth, activations, pooling, dropout or BatchNorm in Architect, then return and copy into B. Each copy is independent. Different batch sizes regroup the same order and can change dropout masks.</p>}
    <div className="dw-pair">{pair.map(({model,settings},i)=>{
      const change=(patch:Partial<TrainingConfig>)=>edit(i,{settings:{...settings,...patch}});
      return <div key={i}>
        <h3 style={{color:colors[i]}}>{sides[i]} · {model.name}</h3>
        {!trials&&<div className="exp-row">
          <button className="btn" onClick={()=>edit(i,{model:structuredClone(project)})}>Copy Architect to {sides[i]}</button>
          <button className="btn" onClick={()=>edit(i,{model:compact().model})}>Compact preset</button>
        </div>}
        <details><summary>{model.layers.length} layers · {checks[i]!.estimate.totalParams.toLocaleString()} parameters · {(checks[i]!.estimate.estimatedWorkingBytes/1048576).toFixed(1)} MiB estimated working set</summary>
          {model.layers.map(l=><p key={l.id}>{l.id} · {l.type} · {JSON.stringify(l.config)}</p>)}</details>
        <p>{model.layers.map(l=>l.type).join(' → ')}</p>
        <fieldset disabled={!!trials}>
          <label>{sides[i]} optimizer<select value={settings.optimizer} onChange={e=>change({optimizer:e.target.value as TrainingConfig['optimizer']})}>
            {['sgd','adam','momentum','rmsprop'].map(o=><option key={o}>{o}</option>)}
          </select></label>
          {(['learningRate','batchSize','epochs'] as const).map((k,j)=><label key={k}>{sides[i]} {['learning rate','batch size','epochs'][j]}
            <input type="number" step={j?1:'any'} min={j?1:.000001} max={[10,128,200][j]} required form="ab-settings"
              defaultValue={settings[k]} onChange={e=>change({[k]:Number(e.target.value)})}/>
          </label>)}
        </fieldset>
        {checks[i]!.issues.map((issue,k)=><p role="alert" key={k}>{issue.message}</p>)}
      </div>;
    })}</div>
    <p>Differences · {[...differences,...changed].join(', ')||'None. This is a repeatability check.'} Expand the layers to inspect exact settings.</p>
    {trials?<Results trials={trials} session={session} active={active}/>:<form id="ab-settings" onSubmit={e=>{
      e.preventDefault();if(blocked)return;
      fail('');
      session.store.setState({plans});
      void compare(session,plans,shared).catch(e=>fail(String(e)));
    }}>
      <button className="btn btn-primary" disabled={blocked||checks.some(c=>!c.ok)}>Train A then B</button>
      <p>Runs are sequential. Use Pause or Stop above during training. Stop cancels any queued trial. Reset clears both results.</p>
    </form>}
  </section>;
}
