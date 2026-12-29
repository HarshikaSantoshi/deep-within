import { useEffect, useRef, useState } from 'react';
import { catalogs, defaults, groups, loadDataset, preview, transform, type Prepared, type Options, type Recipe } from '../../training/datasets';
import { decodeImage } from '../../training/images';
import type { Trainer } from '../../training/trainer';
import { percent } from '../../lib/format';

export function DatasetPanel({data,locked,apply,dirty,comparison}:{
  data?:Prepared;comparison:boolean;locked:boolean;apply:(d:Prepared)=>void;dirty:(b:boolean)=>void;
}) {
  const [o,set]=useState<Options>(data?.recipe??defaults('mnist'));
  const [files,select]=useState<File[]>([]);
  const [status,update]=useState('');
  const [error,fail]=useState('');
  const request=useRef<AbortController|null>(null);
  function edit(patch:Partial<Options>){
    set({...o,...patch});
    dirty(true);
  }
  async function load(){
    const controller=new AbortController();
    request.current=controller;
    update('Preparing images…');
    fail('');
    dirty(true);
    try {
      const result=await loadDataset(o,files,controller.signal,update);
      if(!controller.signal.aborted){apply(result);dirty(false);}
    }catch(e){if(!controller.signal.aborted)fail(String(e));}
    finally{update('');request.current=null;}
  }
  useEffect(()=>()=>request.current?.abort(),[]);
  return <section id={comparison?'comparison-dataset':'single-dataset'} aria-busy={!!status}>
    <h2>Dataset</h2>
    <p>Images stay in this tab. Apply settings to rebuild the split and preview.</p>
    <fieldset disabled={locked||!!status}>
      <label>Source<select value={o.id} onChange={e=>{select([]);edit(defaults(e.target.value as Options['id']));}}>
        {Object.entries(catalogs).map(([id,d])=><option value={id} key={id}>{d.title}</option>)}</select></label>
      <label>Channels<select value={o.shape[2]} onChange={e=>edit({shape:[o.shape[0],o.shape[1],Number(e.target.value) as 1|3]})}>
        <option value="1">Grayscale</option><option value="3">RGB</option></select></label>
      {['Height','Width'].map((name,i)=><label key={name}>{name}<input type="number" min={1} max={256} value={o.shape[i]||''}
        onChange={e=>{const shape:Options['shape']=[...o.shape];shape[i]=Number(e.target.value);edit({shape});}}/></label>)}
      {o.id==='mnist'&&<label>Digit border<select value={o.border??0} onChange={e=>edit(e.target.value==='2'?{border:2,shape:[32,32,1]}:{border:0})}>
        <option value="0">Resize to fit</option><option value="2">28 + 2 px each side</option></select></label>}
      <label>Normalize<select value={o.normalization} onChange={e=>edit({normalization:e.target.value as Options['normalization']})}>
        <option value="unit">0 to 1</option><option value="signed">−1 to 1</option><option value="standard">Train mean / SD</option>
      </select></label>
      <label>Split seed<input type="number" min="0" value={o.seed} onChange={e=>edit({seed:Number(e.target.value)})}/></label>
      {o.id==='custom'&&<>
        {(['validation','test'] as const).map(name=><label key={name}>{name} %<input type="number" value={o[name]||''} onChange={e=>edit({[name]:Number(e.target.value)})}/></label>)}
        <label>Class folder<input type="file" multiple {...{webkitdirectory:''}} onChange={e=>{select(Array.from(e.target.files??[]));dirty(true);}}/></label>
        <label>Or ZIP<input type="file" accept=".zip" onChange={e=>{select(Array.from(e.target.files??[]));dirty(true);}}/></label>
      </>}
    </fieldset>
    <p>{o.id==='custom'?'Choose a parent folder or ZIP with 2–100 class folders, ≥3 images each. PNG, JPEG or WebP · 3,000 images max · 8 MiB and 12 MP each · ZIP ≤96 MiB · expanded ≤128 MiB. Selected files: '+files.length:
      o.id==='xor-patches'?'800 seeded images · two noisy patches. Different means exactly one patch is bright. 70/15/15 stratified split.':'Stratified validation · official test pool held out.'} Pixel-center nearest resize · 128 MiB tensor limit.</p>
    {!locked&&(status?<button className="btn" onClick={()=>request.current?.abort()}>Cancel · {status}</button>:
      <button className="btn" onClick={load}>Apply dataset</button>)}
    {error&&<p role="alert">{error}</p>}
  </section>;
}

function Picture({pixels,recipe}:{pixels:Float32Array;recipe:Recipe}){
  const canvas=useRef<HTMLCanvasElement>(null);
  useEffect(()=>{
    const {data,width,height}=preview(pixels,recipe);
    canvas.current?.getContext('2d')?.putImageData(new ImageData(data,width,height),0,0);
  },[pixels,recipe]);
  return <canvas ref={canvas} className="exp-picture" width={recipe.shape[1]} height={recipe.shape[0]} aria-label="Resized image"/>;
}
export function Samples({id,data,trainer,step}:{id:string;data:Prepared;trainer?:Trainer;step:number}){
  const [split,choose]=useState<typeof groups[number]>('val');
  const [index,move]=useState(0);
  const pending=useRef(0);
  const [upload,set]=useState<Float32Array>();
  const [error,fail]=useState('');
  const [prediction,show]=useState<{step:number;values:number[]}>();
  const {recipe:r,splits}=data;
  const sample=splits[split][index]!;
  function clear(){pending.current++;set(undefined);show(undefined);fail('');}
  const pixels=upload??sample.pixels;
  return <section id={id}>
    <div className="exp-row"><h2>{data.manifest.title}</h2><small>{r.shape.join(' × ')} · {r.classes.length} classes · {r.normalization}</small></div>
    <p>{groups.map(g=>splits[g].length+' '+g).join(' / ')} · split seed {r.seed}</p>
    <details className="exp-credits">
      <summary>Dataset information &amp; credits</summary>
      <p>{data.manifest.description}</p>
      <p>{data.manifest.source.citation}</p>
      <p>{data.manifest.license}</p>
      {data.manifest.source.url&&<a href={data.manifest.source.url} target="_blank" rel="noreferrer">Original dataset source ↗</a>}
    </details>
    <details><summary>Preprocessing</summary>
      <p>{r.border?'Resize to 28 × 28 and add two black pixels on every edge.':'Resize to '+r.shape[1]+' × '+r.shape[0]+' with nearest pixel centers.'} Transparent pixels composite onto black. {r.shape[2]===1?'Grayscale uses Rec. 709 coefficients.':''}</p>
      <p>(pixel / 255 − offset) / scale · {r.normalization==='standard'?'Training split statistics with unit scale for constant channels.':''}</p>
      {r.mean.map((m,i)=><p key={i}>{r.shape[2]===1?'Gray':'RGB'[i]} · offset {m.toFixed(5)} · scale {r.std[i]!.toFixed(5)}</p>)}
    </details>
    <details><summary>Class mapping and split counts</summary>
      <div className="exp-scroll">{r.classes.map((name,i)=><p key={i}>{i} · {name} — {groups.map(g=>splits[g].filter(s=>s.label===i).length+' '+g).join(' / ')}</p>)}</div>
    </details>
    <div className="exp-row">
      <Picture pixels={pixels} recipe={r}/>
      <div className="exp-inspect">
        <h3>{upload?'Uploaded image':r.classes[sample.label]+' · '+(index+1)+' / '+splits[split].length}</h3>
        <small>{!upload&&r.splits[split][index]?.path}</small>
        <div className="exp-row">
          <select aria-label="Preview split" value={split} onChange={e=>{clear();choose(e.target.value as typeof split);move(0);}}>
            {groups.map(g=><option key={g}>{g}</option>)}
          </select>
          <input type="range" aria-label="Sample index" min="1" max={splits[split].length} value={index+1}
            onChange={e=>{clear();move(Number(e.target.value)-1);}}/>
          {[-1,1].map(n=><button key={n} className="btn" onClick={()=>{clear();move((index+n+splits[split].length)%splits[split].length);}}>{n<0?'Previous':'Next'}</button>)}
        </div>
        {trainer&&<><label>Inference image<input type="file" accept="image/png,image/jpeg,image/webp" onChange={async e=>{
          const file=e.target.files?.[0];if(!file)return;
          clear();
          const request=pending.current;
          try{
            const pixels=transform(await decodeImage(file,r.shape,r.border),r);
            if(request===pending.current){set(pixels);show(undefined);}
          }catch(e){if(request===pending.current)fail(String(e));}
        }}/></label>
        <button className="btn btn-primary" onClick={()=>{
          try{show({step,values:trainer.predict(pixels).probabilities});}catch(e){fail(String(e));}
        }}>Predict image</button></>}
      </div>
    </div>
    {error&&<p role="alert">{error}</p>}
    {prediction&&<div role="status">
      <strong>Prediction · {r.classes[prediction.values.indexOf(Math.max(...prediction.values))]} · step {prediction.step}</strong>
      <div className="exp-scroll">{prediction.values.map((v,i)=><label className="exp-row" key={i}>{r.classes[i]} <progress max="1" value={v}/>{percent(v)}</label>)}</div>
    </div>}
  </section>;
}