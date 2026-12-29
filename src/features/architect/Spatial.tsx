import {useEffect,useRef,useState} from 'react';
import {Link} from 'react-router-dom';
import {Planes} from '../../components/viz/Planes';
import {TensorPreview} from '../../components/viz/TensorPreview';
import type {ExecutionView} from '../../hooks/useArchitectExecution';
import {useProjectStore} from '../../state/projectStore';
import {useThemeStore} from '../../state/themeStore';

export function Spatial({execution}:{execution:ExecutionView}){
  const layers=useProjectStore(s=>s.project.architecture.layers);
  const selected=useProjectStore(s=>s.selectedLayerId);
  const select=useProjectStore(s=>s.selectLayer);
  const theme=useThemeStore(s=>s.theme);
  const i=Math.max(0,layers.findIndex(l=>l.id===selected));
  const map=execution.snapshots.get(layers[i]!.id);
  const previous=i?execution.snapshots.get(layers[i-1]!.id):undefined;
  const [play,toggle]=useState(false);
  const track=useRef<HTMLDivElement>(null);
  useEffect(()=>{
    const el=track.current;
    const item=el?.children[i] as HTMLElement|undefined;
    if(el&&item)el.scrollLeft=item.offsetLeft-(el.clientWidth-item.offsetWidth)/2;
    if(!play)return;
    const timer=setTimeout(()=>{
      const next=layers[i+1];
      if(next)select(next.id);
      else toggle(false);
    },1250);
    return ()=>clearTimeout(timer);
  },[play,i,layers,select,execution]);
  function step(j:number){toggle(false);select(layers[j]!.id)}
  return <section id="network" aria-label="Spatial Network" className="network">
    <div className="net-controls"><strong>Spatial Network</strong>
      <button className="btn" onClick={()=>step(i-1)} disabled={!i}>← Previous</button>
      <button className="btn btn-primary" onClick={()=>{
        if(!play)select(layers[0]!.id);
        toggle(!play);
      }}>{play?'Pause':'Replay forward pass'}</button>
      <button className="btn" onClick={()=>step(i+1)} disabled={i===layers.length-1}>Next →</button>
      <span>Layer {i+1} / {layers.length} · illustrative pace</span>
    </div>
    <div ref={track} className="net-track" role="group" aria-label="Spatial network layers">
      {layers.map((layer,j)=>{
        const m=execution.snapshots.get(layer.id);
        if(!m)return null;
        return <button key={layer.id} aria-pressed={i===j} onClick={()=>step(j)}>
          <strong>{layer.name}</strong>
          <span>{m.shape.join(' × ')}</span>
          <span className="net-plane"><Planes map={m} size={m.shape.length===1?128:Math.min(150,60+Math.max(...m.shape.slice(0,2))*3)}/></span>
        </button>
      })}
    </div>
    {map&&<div className="net-detail">
      <strong aria-live="polite">{layers[i]!.name} · {previous&&previous.shape.join(' × ')+' → '}{map.shape.join(' × ')}</strong>
      <p>Range {map.min.toPrecision(4)} to {map.max.toPrecision(4)} · Stacks show the first five channels or 96 vector elements. Each plane uses its own min–max scale. Maps over 96 px are sampled. Diagram sizes are schematic.</p>
      <TensorPreview snapshot={map} theme={theme} variant="expanded" maxChannels={12}/>
      <Link to="/microscope">Trace this layer in Microscope →</Link>
    </div>}
  </section>;
}
