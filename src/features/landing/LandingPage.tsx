import {useEffect,useState} from 'react';
import { Link } from 'react-router-dom';
import {Planes} from '../../components/viz/Planes';
import type {loadDemo} from './demo';
import './LandingPage.css';

type Predict=Awaited<ReturnType<typeof loadDemo>>;
const stages=['Pixels','Convolution','Feature maps','Max pool','Flatten','Logits','Predictions'];
const notes=[
  'Grayscale intensity runs from black at 0 to white at 1.',
  'Eight learned 5 × 5 filters scan the digit in steps of two.',
  'ReLU keeps positive responses and clips negative ones to zero.',
  'Each 2 × 2 window keeps its strongest response.',
  'Read each location channel first, then move across rows.',
  'Each class receives a weighted sum of all 288 values plus a bias.',
  'Softmax turns the ten scores into probabilities. The top choice can be wrong.',
];
function Journey(){
  const [digit,setDigit]=useState(8);
  const [stage,select]=useState(2);
  const [pass,show]=useState<ReturnType<Predict>>();
  const [error,fail]=useState('');
  const [attempt,retry]=useState(0);
  const [paused,pause]=useState(()=>window.matchMedia?.('(prefers-reduced-motion: reduce)').matches??false);
  useEffect(()=>{
    const controller=new AbortController();
    const signal=controller.signal;
    import('./demo').then(m=>m.loadDemo(signal)).then(predict=>{
      if(!signal.aborted)show(predict(digit));
    }).catch(e=>{if(!signal.aborted)fail(String(e))});
    return ()=>controller.abort();
  },[attempt,digit]);
  const probs=pass?.probabilities??[];
  const winner=probs.indexOf(Math.max(...probs));
  const map=pass?.maps[stage];
  return <section aria-label="Live MNIST forward pass" className={'journey'+(paused?' still':'')}>
    <div className="flight-controls">
      <span>MNIST · trained CNN</span>
      <div aria-label="Choose a test digit" role="group">{Array.from({length:10},(_,i)=>
        <button key={i} aria-label={'Test digit '+i} aria-pressed={digit===i} onClick={()=>{if(i!==digit){show(undefined);fail('');setDigit(i)}}}>{i}</button>)}</div>
      <button aria-pressed={paused} onClick={()=>pause(!paused)}>{paused?'Play flow':'Pause flow'}</button>
    </div>
    {error?<p role="alert">{error} <button onClick={()=>{fail('');retry(attempt+1)}}>Retry</button></p>:!pass?
      <p className="loading-flight" role="status">Computing the forward pass…</p>:
      <>
        <span className="swipe">Scroll across the layers →</span><div className="flight" key={digit}>
          <svg aria-hidden="true" viewBox="0 0 1200 280" preserveAspectRatio="none">
            {Array.from({length:37},(_,i)=>{
              const d='M0 '+(30+i*6)+' C260 '+(i*10-40)+' 290 '+(280-i*8)+' 520 '+(65+4*i)+' S750 '+(50+5*i)+' 870 '+(65+4*i)+' S1050 '+(i*7)+' 1200 '+(i*7+16);
              return <g key={i}><path d={d}/><path className="spark" style={{animationDelay:-i*.37+'s'}} d={d}/></g>
            })}
          </svg>
          {stages.map((label,i)=>{
            const m=pass.maps[i];
            return <div key={label}>
              <button aria-pressed={stage===i} onClick={()=>select(i)} aria-label={'Inspect '+label}>
                {m?<Planes map={m} limit={5} size={[168,123,123,109,158,128][i]}/>:
                  <span className="probabilities">{probs.map((p,j)=><span key={j} className={winner===j?'best':''}>{j}<i style={{width:p*76+'%'}}/></span>)}</span>}
              </button>
              <h2>{label}</h2><span>{m?m.shape.join(' × '):winner+' · '+(100*probs[winner]!).toFixed(1)+'%'}</span>
            </div>
          })}
        </div>
        <div className="flight-note" aria-live="polite"><strong>{stages[stage]}</strong> {notes[stage]} {map?'Range '+map.min.toPrecision(3)+' to '+map.max.toPrecision(3):probs.map((v,i)=>i+' · '+(100*v).toFixed(2)+'%').join(' / ')}</div>
        <small role="status">Test label {digit} · prediction {winner} · {(100*probs[winner]!).toFixed(2)}% · First five maps per stack, first 96 flat values. Each plane uses its own min–max scale. Motion shows order, not timing.</small>
      </>}
  </section>;
}
export default function LandingPage(){
  return <div className="arrival">
    <header><Link to="/"><img src="/favicon.svg" width="32" height="32" alt=""/> Deep Within</Link>
      <nav aria-label="Explore"><Link to="/experiments">Library</Link><Link to="/microscope">Microscope</Link><Link to="/experiment">Experiment</Link><Link to="/implement">Implement</Link></nav>
    </header>
    <main>
      <p className="overture">An interactive laboratory for computer vision</p>
      <h1>Deep learning, <em>made visible.</em></h1>
      <p>Follow a handwritten digit through a neural network. Change the input, then select a layer to see what it does.</p>
      <div className="enter"><Link to="/architect" aria-label="Open the Architect workspace">Open Architect →</Link><Link to="/experiments">Eight guided experiments ↗</Link></div>
      <Journey/>
    </main>
  </div>
}
