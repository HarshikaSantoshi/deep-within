import { useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { TopBar } from '../../components/shell/TopBar';
import { inferArchitecture } from '../../engine/shapeInference';
import { lessons, digitAlternative, type Lesson } from '../../experiments/lessons';
import { closeGuide, launch } from '../../experiments/launch';
import { useGuide } from '../../state/guide';
import { catalogs } from '../../training/datasets';
import './library.css';

function Profile({lesson}:{lesson:Lesson}){
  const report=inferArchitecture(lesson.architecture);
  return <div className="lab-profile">
    <div className="lab-strip" aria-label="Editable layer sequence">
      {report.layers.map((entry,i)=>{
        const node=lesson.architecture.layers[i]!;
        return <span key={node.id} title={node.name+' · '+entry.outputShape.join(' × ')}
          className={entry.params.trainable?'has-weights':''}>
          {node.type==='input'?entry.outputShape.join('×'):node.type}
        </span>;
      })}
    </div>
    <small>{report.layers.length} layers · {report.totals.trainable.toLocaleString()} trainable parameters</small>
  </div>;
}

export default function Library(){
  const [params]=useSearchParams();
  const navigate=useNavigate();
  const active=useGuide(s=>s.active);
  const [digits,setDigits]=useState(false);
  const [pending,setPending]=useState('');
  const [error,fail]=useState('');
  const request=useRef<AbortController|null>(null);
  useEffect(()=>()=>request.current?.abort(),[]);
  async function start(lesson:Lesson){
    if(request.current)return;
    const controller=new AbortController();
    request.current=controller;
    setPending('Preparing '+lesson.title);
    fail('');
    try{
      if(await launch(lesson,controller.signal,setPending)){
        navigate('/'+lesson.focus+(params.get('backend')==='cpu'?'?backend=cpu':''));
        window.scrollTo(0,0);
      }
    }catch(e){if(!controller.signal.aborted)fail(String(e));}
    finally{request.current=null;setPending('');}
  }
  return <>
    <TopBar/>
    <main className="lab-library">
      <header>
        <small>Deep Within / Guided learning</small>
        <h1>Experiment library</h1>
        <p>Start with a question. Change one thing and measure what happens in the live network.</p>
        <p>Each guide opens a temporary editable project. Your own project and paused runs stay separate. Download guide models before closing or reloading.</p>
      </header>
      {active&&<section className="lab-return">
        <div><small>Active guide · {active.completed.length} of {active.lesson.steps.length} checked</small>
          <h2>{active.lesson.title}</h2></div>
        <Link className="btn btn-primary" to={'/'+active.lesson.steps[active.step]!.workspace}>Resume guide</Link>
        <button className="btn" disabled={!!pending} onClick={()=>{if(closeGuide())navigate('/architect');}}>Return to my project</button>
      </section>}
      {pending&&<div role="status" className="lab-return">{pending}
        <button className="btn" onClick={()=>request.current?.abort()}>Cancel</button></div>}
      {error&&<p role="alert">{error}</p>}
      <div className="lab-grid">{lessons.map((original,i)=>{
        const alternate=original.id==='why-nonlinearity-matters';
        const lesson=alternate&&digits?digitAlternative:original;
        return <article key={lesson.id} aria-labelledby={lesson.id}>
          <div className="lab-line"><small>0{i+1} / {lesson.tagline}</small><small>~{lesson.estimatedMinutes} min</small></div>
          <h2 id={lesson.id}>{lesson.title}</h2>
          <strong>{lesson.question}</strong>
          <p>{lesson.objective}</p>
          <Profile lesson={lesson}/>
          <details><summary>Preview the guide</summary>
            <p>{lesson.intuition}</p>
            {lesson.assumptions&&<p>{lesson.assumptions}</p>}
            <ol>{lesson.steps.map(s=><li key={s.title}>{s.title} · {s.workspace}</li>)}</ol>
          </details>
          <div className="lab-line">
            {alternate?<label>Data <select value={digits?'mnist':'xor'} onChange={e=>setDigits(e.target.value==='mnist')}>
              <option value="xor">XOR patches</option><option value="mnist">MNIST</option>
            </select></label>:<small>{lesson.dataset?catalogs[lesson.dataset].title:'Grayscale blocks'}{lesson.pair?' · A/B':''}</small>}
            <button className="btn btn-primary" disabled={!!pending} aria-label={'Launch '+lesson.title}
              onClick={()=>void start(lesson)}>{active?.lesson.id===lesson.id?'Restart':'Launch'} in {lesson.focus[0]!.toUpperCase()+lesson.focus.slice(1)} →</button>
          </div>
        </article>;
      })}</div>
    </main>
  </>;
}
