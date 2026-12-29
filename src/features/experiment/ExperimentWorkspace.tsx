import { useEffect, useMemo, useState } from 'react';
import { useStore } from 'zustand';
import type { ExperimentSession, ExperimentTabs } from '../../state/experimentSession';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { TopBar } from '../../components/shell/TopBar';
import { useRuntimeStore } from '../../state/runtimeStore';
import { useProjectStore } from '../../state/projectStore';
import { useInputStore } from '../../state/inputStore';
import type { TrainingConfig } from '../../types';
import { settings, key } from '../../training/settings';
import { defaults as options, loadDataset, preview, transform } from '../../training/datasets';
import { resize } from '../../training/images';
import { fingerprintArchitecture } from '../../engine';
import { downloadText, downloadBlob } from '../../lib/download';
import { learned, bundle } from '../../training/export';
import { DatasetPanel, Samples } from './DatasetPanel';
import { estimate, digitModel, initial, Trainer } from '../../training/trainer';
import { Comparison } from './Comparison';
import { Dynamics } from './Dynamics';
import { Chart } from './Monitoring';
import { percent } from '../../lib/format';
import { DigitPad } from './DigitPad';
import './experiment.css';

const modes = ['single', 'comparison'] as const;

export default function ExperimentWorkspace({ tabs }: { tabs: ExperimentTabs }) {
  const { active, visitedBoth } = useStore(tabs.mode);
  const { dataset, progress } = useStore(tabs.sessions[active].store);
  const backend = useRuntimeStore(s => s.backend);
  return <>
    <TopBar />
    <main className="experiment">
      <header className="exp-row">
        <div><small>Experiment / {dataset?.manifest.title}</small><h1>Train an image classifier</h1></div>
        <span className="exp-tag" role="status">{backend?.backend ?? 'Starting'} · {dataset ? progress?.status ?? 'idle' : 'Loading images'}</span>
      </header>
      <div className="exp-modes" role="tablist" aria-label="Experiment mode">
        {modes.map(mode => <button key={mode} role="tab" id={'tab-'+mode} aria-controls={'panel-'+mode}
          aria-selected={active===mode} tabIndex={active===mode?0:-1} onClick={()=>tabs.switchTo(mode)}
          onKeyDown={event=>{
            if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)) return;
            event.preventDefault();
            const next=event.key==='Home'?'single':event.key==='End'?'comparison':mode==='single'?'comparison':'single';
            tabs.switchTo(next);
            document.getElementById('tab-'+next)?.focus();
          }}>
          {mode==='single'?'Single experiment':'A/B comparison'}
        </button>)}
      </div>
      <p>Switching tabs pauses training. Each tab keeps its own settings and results until you reset it or reload the page.</p>
      {modes.map(mode=><div key={mode} role="tabpanel" id={'panel-'+mode} aria-labelledby={'tab-'+mode} hidden={active!==mode}>
        {(visitedBoth||mode===active)&&<ExperimentPanel session={tabs.sessions[mode]} comparison={mode==='comparison'}/>}
      </div>)}
    </main>
  </>;
}

function ExperimentPanel({ session, comparison }: { session: ExperimentSession; comparison: boolean }) {
  const [params] = useSearchParams();
  const preference = params.get('backend') === 'cpu' ? 'cpu' : useRuntimeStore.getState().backendPreference??'auto';
  const backend = useRuntimeStore(s => s.backend);
  const navigate = useNavigate();
  const { store } = session;
  const { trainer, progress, trials, selected, config: draft, dataset, model="compact", useWeights } = useStore(store);
  const [defaults] = useState(settings);
  const config = draft ?? defaults;
  const configure = (config: TrainingConfig) => store.setState({ config });
  const p = progress ?? initial();
  const [error, fail] = useState('');
  const [revision, reset] = useState(0);
  const [dirty,edit]=useState(false);
  const project=useProjectStore(s=>s.project.architecture);
  const saved=useRuntimeStore(s=>s.inspection);
  const compact=useMemo(()=>digitModel(config.seed,dataset?.manifest),[config.seed,dataset]);
  const architecture=trainer?.runtime.architecture??(model==='compact'?compact:project);
  const resumeFrom=model==='architect'&&useWeights;
  const matches=saved?.architectureFingerprint===fingerprintArchitecture(architecture);
  const origin=saved?.parameters.some(w=>w.origin==='trained')?'Learned checkpoint':'Edited parameters';
  const check = useMemo(()=>estimate(config,architecture,dataset?.manifest),[config,architecture,dataset]);
  const active = ['running','paused','stopping'].includes(p.status);
  const sample = dataset?.splits.val[0];

  useEffect(() => {
    const abort = new AbortController();
    const runtimeStore = useRuntimeStore.getState();
    void Promise.all([store.getState().dataset ?? loadDataset(options('mnist'),[],abort.signal,()=>{}), runtimeStore.initBackend(preference)]).then(([data]) => {
      if (abort.signal.aborted) return;
      const state = useRuntimeStore.getState();
      if (state.backend?.backend === 'unavailable') throw Error(state.error?.message ?? 'Tensor backend unavailable');
      store.setState({ dataset: data });
    }).catch(e => { if (!abort.signal.aborted) fail(String(e)); });
    return () => {
      abort.abort();
      store.getState().trainer?.pause();
    };
  }, [preference, store]);

  function clear() {
    session.reset();
    fail('');
    reset(v => v + 1);
  }

  function start() {
    if (!dataset || !sample || active || dirty || (resumeFrom&&!matches)) return;
    clear();
    try {
      const run = new Trainer(config, progress => store.setState({progress}),
        architecture,dataset.manifest,resumeFrom?saved??undefined:undefined);
      store.setState({ trainer: run, config });
      try { if(config.dataset==="mnist"&&!useProjectStore.getState().temporary) localStorage.setItem(key, JSON.stringify(config)); } catch { /* Optional */ }
      void run.run(dataset);
    } catch (e) {
      clear();
      fail(String(e));
    }
  }

  function inspect(route: string) {
    const run = trainer;
    if (!run || !sample || active || !dataset) return;
    try {
      if(!window.confirm('Replace the Architect stack and inspection weights with this trained model? Export any edits you want to keep first.'))return;
      const inspection = learned(run,p);
      useRuntimeStore.getState().dispose();
      useRuntimeStore.setState({ inspection });
      useProjectStore.getState().replaceArchitecture(run.runtime.architecture);
      useInputStore.getState().setUpload(dataset.manifest.title+' validation · '+dataset.recipe.classes[sample.label],preview(sample.pixels,dataset.recipe),sample.pixels);
      navigate(route + (preference === 'cpu' ? '?backend=cpu' : ''));
    } catch (e) { fail(String(e)); }
  }

  const locked = p.status !== 'idle';
  const count=dataset?.splits.train.length??5000;
  const trainSize = Math.max(1,Math.floor(count * (config.trainSubsetFraction ?? 1)));
  const ready=!!trainer&&!!dataset&&!!p.step&&!p.error&&!active;
  const prefix=comparison?'comparison-':'single-';
  const controls=<div className="exp-row">
              {active && <button type="button" className="btn btn-primary"
                disabled={!dataset || p.status === 'stopping'}
                onClick={() => p.status === 'paused' ? trainer?.resume() : trainer?.pause()}>
                {p.status === 'paused' ? 'Resume' : 'Pause'}</button>}
              <button type="button" className="btn btn-danger" disabled={!active || p.status === 'stopping'} onClick={() => trainer?.stop()}>Stop</button>
              <button type="button" className="btn" disabled={active} onClick={clear}>Reset</button>
  </div>;
  function save(all:boolean){
    if(!ready)return;
    try{
      if(all) downloadBlob('deep-within.zip',bundle(trainer,dataset,p));
      else downloadText('model.weights.json',JSON.stringify(learned(trainer,p)),'application/json');
    }catch(e){fail(String(e));}
  }
  return <>
      {(error || p.error) && <p role="alert">{error || p.error} {!dataset && <button className="btn" onClick={() => location.reload()}>Retry</button>}</p>}
      {dataset&&<nav className="exp-jumps" aria-label="Experiment sections">
        <a href={'#'+prefix+'dataset'}>Dataset</a>
        <a href={'#'+prefix+'training'}>{comparison?'Compare':'Train & export'}</a>
        <a href={'#'+prefix+'samples'}>Predict</a>
        {(!comparison||trials)&&<a href={'#'+prefix+'curves'}>Curves</a>}
        {trainer&&<a href={'#'+prefix+'dynamics'}>Gradients & kernels</a>}
      </nav>}
      <div className="exp-layout">
        {comparison&&<Comparison controls={controls} session={session} config={config} project={project} active={active} fail={fail}
          blocked={dirty||!backend||backend.backend==='unavailable'}/>}
        {(dataset||error)&&<>
          <DatasetPanel comparison={comparison} data={dataset} locked={locked} dirty={edit} apply={data=>{
            store.setState({dataset:data,plans:undefined,config:{...config,dataset:data.recipe.id,trainSubsetFraction:1}});
            reset(v=>v+1);fail('');
          }}/>
          {dataset&&<Samples id={prefix+"samples"} key={revision+'-'+selected} data={dataset} trainer={trainer} step={p.step}/>}
        </>}

        {comparison&&dirty&&<p role="alert" className="dw-wide">Apply the pending dataset before starting the comparison.</p>}
        {(!comparison||trials)&&<>
        <section id={trials?undefined:prefix+'training'}>
          <h2>{trials?'Trial '+(selected===0?'A':'B')+' · ':''}{architecture.name}</h2>
          <p>{architecture.layers.map(l=>l.type).join(' → ')} · {trainer?.startSource??(resumeFrom?origin:"Seeded initialization")} · model seed {architecture.seed} · categorical cross-entropy</p>
          {!trials&&<fieldset disabled={locked}>
            <label>Network<select value={model} onChange={e=>store.setState({model:e.target.value as 'compact'|'architect',useWeights:false})}>
              <option value="compact">Compact CNN</option><option value="architect">Current Architect</option>
            </select></label>
            {model==='architect'&&<label>Start from<select value={useWeights?'saved':'seed'} onChange={e=>store.setState({useWeights:e.target.value==='saved'})}>
              <option value="seed">Seeded parameters</option><option disabled={!matches} value="saved">{matches?origin:"No saved weights"}</option>
            </select></label>}
          </fieldset>}
          {!locked&&resumeFrom&&!matches&&<p role="alert">No matching checkpoint. Choose seeded parameters.</p>}
          {dirty&&<p role="alert">Apply the pending dataset before starting. Preview shows the last applied split.</p>}
          <form key={selected??"solo"} onSubmit={e => {
            e.preventDefault();
            if (p.status === 'idle') start();
          }}>
            <fieldset disabled={locked}>
              <label>Optimizer<select value={config.optimizer} onChange={e => configure({ ...config, optimizer: e.target.value as TrainingConfig['optimizer'] })}>
                <option value="adam">Adam</option><option value="sgd">SGD</option>
                <option value="momentum">Momentum 0.9</option><option value="rmsprop">RMSProp</option>
              </select></label>
              {([['learningRate','Learning rate',.000001,10],['batchSize','Batch size',1,128],
                ['epochs','Epochs',1,200],['seed','Seed',0,2147483647]] as const).map(([field,name,min,max]) =>
                <label key={field}>{name}<input type="number" min={min} max={max} required
                  step={field === 'learningRate' ? 'any' : 1} defaultValue={config[field]}
                  onChange={e => {
                    if (e.target.validity.valid) configure({ ...config, [field]: e.target.valueAsNumber });
                  }} /></label>)}
              <label>Train samples<select value={config.trainSubsetFraction ?? 1} onChange={e => configure({ ...config, trainSubsetFraction: Number(e.target.value) })}>
                {[.01,.05,.2,.5,1].map(n => <option key={n} value={n}>{Math.max(1,Math.floor(n*count))}</option>)}
              </select></label>
            </fieldset>
            <p>{check.estimate.totalParams.toLocaleString()} parameters · {(check.estimate.estimatedWorkingBytes / 1048576).toFixed(1)} MiB estimated working set</p>
            {check.issues.map((i,k) => <p key={k} role="alert">{i.message}</p>)}
            {backend?.backend === 'cpu' && <p>CPU training can be slow. Try 250 samples first.</p>}
            <div className="exp-row">
              {!locked && <button className="btn btn-primary" disabled={!backend || backend.backend==="unavailable" || !dataset || dirty || !check.ok || (resumeFrom&&!matches)}>Start training</button>}
              {!comparison&&controls}
            </div>
          </form>
          <p>Switching workspaces pauses training. Reset keeps the settings {comparison?'and clears both comparison results.':'and clears only the single run.'}</p>
          <h3>Inspect trained weights</h3>
          <p>After stopping or finishing, replace the current Architect project with this CNN and a validation sample. Weights stay in this tab until reload or a model change.</p>
          <div className="exp-row">
            {['Architect','Microscope'].map(name => <button className="btn" key={name}
              disabled={!sample || active || !p.step || !!p.error} onClick={() => inspect('/' + name.toLowerCase())}>Send to {name}</button>)}
          </div>
          <h3>Keep the trained model</h3>
          <p>The bundle includes the split manifest with relative filenames. Images stay on your device.</p>
          <div className="exp-row">
            <button className="btn" disabled={!ready} onClick={()=>save(false)}>Export trained weights</button>
            <button className="btn btn-primary" disabled={!ready} onClick={()=>save(true)}>Download complete model</button>
            <button className="btn" disabled={!ready} onClick={()=>navigate('/implement?source=trained')}>Open trained model in Implement</button>
          </div>
        </section>
        <section id={prefix+'curves'}>
          <div className="exp-row"><h2>Learning curves</h2><small>Epoch {p.epoch} / {config.epochs} · step {p.step}</small></div>
          <progress aria-label="Split progress" max={p.total || trainSize} value={p.done} />
          <p>{({train:'Training',val:'Validation',test:'Test'})[p.stage]} · {p.done} / {p.total || trainSize}
            {p.gradientNorm !== undefined && ' · first tracked parameter gradient L₂ ' + p.gradientNorm.toFixed(4)}</p>
          <div className="exp-charts"><Chart points={p.points} metric="loss" /><Chart points={p.points} metric="accuracy" /></div>
          <p>Training shows the running mean within each epoch. Validation uses the entire validation split after each epoch.</p>
          {p.test && <strong className="exp-tag">Held-out test · {percent(p.test.accuracy)} accuracy · {p.test.loss.toFixed(4)} loss</strong>}
        </section>
        {trainer&&sample&&<Dynamics id={prefix+'dynamics'} key={selected??'solo'} run={trainer} latest={trainer.history.at(-1)} label={dataset!.recipe.classes[sample.label]!}/>}
        {dataset?.recipe.id==="mnist"&&<section>
          {trainer && sample ? <DigitPad key={revision+'-'+selected} sample={sample} step={p.step}
            predict={pixels => trainer!.predict(pixels===sample.pixels?pixels:transform(resize(pixels.map(v=>v*255),28,28,1,dataset.recipe.shape,dataset.recipe.border),dataset.recipe)).probabilities} /> :
            <><h2>Try a digit</h2><p>The drawing pad opens with your first run. You can predict while training or after stopping.</p></>}
        </section>}
        </>}
      </div>
      <footer>The run seed sets epoch order and dropout. {comparison?'Both models use the shared seed for initialization.':'Architect uses its own initialization seed.'} GPU results can vary.</footer>
  </>;
}
