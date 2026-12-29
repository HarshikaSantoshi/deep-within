import { useEffect, useMemo, useRef, useState } from 'react';
import { useStore } from 'zustand';
import { splitFile } from '../../training/export';
import { Link, useSearchParams } from 'react-router-dom';
import hljs from 'highlight.js/lib/core';
import python from 'highlight.js/lib/languages/python';
import { TopBar } from '../../components/shell/TopBar';
import { generateCode } from '../../codegen/generate';
import { inferArchitecture } from '../../engine';
import { useShapeReport } from '../../hooks/useShapeReport';
import { downloadText } from '../../lib/download';
import { slugify } from '../../lib/format';
import { LAYER_META } from '../../lib/layerMeta';
import { useProjectStore } from '../../state/projectStore';
import { useRuntimeStore } from '../../state/runtimeStore';
import type { ExperimentSession } from '../../state/experimentSession';
import { settings } from '../../training/settings';
import { architectureFileSchema, weightsFileSchema, type CodegenMode, type CodegenTarget } from '../../types';
import './implement.css';

hljs.registerLanguage('python', python);

function Source({ content, layer }: { content: string; layer: number }) {
  const code = useRef<HTMLPreElement>(null);
  const rows = useMemo(() => {
    const lines = [];
    let active = -1;
    for (const [i, text] of content.trimEnd().split('\n').entries()) {
      const marker = text.match(/^\s*# (\d+) · /);
      if (marker) active = Number(marker[1]);
      if (!text.trim() || text.trim().startsWith('model = keras.Model')) active = -1;
      lines.push({ active, i, marker: !!marker, html: hljs.highlight(text, { language: 'python' }).value });
    }
    return lines;
  }, [content]);

  useEffect(() => {
    const panel = code.current;
    if (!panel) return;
    const line = panel.querySelector<HTMLElement>('[data-marker="' + layer + '"]');
    panel.scrollTop = line ? Math.max(0, line.offsetTop - 52) : 0;
    panel.scrollLeft = 0;
  }, [rows, layer]);

  return <pre tabIndex={0} className="impl-code" ref={code} aria-label="Generated Python">
    <code>{rows.map(row => <span className={'impl-line' + (layer >= 0 && row.active === layer ? ' selected' : '')}
      key={row.i} data-marker={row.marker ? row.active : undefined} data-line={row.i + 1}
      dangerouslySetInnerHTML={{ __html: row.html + '\n' }} />)}</code>
  </pre>;
}

function choose<T extends string>(label: string, values: [T,string][], current: T, set: (next: T) => void) {
  return <div className="impl-switch" role="group" aria-label={label}>
    {values.map(([value,text]) => <button key={value} aria-pressed={current === value} onClick={() => set(value)}>{text}</button>)}
  </div>;
}

export default function ImplementWorkspace({ session }: { session: ExperimentSession }) {
  const [query,setQuery]=useSearchParams();
  const trained=query.get('source')==='trained';
  const {dataset,trainer,progress}=useStore(session.store);
  const available=!!trainer&&!!progress?.step&&['stopped','completed'].includes(progress.status)&&!progress.error;
  const project = useProjectStore(s => s.project.architecture);
  const architecture=trained&&available?trainer.runtime.architecture:project;
  const [layer,pick]=useState('');
  const projectLayer=useProjectStore(s=>s.selectedLayerId);
  const selected=trained?layer:projectLayer;
  const { report, fingerprint } = useShapeReport(architecture);
  const live = useRuntimeStore(s => s.fingerprint === fingerprint ? s.runtime : null);
  useRuntimeStore(s=>s.weightsEpoch);
  const runtime=trained?(available?trainer.runtime:null):live;
  const params=runtime?.weights.list()??[];
  const checkpoint=trained||params.some(w=>w.origin!=='initialized');
  const error = useRuntimeStore(s => s.fingerprint === fingerprint ? s.error : null);
  const backend = useRuntimeStore(s => s.backend);
  const [target, setTarget] = useState<CodegenTarget>('pytorch');
  const [mode, setMode] = useState<CodegenMode>('model');
  const [message, notify] = useState('');
  const [problem, reject] = useState('');
  const [defaults] = useState(settings);
  const config = useStore(session.store, s => s.config) ?? defaults;
  function generate() {
    try {
      if(trained&&!available)throw Error('No completed or stopped run with trained weights is available.');
      if(!runtime)throw Error('Waiting for model parameters.');
      if(checkpoint&&!dataset&&mode==='training')throw Error('Weights JSON has no class mapping. Apply a matching dataset in Experiment before generating training code.');
      return generateCode(architecture, report, { target, mode }, config, {recipe:dataset?.recipe,checkpoint});
    }
    catch (e) { return { files: [], warnings: [], error: String(e) }; }
  }
  const output=generate();
  const file = output.files[0];
  const index = architecture.layers.findIndex(l => l.id === selected);
  const node = architecture.layers[index];
  const shape = report.layers[index];
  const torch = target === 'pytorch';
  const stem = slugify(architecture.name);

  const input = report.layers[0]?.outputShape ?? [];
  const layout = torch ? [input[2], input[0], input[1]] : input;

  useEffect(() => {
    const state = useRuntimeStore.getState();
    void state.initBackend(state.backendPreference ?? 'auto');
    return () => state.dispose();
  }, []);
  useEffect(() => {
    if (backend&&!trained) useRuntimeStore.getState().sync(architecture);
  }, [backend, architecture,trained]);

  async function read(blob: File, kind: 'architecture' | 'weights') {
    notify('');
    reject('');
    try {
      const json = JSON.parse(await blob.text());
      if (useProjectStore.getState().project.architecture !== architecture) throw Error('The project changed. Select the file again.');
      if (kind === 'architecture') {
        const result = architectureFileSchema.safeParse(json);
        if (!result.success) throw Error('Expected a Deep Within architecture JSON file.');
        const next = result.data.architecture;
        const validation = inferArchitecture(next);
        if (!validation.ok) throw Error(validation.issues.find(i => i.severity === 'error')?.message);
        const state = useRuntimeStore.getState();
        state.dispose();
        useRuntimeStore.setState({ inspection: null });
        useProjectStore.getState().replaceArchitecture(next);
        notify('Imported architecture with seeded parameters.');
      } else {
        const result = weightsFileSchema.safeParse(json);
        if (!result.success) throw Error('Expected a Deep Within weights JSON file with finite parameter values.');
        const weights = result.data;
        if (!runtime || runtime !== useRuntimeStore.getState().runtime ||
          weights.architectureFingerprint !== fingerprint || weights.architectureSeed !== architecture.seed) {
          throw Error('Weights do not match this layer stack and seed. Import the corresponding architecture first.');
        }
        runtime.weights.applySnapshot(weights.parameters);
        useRuntimeStore.setState({ inspection: weights });
        useRuntimeStore.getState().bumpWeights();
        notify('Imported weights with their recorded origins.');
      }
    } catch (e) { reject(String(e)); }
  }

  function save(kind: 'architecture' | 'weights') {
    const value = kind === 'architecture' ? {
      kind: 'deep-within.architecture', schemaVersion: 1, exportedAt: new Date().toISOString(), architecture,
    } : runtime?.exportWeights();
    if(kind==="weights"&&checkpoint&&!runtime?.weights.list().some(w=>w.origin!=="initialized")){reject("Trained or edited parameters unavailable.");return;}
    if(value) downloadText(kind==='weights'&&checkpoint?'model.weights.json':stem + '.' + kind + '.json', JSON.stringify(value), 'application/json');
  }

  async function copy() {
    if (!file) return;
    reject('');
    notify('');
    try {
      await navigator.clipboard.writeText(file.content);
      notify('Copied ' + file.path);
    } catch { reject('Clipboard unavailable. Select the code or download the Python file.'); }
  }

  return <>
    <TopBar />
    <main className="implement">
      <header className="impl-bar">
        <div><small>Implement / {architecture.name}</small><h1>From layers to Python</h1></div>
        <div className="impl-tools">
          {choose<CodegenTarget>('Framework', [['pytorch','PyTorch'],['keras','TensorFlow / Keras']], target, setTarget)}
          {choose<CodegenMode>('Script type', [['model','Model only'],['training','Training script']], mode, setMode)}
        </div>
      </header>
      <div className="impl-tools">
        {choose('Parameter source',[['project','Architect'],['trained','Trained Experiment']],trained?'trained':'project',source=>{
          reject('');notify('');setQuery({source});
        })}
        {dataset&&<small>{dataset.manifest.title} · {dataset.recipe.shape.join(" × ")} · {dataset.recipe.normalization}</small>}
        <strong>{!runtime?'Parameters unavailable':trained?'Learned weights · step '+progress?.step:checkpoint?'Current Architect weights · edited or learned':'Initialized from seed '+architecture.seed}</strong>
        {dataset&&<button className="btn" onClick={()=>downloadText('splits.json',splitFile(dataset.recipe),'application/json')}>Download splits.json</button>}
      </div>
      <section className="impl-io">
        {(['architecture','weights'] as const).map(kind => {
          const disabled = (trained&&!available)||(kind === 'weights' && !runtime);
          return <div key={kind}>
            <h2>{kind === 'architecture' ? 'Architecture JSON' : 'Weights JSON'}</h2>
            <p>{trained?'Switch to Architect to import files.':kind === 'architecture' ? 'Layers, settings and seed. Import replaces the project architecture and resets its weights.' :
              'Parameter values and origins. Import after loading the matching architecture.'}</p>
            <div className="impl-tools">
              <button className="btn" disabled={disabled} onClick={() => save(kind)}>Export {kind}</button>
              <label className="btn impl-upload">Import {kind}
                <input type="file" accept=".json,application/json" disabled={disabled||trained} aria-label={'Import ' + kind}
                  onChange={e => {
                    const blob = e.target.files?.[0];
                    e.target.value = '';
                    if (blob) void read(blob, kind);
                  }} />
              </label>
            </div>
          </div>;
        })}
        <div>
          <h2>Live parameters</h2>
          <p>{report.totals.trainable.toLocaleString()} trainable values · seed {architecture.seed}</p>
          <div className="impl-tools">{(['initialized','manual','trained'] as const).map(origin =>
            <small key={origin}>{params.filter(w => w.origin === origin).length} {origin}</small>)}</div>
          <p>{checkpoint?'Save model.weights.json beside your Python script. Missing weights stop execution.':'Counts are parameter tensors. Python starts from the architecture seed.'}</p>
        </div>
      </section>
      {message && <p role="status">{message}</p>}
      {problem && <p role="alert">{problem}</p>}
      {error && <p role="alert">{error.message}</p>}
      {'error' in output && <p role="alert">{output.error} <Link to="/architect">Edit in Architect</Link></p>}
      {output.warnings.map((w,i) => <p className="impl-warning" key={i}>{w.message}</p>)}
      {file && <div className="impl-body">
        <aside>
          <h2>Trace the translation</h2>
          <p>Choose a layer to locate its forward operation. Shapes here follow browser order.</p>
          <nav aria-label="Generated layers">
            {architecture.layers.map((l,i) => <button key={l.id} aria-pressed={i === index}
              onClick={() => trained?pick(l.id):useProjectStore.getState().selectLayer(l.id)}>
              <span>{i + 1} · {l.id}</span><span>{report.layers[i]?.outputShape.join('×')}</span>
            </button>)}
          </nav>
          {node && shape && <section className="impl-detail">
            <h3>{LAYER_META[node.type].label}</h3>
            <p>{LAYER_META[node.type].description}</p>
            <strong>{shape.params.trainable.toLocaleString()} trainable · {shape.params.nonTrainable} fixed</strong>
            <p>{torch ? ({
              conv2d: 'The kernel moves from H×W×in×out to out×in×H×W. Extra padding goes on the right or bottom.',
              flatten: 'Permute NCHW to NHWC before flattening so channels vary fastest.',
              dense: 'Transpose input × output weights for nn.Linear.',
              batchNorm: 'ChannelNorm uses population variance and decays the old moving statistics.',
              avgPool2d: 'At a padded edge, divide the sum by the count of real pixels.',
              maxPool2d: 'Negative infinity prevents padding from winning a maximum.',
              softmax: 'Axis 1 holds channels in NCHW and classes in a flat batch.',
            } as Record<string,string>)[node.type] : 'Keras keeps the same channel order as the browser.'}</p>
          </section>}
        </aside>
        <section className="impl-editor">
          <div className="impl-bar">
            <small>{file.path}</small>
            <div className="impl-tools">
              <button className="btn" onClick={copy}>Copy code</button>
              <button className="btn btn-primary" onClick={() => downloadText(file.path,file.content,'text/x-python')}>Download .py</button>
            </div>
          </div>
          <div className="impl-axes">
            <span>Input</span>
            {(torch ? ['N','C','H','W'] : ['N','H','W','C']).map((axis,i) =>
              <b key={axis}>{axis} · {i ? layout[i-1] : 'batch'}</b>)}
            <span>→ {report.outputShape?.join(' × ')} (browser)</span>
          </div>
          <p>{checkpoint?'build_model() loads model.weights.json.':'build_model() initializes from seed. To restore weights call build_model("'+stem+'.weights.json").'}</p>
          {mode==='training'&&<><p>{dataset?.manifest.title??'MNIST'} · {Math.max(1,Math.floor((dataset?.splits.train.length??5000)*(config.trainSubsetFraction??1)))} samples · {config.epochs} epochs · {config.optimizer} · LR {config.learningRate} · batch {config.batchSize}</p>
          <p>Run <code>python {file.path}{dataset?.recipe.id==='xor-patches'?'':dataset?.recipe.id==='custom'?' --data CLASS_FOLDER_ROOT':' --data public/data'}</code>. {dataset?'Save splits.json beside the script. '+(dataset.recipe.id==='custom'?'Extract ZIPs first. Install Pillow for image decoding.':dataset.recipe.id==='xor-patches'?'Images regenerate from the recorded seed.':'Use the app’s bundled data files.'):'Without local files the default script downloads MNIST.'}</p></>}
          <Source content={file.content} layer={index} />
        </section>
      </div>}
    </main>
  </>;
}
