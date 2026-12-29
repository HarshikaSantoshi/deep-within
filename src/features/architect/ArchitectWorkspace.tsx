import { Spatial } from './Spatial';
import { useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import type { BackendPreference } from '../../engine';
import { useProjectStore } from '../../state/projectStore';
import { useRuntimeStore } from '../../state/runtimeStore';
import { useThemeStore } from '../../state/themeStore';
import { useShapeReport } from '../../hooks/useShapeReport';
import { usePreparedInput } from '../../hooks/usePreparedInput';
import { useArchitectExecution } from '../../hooks/useArchitectExecution';
import { TopBar } from '../../components/shell/TopBar';
import { StatusBar } from './StatusBar';
import { IssueBanner } from './IssueBanner';
import { InputPanel } from './InputPanel';
import { LayerPalette } from './LayerPalette';
import { TensorStack } from './TensorStack';
import { LayerInspector } from './LayerInspector';
import { collectIssues } from './issues';
import './ArchitectWorkspace.css';

function readBackendPreference(value: string | null): BackendPreference {
  return value === 'cpu' || value === 'webgl' ? value : 'auto';
}

export default function ArchitectWorkspace() {
  const [searchParams] = useSearchParams();
  const [spatial,setSpatial]=useState(searchParams.get('view')==='spatial');
  const preference = readBackendPreference(searchParams.get('backend'));
  const architecture = useProjectStore((state) => state.project.architecture);
  const analysis = useShapeReport(architecture);
  const runtime = useRuntimeStore((state) =>
    state.fingerprint === analysis.fingerprint ? state.runtime : null,
  );
  const runtimeError = useRuntimeStore((state) =>
    state.fingerprint === analysis.fingerprint ? state.error : null,
  );
  const backend = useRuntimeStore((state) => state.backend);
  const initBackend = useRuntimeStore((state) => state.initBackend);
  const sync = useRuntimeStore((state) => state.sync);
  const dispose = useRuntimeStore((state) => state.dispose);
  const theme = useThemeStore((state) => state.theme);
  const prepared = usePreparedInput(architecture);
  const { execution, error: executionError, pending } = useArchitectExecution(runtime, prepared);

  const issues = useMemo(
    () => collectIssues(analysis.report, analysis.guard),
    [analysis.report, analysis.guard],
  );

  useEffect(() => {
    void initBackend(preference);
  }, [initBackend, preference]);

  useEffect(() => {
    if (backend) {
      sync(architecture);
    }
  }, [architecture, backend, sync]);

  useEffect(
    () => () => {
      dispose();
    },
    [dispose],
  );

  return (
    <div className="arch-shell">
      <TopBar execution={execution} />

      <StatusBar analysis={analysis} runtime={runtime} />
      <IssueBanner issues={issues} />

      <nav className="net-controls arch-switch" aria-label="Architect view">
        <button className="btn" aria-pressed={!spatial} onClick={()=>setSpatial(false)}>Tensor</button>
        <button className="btn" aria-pressed={spatial} onClick={()=>setSpatial(true)}>Spatial Network</button>
        <a href={spatial&&execution?"#network":"#stack"}>Network</a><a href="#inputs">Inputs & layers</a><a href="#inspector">Inspector</a>
      </nav>
      {spatial&&execution&&<Spatial execution={execution}/>}
      <main className="arch-layout">
        <aside id="inputs" className="arch-rail" aria-label="Inputs and layer palette">
          <InputPanel prepared={prepared} />
          <LayerPalette />
        </aside>

        <section id="stack" className="arch-stack" aria-label="Tensor stack">
          <div className="stack-head">
            <div>
              <h1 className="stack-title">{spatial?'Spatial Network':'Tensor stack'}</h1>
              <p className="stack-sub">
                {spatial?'Select a stack to reveal its activations. Switch to Tensor to reorder layers.':'Real activations flowing top to bottom. Select a layer to expand its channels and edit its configuration.'}
              </p>
            </div>
            <span className={`stack-badge${execution ? ' is-live' : ''}`}>
              {execution ? 'live forward pass' : pending ? 'running…' : 'awaiting a valid architecture'}
            </span>
          </div>

          <TensorStack spatial={spatial&&!!execution}
            architecture={architecture}
            analysis={analysis}
            issues={issues}
            runtime={runtime}
            runtimeError={runtimeError}
            prepared={prepared}
            execution={execution}
            executionError={executionError}
            pending={pending}
            theme={theme}
            backend={backend}
          />
        </section>

        <LayerInspector analysis={analysis} runtime={runtime} issues={issues} theme={theme} />
      </main>

      <footer className="arch-footer">
        Deep Within · every feature map on this page is computed from real tensors using the current
        architecture, seed and weights.
      </footer>
    </div>
  );
}
