import { useEffect, useMemo, useState } from 'react';
import { LayerTrace } from './LayerTrace';
import { useSearchParams } from 'react-router-dom';
import type { BackendPreference } from '../../engine';
import { useProjectStore } from '../../state/projectStore';
import { useRuntimeStore } from '../../state/runtimeStore';
import { useThemeStore } from '../../state/themeStore';
import { useShapeReport } from '../../hooks/useShapeReport';
import { usePreparedInput } from '../../hooks/usePreparedInput';
import { useArchitectExecution } from '../../hooks/useArchitectExecution';
import { TopBar } from '../../components/shell/TopBar';
import { categoryClass, LAYER_META } from '../../lib/layerMeta';
import { formatShapeCompact } from '../../lib/format';
import { summarizeWeightTraining, trainingStateLabel } from '../../lib/weightTraining';
import { ConvTrace } from './ConvTrace';
import './MicroscopeWorkspace.css';

function readBackendPreference(value: string | null): BackendPreference {
  return value === 'cpu' || value === 'webgl' ? value : 'auto';
}

/**
 * The Microscope workspace: step through how a Conv2D layer turns one output
 * pixel — real input activations, real kernel weights, real products, the
 * channel sums and the engine's own output, side by side.
 */
export default function MicroscopeWorkspace() {
  const [searchParams] = useSearchParams();
  const preference = readBackendPreference(searchParams.get('backend'));
  const architecture = useProjectStore((state) => state.project.architecture);
  const selectedLayerId = useProjectStore((state) => state.selectedLayerId);
  const selectLayer = useProjectStore((state) => state.selectLayer);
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
  const weightsEpoch = useRuntimeStore((state) => state.weightsEpoch);
  const prepared = usePreparedInput(architecture);
  const [train, setTrain] = useState(false);
  const { execution, error: executionError, pending } = useArchitectExecution(runtime, prepared, train ? 'train' : 'eval');
  const weightSummary = useMemo(() => {
    void weightsEpoch;
    if (!runtime) {
      return null;
    }
    return summarizeWeightTraining(runtime.weights.list());
  }, [runtime, weightsEpoch]);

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

  const layers = architecture.layers;
  const selectedNode = useMemo(
    () => layers.find((layer) => layer.id === selectedLayerId) ?? null,
    [layers, selectedLayerId],
  );
  const selectedIndex = selectedNode ? layers.indexOf(selectedNode) : -1;
  const previousNode = selectedIndex > 0 ? layers[selectedIndex - 1] ?? null : null;

  const inputSnapshot =
    previousNode && execution ? execution.snapshots.get(previousNode.id) ?? null : null;
  const imageSnapshot =
    execution && layers[0] ? execution.snapshots.get(layers[0].id) ?? null : null;
  const outputSnapshot =
    selectedNode && execution ? execution.snapshots.get(selectedNode.id) ?? null : null;
  const readsImage = previousNode?.type === 'input';

  const shapeOf = (layerId: string): string | null => {
    const entry = analysis.report.layers.find((layer) => layer.layerId === layerId);
    return entry ? formatShapeCompact(entry.outputShape) : null;
  };

  const hasIssues = analysis.report.issues.length > 0;
  const isConv = selectedNode?.type === 'conv2d';

  const stage = (() => {
    if (!selectedNode) {
      return (
        <div className="scope-empty" role="status">
          <p className="scope-empty-title">No layer selected</p>
          <p className="scope-empty-note">Pick a layer on the left to inspect how it computes.</p>
        </div>
      );
    }
    if (executionError) {
      return (
        <div className="scope-empty is-error" role="alert">
          <p className="scope-empty-title">Forward pass failed</p>
          <p className="scope-empty-note">{executionError}</p>
        </div>
      );
    }
    if (runtimeError) {
      return (
        <div className="scope-empty is-error" role="alert">
          <p className="scope-empty-title">Runtime unavailable</p>
          <p className="scope-empty-note">{runtimeError.message}</p>
        </div>
      );
    }
    const source = selectedNode.type === 'input' ? outputSnapshot : inputSnapshot;
    if (!runtime || !execution || pending || !source || !outputSnapshot) {
      return (
        <div className="scope-empty" role="status">
          <p className="scope-empty-title">{pending || !execution ? 'Running forward pass…' : 'Awaiting activations'}</p>
          <p className="scope-empty-note">
            Every number in the trace comes from a real forward pass with the current
            architecture, seed and weights.
          </p>
        </div>
      );
    }
    if (!isConv) {
      return <LayerTrace key={selectedNode.id} node={selectedNode} runtime={runtime}
        input={source} output={outputSnapshot} detail={execution.layerDetails?.get(selectedNode.id)}
        theme={theme} />;
    }
    return (
      <ConvTrace
        key={selectedNode.id}
        runtime={runtime}
        node={selectedNode}
        analysis={analysis}
        inputSnapshot={source}
        imageSnapshot={imageSnapshot}
        outputSnapshot={outputSnapshot}
        readsImage={readsImage}
        theme={theme}
      />
    );
  })();

  return (
    <div className="scope-shell">
      <TopBar execution={execution} />

      <header className="scope-header">
        <div className="scope-header-text">
          <p className="scope-eyebrow">Phase 3 · microscope workspace</p>
          <h1 className="scope-title">Microscope</h1>
          <p className="scope-sub">
            Follow a value through each layer and compare the calculation with the live forward pass.
          </p>
        </div>
        <div className="scope-header-meta">
          <label className="scope-badge">
            <input type="checkbox" checked={train} onChange={event => setTrain(event.target.checked)} />
            Train-mode preview
          </label>
          <span className="scope-badge">{train ? `Batch of 1 · seed ${architecture.seed} · no updates` : 'Eval mode'}</span>
          <span className={`scope-badge${execution ? ' is-live' : ''}`}>
            {execution ? 'live forward pass' : pending ? 'running…' : 'awaiting a valid architecture'}
          </span>
          {weightSummary ? (
            <span className={`scope-badge is-weight is-${weightSummary.state}`}>
              {trainingStateLabel(weightSummary.state)}
            </span>
          ) : null}
          <span className="scope-badge is-quiet">{backend?.backend ?? 'no backend'}</span>
        </div>
      </header>

      {hasIssues ? (
        <div className="scope-issues" role="status">
          <p className="scope-issues-title">
            {analysis.report.issues.length} shape issue{analysis.report.issues.length === 1 ? '' : 's'}{' '}
            — the trace runs once the architecture is valid
          </p>
          <ul className="scope-issue-list">
            {analysis.report.issues.slice(0, 3).map((issue) => (
              <li key={`${issue.code}:${issue.layerId ?? 'global'}`}>
                <span className={`scope-issue-severity is-${issue.severity}`}>{issue.severity}</span>
                {issue.message}
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      <main className="scope-layout">
        <aside className="scope-rail" aria-label="Layer picker">
          <h2 className="scope-rail-title">Layers</h2><a href="#trace">Jump to calculation ↓</a>
          <ul className="scope-layer-list">
            {layers.map((layer) => {
              const active = layer.id === selectedLayerId;
              const shape = shapeOf(layer.id);
              return (
                <li key={layer.id}>
                  <button
                    type="button"
                    className={`scope-layer-item${active ? ' is-active' : ''}`}
                    aria-pressed={active}
                    onClick={() => selectLayer(layer.id)}
                  >
                    <span className={`scope-type ${categoryClass(layer.type)}`}>
                      {LAYER_META[layer.type].short}
                    </span>
                    <span className="scope-layer-id">{layer.id}</span>
                    <span className="scope-layer-shape">{shape ?? '—'}</span>
                  </button>
                </li>
              );
            })}
          </ul>
          <p className="scope-rail-note">
            Selection is shared with the Architect workspace — switch tabs and the same layer stays
            selected.
          </p>
        </aside>

        <section id="trace" className="scope-stage" aria-label="Layer trace">
          <div className="scope-stage-head">
            <div>
              <h2 className="scope-stage-title">
                {selectedNode ? (
                  <>
                    <span className={`scope-type ${categoryClass(selectedNode.type)}`}>
                      {LAYER_META[selectedNode.type].short}
                    </span>
                    {selectedNode.id}
                  </>
                ) : (
                  'Trace'
                )}
              </h2>
              <p className="scope-stage-sub">
                {selectedNode && isConv
                  ? `${selectedNode.config.kernelSize[0]}×${selectedNode.config.kernelSize[1]} kernel · ${selectedNode.config.strides[0]}×${selectedNode.config.strides[1]} stride · ${selectedNode.config.padding} padding · ${selectedNode.config.filters} filters`
                  : selectedNode ? LAYER_META[selectedNode.type].label : 'Select a layer'}
              </p>
            </div>
          </div>
          {stage}
        </section>
      </main>

      <footer className="scope-footer">
        Deep Within · every number on this page is computed from real tensors using the current
        architecture, seed and weights.
      </footer>
    </div>
  );
}
