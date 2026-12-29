import { useEffect, useRef, useState } from 'react';
import type { ShapeIssue } from '../../types';
import type { ThemeName } from '../../design/tokens';
import type { ArchitectureAnalysis } from '../../hooks/useShapeReport';
import type { ModelRuntime } from '../../engine';
import { categoryClass, LAYER_META } from '../../lib/layerMeta';
import { formatInt, formatReceptiveField, formatShape } from '../../lib/format';
import { useProjectStore } from '../../state/projectStore';
import { useRuntimeStore } from '../../state/runtimeStore';
import { LayerConfigForm } from './LayerConfigForm';
import { WeightEditor } from './WeightEditor';
import {
  ChevronDownIcon,
  ChevronUpIcon,
  CopyIcon,
  ErrorIcon,
  RefreshIcon,
  TrashIcon,
  WarningIcon,
} from '../../components/ui/icons';

interface LayerInspectorProps {
  analysis: ArchitectureAnalysis;
  runtime: ModelRuntime | null;
  issues: readonly ShapeIssue[];
  theme: ThemeName;
}

function NameField({ value, onCommit }: { value: string; onCommit(name: string): void }) {
  const [draft, setDraft] = useState(value);
  const focused = useRef(false);
  useEffect(() => {
    if (!focused.current) {
      setDraft(value);
    }
  }, [value]);
  return (
    <input
      className="insp-name-input"
      value={draft}
      maxLength={80}
      spellCheck={false}
      aria-label="Layer name"
      onChange={(event) => setDraft(event.target.value)}
      onFocus={() => {
        focused.current = true;
      }}
      onBlur={() => {
        focused.current = false;
        const trimmed = draft.trim();
        onCommit(trimmed);
        setDraft(trimmed || value);
      }}
      onKeyDown={(event) => {
        if (event.key === 'Enter') {
          (event.target as HTMLInputElement).blur();
        }
      }}
    />
  );
}

export function LayerInspector({ analysis, runtime, issues, theme }: LayerInspectorProps) {
  const architecture = useProjectStore((state) => state.project.architecture);
  const selectedLayerId = useProjectStore((state) => state.selectedLayerId);
  const renameLayer = useProjectStore((state) => state.renameLayer);
  const moveLayer = useProjectStore((state) => state.moveLayer);
  const duplicateLayer = useProjectStore((state) => state.duplicateLayer);
  const removeLayer = useProjectStore((state) => state.removeLayer);
  const bumpWeights = useRuntimeStore((state) => state.bumpWeights);

  const layers = architecture.layers;
  const index = layers.findIndex((layer) => layer.id === selectedLayerId);
  const node = index >= 0 ? layers[index] : undefined;

  if (!node) {
    return (
      <aside id="inspector" className="inspector panel" aria-label="Layer inspector">
        <div className="inspector-empty">
          <h2 className="panel-title">Inspector</h2>
          <p className="panel-sub">Select a layer in the tensor stack to inspect and edit it.</p>
        </div>
      </aside>
    );
  }

  const meta = LAYER_META[node.type];
  const inference = analysis.report.layers.find((layer) => layer.layerId === node.id);
  const layerIssues = issues.filter((issue) => issue.layerId === node.id);
  const params = runtime ? runtime.weights.listForLayer(node.id) : [];
  const isInput = node.type === 'input';

  const reinitializeLayer = () => {
    if (!runtime) {
      return;
    }
    for (const record of runtime.weights.listForLayer(node.id)) {
      runtime.weights.reinitializeParam(record.layerId, record.name);
    }
    bumpWeights();
  };

  return (
    <aside id="inspector" className="inspector panel" aria-label="Layer inspector">
      <header className="inspector-head">
        <div className="inspector-head-top">
          <span className={`type-badge ${categoryClass(node.type)}`}>{meta.short}</span>
          <span className="inspector-category">{meta.category}</span>
          <span className="inspector-id mono">{node.id}</span>
        </div>
        <NameField key={node.id} value={node.name} onCommit={(name) => renameLayer(node.id, name)} />
        <p className="inspector-desc">{meta.description}</p>
      </header>

      <dl className="insp-grid">
        <div>
          <dt>Input</dt>
          <dd className="mono">{inference ? formatShape(inference.inputShape) : '—'}</dd>
        </div>
        <div>
          <dt>Output</dt>
          <dd className="mono">{inference ? formatShape(inference.outputShape) : '—'}</dd>
        </div>
        <div>
          <dt>Parameters</dt>
          <dd className="mono">
            {inference
              ? `${formatInt(inference.params.trainable)} trainable · ${formatInt(inference.params.nonTrainable)} frozen`
              : '—'}
          </dd>
        </div>
        <div>
          <dt>Receptive field</dt>
          <dd className="mono">{inference ? formatReceptiveField(inference.receptiveField) : '—'}</dd>
        </div>
      </dl>

      {layerIssues.length > 0 ? (
        <ul className="insp-issues">
          {layerIssues.map((issue, issueIndex) => (
            <li key={`${issue.code}-${issueIndex}`} className={`insp-issue is-${issue.severity}`}>
              {issue.severity === 'error' ? <ErrorIcon size={13} /> : <WarningIcon size={13} />}
              <span>{issue.message}</span>
            </li>
          ))}
        </ul>
      ) : null}

      <section className="insp-section" aria-labelledby="insp-config-title">
        <h3 id="insp-config-title" className="insp-section-title">
          Configuration
        </h3>
        <LayerConfigForm node={node} />
      </section>

      {!isInput ? (
        <section className="insp-section" aria-labelledby="insp-weights-title">
          <div className="insp-section-head">
            <h3 id="insp-weights-title" className="insp-section-title">
              Weights
            </h3>
            {runtime && params.length > 0 ? (
              <span className="insp-section-meta">{params.length} tensors</span>
            ) : null}
          </div>
          {runtime ? (
            params.length > 0 ? (
              <WeightEditor
                runtime={runtime}
                layerId={node.id}
                layerType={node.type}
                params={params}
                theme={theme}
              />
            ) : (
              <p className="form-note">This layer has no learnable parameters.</p>
            )
          ) : (
            <p className="form-note">
              Weights become available when the architecture is valid and within resource limits.
            </p>
          )}
        </section>
      ) : null}

      <section className="insp-section" aria-labelledby="insp-actions-title">
        <h3 id="insp-actions-title" className="insp-section-title">
          Actions
        </h3>
        {isInput ? (
          <p className="form-note">
            The input layer is pinned first. Configure its size above and choose the image source in
            the Input panel.
          </p>
        ) : (
          <div className="action-row">
            <button
              type="button"
              className="btn btn-sm"
              disabled={index <= 1}
              onClick={() => moveLayer(node.id, -1)}
              aria-label="Move layer up"
            >
              <ChevronUpIcon size={13} /> Move up
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={index >= layers.length - 1}
              onClick={() => moveLayer(node.id, 1)}
              aria-label="Move layer down"
            >
              <ChevronDownIcon size={13} /> Move down
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => duplicateLayer(node.id)}
              aria-label="Duplicate layer"
            >
              <CopyIcon size={13} /> Duplicate
            </button>
            <button
              type="button"
              className="btn btn-sm btn-danger"
              onClick={() => removeLayer(node.id)}
              aria-label="Delete layer"
            >
              <TrashIcon size={13} /> Delete
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!runtime || params.length === 0}
              onClick={reinitializeLayer}
              title="Re-seed this layer's weights from the architecture seed"
              aria-label="Reinitialize layer weights"
            >
              <RefreshIcon size={13} /> Reinit layer
            </button>
          </div>
        )}
      </section>
    </aside>
  );
}
