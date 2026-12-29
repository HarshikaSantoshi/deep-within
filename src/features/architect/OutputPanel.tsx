import type { Architecture, TensorSnapshot } from '../../types';
import type { ThemeName } from '../../design/tokens';
import type { ExecutionView } from '../../hooks/useArchitectExecution';
import type { PreparedInput } from '../../hooks/usePreparedInput';
import type { BackendInfo, EngineError } from '../../engine';
import { LAYER_META } from '../../lib/layerMeta';
import { formatMs } from '../../lib/format';
import {
  trainingStateDetail,
  trainingStateLabel,
  type WeightTrainingSummary,
} from '../../lib/weightTraining';
import { TensorPreview } from '../../components/viz/TensorPreview';
import { VectorBars } from '../../components/viz/VectorBars';
import { CheckIcon, ErrorIcon } from '../../components/ui/icons';

interface OutputPanelProps {
  architecture: Architecture;
  execution: ExecutionView | null;
  executionError: string | null;
  runtimeError: EngineError | null;
  pending: boolean;
  prepared: PreparedInput | null;
  theme: ThemeName;
  backend: BackendInfo | null;
  weightSummary: WeightTrainingSummary | null;
}

export function OutputPanel({
  architecture,
  execution,
  executionError,
  runtimeError,
  pending,
  prepared,
  theme,
  backend,
  weightSummary,
}: OutputPanelProps) {
  const lastLayer = architecture.layers[architecture.layers.length - 1];
  const lastType = lastLayer?.type;
  const flat = execution !== null && execution.output.shape.length === 1;
  const classCount = flat ? (execution.output.shape[0] ?? 0) : 0;
  const labels =
    flat && classCount > 0
      ? Array.from({ length: classCount }, (_, index) => `Class ${index}`)
      : undefined;
  const baseSubtitle =
    lastType === 'softmax'
      ? 'Softmax probabilities'
      : lastType === 'dense'
        ? 'Output logits'
        : lastType
          ? `${LAYER_META[lastType].label} output`
          : 'Network output';
  const untrained =
    weightSummary?.state === 'untrained' || weightSummary?.state === 'partial';
  const subtitle = untrained ? `${baseSubtitle} · untrained` : baseSubtitle;
  const weightChipClass =
    weightSummary?.state === 'trained'
      ? 'is-success'
      : weightSummary?.state === 'untrained' || weightSummary?.state === 'partial'
        ? 'is-warning'
        : 'is-quiet';
  const spatialSnapshot: TensorSnapshot | null =
    execution && !flat && lastLayer ? (execution.snapshots.get(lastLayer.id) ?? null) : null;

  return (
    <section className="output-panel" aria-labelledby="output-title">
      <header className="output-head">
        <div>
          <h2 id="output-title" className="panel-title">
            Output
          </h2>
          <p className="panel-sub">{subtitle}</p>
        </div>
        <div className="output-chips">
          {execution ? (
            <span className="arch-chip is-success">
              <CheckIcon size={12} /> Real forward pass
            </span>
          ) : null}
          {weightSummary ? (
            <span className={`arch-chip ${weightChipClass}`}>
              {trainingStateLabel(weightSummary.state)}
            </span>
          ) : null}
        </div>
      </header>

      {runtimeError ? (
        <p className="output-note is-error" role="status">
          <ErrorIcon size={14} /> {runtimeError.message}
        </p>
      ) : null}
      {executionError ? (
        <p className="output-note is-error" role="alert">
          <ErrorIcon size={14} /> {executionError}
        </p>
      ) : null}
      {weightSummary ? (
        <p className={`output-note is-provenance is-${weightSummary.state}`} role="note">
          {trainingStateDetail(weightSummary)}
          {untrained ? ' Output values are real forward-pass results, not learned predictions.' : ''}
        </p>
      ) : null}
      {!execution && !runtimeError && !executionError ? (
        <p className="output-note">
          {pending ? 'Running the forward pass…' : 'Run a valid architecture to see the output.'}
        </p>
      ) : null}

      {execution && flat ? (
        <VectorBars
          values={execution.output.data}
          labels={labels}
          unitScale={lastType === 'softmax'}
          ariaLabel="Network output values"
        />
      ) : null}
      {execution && !flat && execution.output.shape.length === 3 ? (
        <TensorPreview
          snapshot={spatialSnapshot}
          theme={theme}
          maxChannels={8}
          variant="expanded"
          emptyLabel="Output captured without a snapshot"
        />
      ) : null}

      {execution ? (
        <p className="output-summary">
          <span className="mono">{execution.summary.backend.toUpperCase()}</span> backend ·{' '}
          <span className="mono">{formatMs(execution.summary.totalMs)}</span> ·{' '}
          {execution.summary.layers.length} layers · batch 1 · sample 0
          {prepared ? ` · source: ${prepared.label}` : ''}
        </p>
      ) : null}
      {execution ? (
        <p className="output-footnote">
          Values are computed by TensorFlow.js from the current weights. Timings are measured wall
          time and may be approximate on WebGL, where kernels can complete asynchronously.
        </p>
      ) : null}
      {backend?.fellBack ? (
        <p className="output-footnote">
          WebGL could not be initialised, so the CPU backend is active. Execution may be slower.
        </p>
      ) : null}
    </section>
  );
}
