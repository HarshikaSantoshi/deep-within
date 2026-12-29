import type { ReactNode } from 'react';
import type {
  LayerInference,
  LayerNode,
  ShapeIssue,
  TensorSnapshot,
  WeightOrigin,
} from '../../types';
import type { ThemeName } from '../../design/tokens';
import type { PreparedInput } from '../../hooks/usePreparedInput';
import { categoryClass, LAYER_META } from '../../lib/layerMeta';
import {
  formatInt,
  formatReceptiveField,
  formatReceptiveFieldShort,
  formatShape,
  formatShapeCompact,
  layerConfigSummary,
} from '../../lib/format';
import { TensorPreview } from '../../components/viz/TensorPreview';
import { InputTensorCanvas } from '../../components/viz/InputTensorCanvas';
import { CopyIcon, ErrorIcon, TrashIcon, WarningIcon } from '../../components/ui/icons';

export interface LayerCardProps {
  layer: LayerNode;
  /** 1-based position in the stack (input is 01). */
  index: number;
  inference?: LayerInference;
  issues: readonly ShapeIssue[];
  snapshot?: TensorSnapshot | null;
  selected: boolean;
  onSelect(id: string): void;
  onDuplicate?(id: string): void;
  onDelete?(id: string): void;
  /** Drag handle rendered by the sortable wrapper (non-input layers only). */
  handle?: ReactNode;
  prepared?: PreparedInput | null;
  theme: ThemeName;
  weightOrigin?: WeightOrigin | null;
}

function originLabel(origin: WeightOrigin): string {
  return origin === 'initialized' ? 'seeded' : origin;
}

export function LayerCard({
  layer,
  index,
  inference,
  issues,
  snapshot,
  selected,
  onSelect,
  onDuplicate,
  onDelete,
  handle,
  prepared,
  theme,
  weightOrigin,
}: LayerCardProps) {
  const meta = LAYER_META[layer.type];
  const isInput = layer.type === 'input';
  const params = inference ? inference.params.trainable + inference.params.nonTrainable : null;
  const errors = issues.filter((issue) => issue.severity === 'error');
  const warnings = issues.filter((issue) => issue.severity === 'warning');
  const hasErrors = errors.length > 0;

  return (
    <article
      className={`layer-card${selected ? ' is-selected' : ''}${isInput ? ' is-input' : ''}${hasErrors ? ' has-error' : ''}`}
      data-layer-id={layer.id}
      data-layer-type={layer.type}
    >
      <div className="layer-card-main" onClick={() => onSelect(layer.id)}>
        <div className="layer-handle-col">
          {handle ?? <span className="layer-handle-placeholder" aria-hidden="true" />}
        </div>

        <div className="layer-content">
          <header className="layer-head">
            <button
              type="button"
              className="layer-select-btn"
              aria-pressed={selected}
              aria-label={`Select ${layer.name}`}
              onClick={(event) => {
                event.stopPropagation();
                onSelect(layer.id);
              }}
            >
              <span className="layer-index">{String(index).padStart(2, '0')}</span>
              <span className={`type-badge ${categoryClass(layer.type)}`}>{meta.short}</span>
              <span className="layer-name">{layer.name}</span>
            </button>
            <span className="layer-head-spacer" />
            {weightOrigin ? (
              <span
                className={`origin-pill is-${weightOrigin}`}
                title={
                  weightOrigin === 'initialized'
                    ? 'Weights come from seeded initialization'
                    : weightOrigin === 'manual'
                      ? 'At least one weight was edited by hand'
                      : 'Weights were updated by training'
                }
              >
                {originLabel(weightOrigin)}
              </span>
            ) : null}
            {!isInput && onDuplicate ? (
              <button
                type="button"
                className="icon-btn layer-action"
                aria-label={`Duplicate ${layer.name}`}
                title="Duplicate layer"
                onClick={(event) => {
                  event.stopPropagation();
                  onDuplicate(layer.id);
                }}
              >
                <CopyIcon size={14} />
              </button>
            ) : null}
            {!isInput && onDelete ? (
              <button
                type="button"
                className="icon-btn layer-action is-danger"
                aria-label={`Delete ${layer.name}`}
                title="Delete layer"
                onClick={(event) => {
                  event.stopPropagation();
                  onDelete(layer.id);
                }}
              >
                <TrashIcon size={14} />
              </button>
            ) : null}
          </header>

          <p className="layer-summary">{layerConfigSummary(layer)}</p>

          <div className="layer-meta">
            {inference ? (
              <>
                {isInput ? (
                  <span className="shape-chip is-out" title="Input tensor shape">
                    {formatShapeCompact(inference.outputShape)}
                  </span>
                ) : (
                  <>
                    <span className="shape-chip" title="Input tensor shape">
                      {formatShapeCompact(inference.inputShape)}
                    </span>
                    <span className="shape-arrow" aria-hidden="true">
                      →
                    </span>
                    <span className="shape-chip is-out" title="Output tensor shape">
                      {formatShapeCompact(inference.outputShape)}
                    </span>
                  </>
                )}
                <span className="layer-meta-dot" aria-hidden="true" />
                <span
                  className="meta-text"
                  title={`${formatInt(inference.params.trainable)} trainable · ${formatInt(inference.params.nonTrainable)} non-trainable parameters`}
                >
                  {formatInt(params ?? 0)} params
                </span>
                <span className="layer-meta-dot" aria-hidden="true" />
                <span className="meta-text" title={`Receptive field: ${formatReceptiveField(inference.receptiveField)}`}>
                  {formatReceptiveFieldShort(inference.receptiveField)}
                </span>
              </>
            ) : (
              <span className="meta-text is-muted">Shape unresolved — fix the layers above</span>
            )}
          </div>

          {errors.map((issue, issueIndex) => (
            <p key={`${issue.code}-${issueIndex}`} className="layer-issue is-error" role="note">
              <ErrorIcon size={13} /> {issue.message}
            </p>
          ))}
          {warnings.map((issue, issueIndex) => (
            <p key={`${issue.code}-${issueIndex}`} className="layer-issue is-warning" role="note">
              <WarningIcon size={13} /> {issue.message}
            </p>
          ))}

          {isInput ? (
            prepared ? (
              <div className="layer-preview input-layer-preview">
                <div className="input-layer-frame">
                  <InputTensorCanvas
                    data={prepared.tensor}
                    height={prepared.height}
                    width={prepared.width}
                    channels={prepared.channels}
                    ariaLabel={`Input tensor ${prepared.width} by ${prepared.height}, ${prepared.channels === 1 ? 'grayscale' : 'RGB'}`}
                  />
                </div>
                <p className="layer-preview-caption">
                  input tensor · {formatShape(inference?.outputShape ?? [prepared.height, prepared.width, prepared.channels])} · {prepared.label} · values in [0, 1]
                </p>
              </div>
            ) : (
              <div className="tensor-empty">Choose an input source</div>
            )
          ) : (
            <div className="layer-preview">
              <TensorPreview
                snapshot={snapshot}
                theme={theme}
                maxChannels={selected ? 8 : 4}
                variant={selected ? 'expanded' : 'compact'}
                emptyLabel={
                  inference
                    ? selected
                      ? 'No activation captured yet — a valid forward pass fills this in'
                      : 'No snapshot'
                    : 'Waiting for a valid shape'
                }
              />
              {selected && snapshot && snapshot.shape.length === 3 ? (
                <p className="layer-preview-caption">
                  Real feature maps · per-channel min/max normalisation · tiles keep the true{' '}
                  {snapshot.shape[0]} : {snapshot.shape[1]} geometry
                  {snapshot.shape[2] !== undefined && snapshot.shape[2] > 8
                    ? ` · showing 8 of ${snapshot.shape[2]} channels`
                    : ''}
                </p>
              ) : null}
            </div>
          )}
        </div>
      </div>
    </article>
  );
}
