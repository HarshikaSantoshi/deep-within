import { formatParam } from '../../lib/format';
import './viz.css';

interface VectorBarsProps {
  values: Float32Array;
  labels?: readonly string[];
  /** Maximum number of rows rendered; the rest are summarised. */
  maxRows?: number;
  /** Use a fixed [0, 1] scale (e.g. softmax probabilities) instead of max |v|. */
  unitScale?: boolean;
  highlightMax?: boolean;
  ariaLabel?: string;
}

/** Horizontal bars for a real output vector (probabilities or logits). */
export function VectorBars({
  values,
  labels,
  maxRows = 16,
  unitScale = false,
  highlightMax = true,
  ariaLabel,
}: VectorBarsProps) {
  const rows = Math.min(values.length, maxRows);
  let maxAbs = 0;
  let bestIndex = -1;
  let bestValue = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < values.length; i++) {
    const value = values[i] ?? 0;
    const magnitude = Math.abs(value);
    if (magnitude > maxAbs) maxAbs = magnitude;
    if (value > bestValue) {
      bestValue = value;
      bestIndex = i;
    }
  }
  const scale = unitScale ? 1 : Math.max(maxAbs, 1e-12);

  return (
    <div className="vector-bars" role="list" aria-label={ariaLabel ?? 'Output values'}>
      {Array.from({ length: rows }, (_, index) => {
        const value = values[index] ?? 0;
        const label = labels?.[index] ?? `Class ${index}`;
        const width = Math.min(100, (Math.abs(value) / scale) * 100);
        const isBest = highlightMax && index === bestIndex;
        return (
          <div
            key={index}
            className={`vector-row${isBest ? ' is-best' : ''}${value < 0 ? ' is-negative' : ''}`}
            role="listitem"
            aria-label={`${label}: ${formatParam(value)}`}
          >
            <span className="vector-row-label">{label}</span>
            <span className="vector-track" aria-hidden="true">
              <span className="vector-fill" style={{ width: `${width}%` }} />
            </span>
            <span className="vector-row-value">{formatParam(value)}</span>
          </div>
        );
      })}
      {values.length > rows ? (
        <p className="vector-more">
          Showing the first {rows} of {values.length.toLocaleString('en-US')} values.
        </p>
      ) : null}
    </div>
  );
}
