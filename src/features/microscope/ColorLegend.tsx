import { formatParam } from '../../lib/format';

interface ColorLegendProps {
  kind: 'sequential' | 'diverging';
  min: number;
  max: number;
  /** Accessible name for the colour scale. */
  label: string;
  /** Show only the ramp and numeric ticks (used inside map legends). */
  compact?: boolean;
  className?: string;
}

/**
 * Numerical legend for the canvas colormaps: a ramp matching the theme's
 * feature/weight colormap plus real numeric ticks (min, midpoint, max).
 */
export function ColorLegend({
  kind,
  min,
  max,
  label,
  compact = false,
  className,
}: ColorLegendProps) {
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return null;
  }
  const mid = kind === 'diverging' ? 0 : (min + max) / 2;
  const ticks = [min, mid, max];

  return (
    <div
      className={`color-legend${compact ? ' is-compact' : ''}${className ? ` ${className}` : ''}`}
      role="group"
      aria-label={`${label} color scale`}
    >
      {!compact ? (
        <div className="color-legend-head">
          <span className="color-legend-label">{label}</span>
        </div>
      ) : null}
      <div className={`color-legend-bar is-${kind}`} aria-hidden="true" />
      <div className="color-legend-ticks">
        {ticks.map((tick, index) => (
          <span key={index}>{formatParam(tick)}</span>
        ))}
      </div>
    </div>
  );
}
