import type { MouseEvent, ReactNode } from 'react';
import { FEATURE_COLORMAP, type ThemeName } from '../../design/tokens';
import { FeatureMapCanvas } from '../../components/viz/FeatureMapCanvas';
import { ColorLegend } from './ColorLegend';
import { valueRange } from './traceMath';

/** Inclusive cell bounds of an overlay rectangle, in tensor coordinates. */
export interface TraceRect {
  y0: number;
  x0: number;
  y1: number;
  x1: number;
}

export type TraceRectVariant = 'patch' | 'rf' | 'output';

interface TraceMapProps {
  /** Tensor dimensions of the map (the overlay viewBox uses these). */
  width: number;
  height: number;
  theme: ThemeName;
  /** Row-major single-channel values (colormap mode). */
  values?: Float32Array;
  /** Custom canvas children (e.g. the RGB input image) instead of `values`. */
  children?: ReactNode;
  /** Explicit legend range; computed from `values` when omitted. */
  range?: { min: number; max: number } | null;
  rect?: TraceRect | null;
  rectVariant?: TraceRectVariant;
  /** Click-to-select handler; maps become interactive when provided. */
  onPick?: (x: number, y: number) => void;
  /** Short label shown with the legend, e.g. "Input · ch 0". */
  label: string;
  caption?: ReactNode;
  ariaLabel: string;
  className?: string;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** Outer-map path with a clamped rectangular hole, used to dim everything outside the highlighted window. */
function dimOutsidePath(width: number, height: number, rect: TraceRect): string | null {
  const x0 = clamp(Math.floor(rect.x0), 0, width);
  const y0 = clamp(Math.floor(rect.y0), 0, height);
  const x1 = clamp(Math.ceil(rect.x1 + 1), 0, width);
  const y1 = clamp(Math.ceil(rect.y1 + 1), 0, height);
  if (x1 <= x0 || y1 <= y0) {
    return null;
  }
  return `M0 0 H${width} V${height} H0 Z M${x0} ${y0} H${x1} V${y1} H${x0} Z`;
}

/**
 * A real tensor map (canvas) with an optional overlay rectangle and
 * click-to-select. The base layer is the actual tensor data; the overlay marks
 * the sliding window, the receptive field or the selected output pixel.
 */
export function TraceMap({
  width,
  height,
  theme,
  values,
  children,
  range,
  rect,
  rectVariant = 'patch',
  onPick,
  label,
  caption,
  ariaLabel,
  className,
}: TraceMapProps) {
  const effectiveRange =
    range ?? (values ? valueRange(values) : { min: Number.NaN, max: Number.NaN });

  const handlePick = (event: MouseEvent<HTMLDivElement>) => {
    if (!onPick || width < 1 || height < 1) {
      return;
    }
    const bounds = event.currentTarget.getBoundingClientRect();
    if (bounds.width <= 0 || bounds.height <= 0) {
      return;
    }
    const x = clamp(Math.floor(((event.clientX - bounds.left) / bounds.width) * width), 0, width - 1);
    const y = clamp(Math.floor(((event.clientY - bounds.top) / bounds.height) * height), 0, height - 1);
    onPick(x, y);
  };

  const dimPath = rect ? dimOutsidePath(width, height, rect) : null;
  const rectWidth = rect ? Math.max(1, rect.x1 - rect.x0 + 1) : 0;
  const rectHeight = rect ? Math.max(1, rect.y1 - rect.y0 + 1) : 0;

  return (
    <div className={`trace-map-block${className ? ` ${className}` : ''}`}>
      <div
        className={`trace-map${onPick ? ' is-pickable' : ''}`}
        style={{ aspectRatio: `${width} / ${height}` }}
        onClick={handlePick}
        tabIndex={onPick?0:undefined}
        role={onPick?'group':undefined}
        aria-label={onPick?ariaLabel+'. Use arrow keys to move the trace.':undefined}
        onKeyDown={event=>{
          if(!onPick||!rect||!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(event.key))return;
          event.preventDefault();
          const x=Math.floor((rect.x0+rect.x1)/2),y=Math.floor((rect.y0+rect.y1)/2);
          onPick(clamp(x+Number(event.key==='ArrowRight')-Number(event.key==='ArrowLeft'),0,width-1),
            clamp(y+Number(event.key==='ArrowDown')-Number(event.key==='ArrowUp'),0,height-1));
        }}
        title={onPick ? 'Click to move the trace to this position' : undefined}
      >
        {values ? (
          <FeatureMapCanvas
            values={values}
            width={width}
            height={height}
            colormap={FEATURE_COLORMAP[theme]}
            ariaLabel={ariaLabel}
            title={ariaLabel}
          />
        ) : (
          children
        )}
        {rect ? (
          <svg
            className="trace-map-overlay"
            viewBox={`0 0 ${width} ${height}`}
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            {dimPath ? <path className="trace-map-dim" d={dimPath} fillRule="evenodd" /> : null}
            <rect
              className="trace-map-rect-halo"
              x={rect.x0}
              y={rect.y0}
              width={rectWidth}
              height={rectHeight}
              vectorEffect="non-scaling-stroke"
            />
            <rect
              className={`trace-map-rect is-${rectVariant}`}
              x={rect.x0}
              y={rect.y0}
              width={rectWidth}
              height={rectHeight}
              vectorEffect="non-scaling-stroke"
            />
          </svg>
        ) : null}
      </div>
      <div className="trace-map-legend">
        <div className="trace-map-legend-head">
          <span className="trace-map-label">{label}</span>
          {caption ? <span className="trace-map-caption">{caption}</span> : null}
        </div>
        {values ? (
          <ColorLegend
            kind="sequential"
            min={effectiveRange.min}
            max={effectiveRange.max}
            label="Feature colors"
            compact
          />
        ) : null}
      </div>
    </div>
  );
}
