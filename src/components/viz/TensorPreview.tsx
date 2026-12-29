import { useMemo } from 'react';
import {
  FEATURE_COLORMAP,
  WEIGHT_COLORMAP,
  buildColormapLut,
  type ThemeName,
} from '../../design/tokens';
import type { TensorSnapshot } from '../../types';
import { formatParam } from '../../lib/format';
import { FeatureMapCanvas } from './FeatureMapCanvas';
import './viz.css';

interface TensorPreviewProps {
  snapshot?: TensorSnapshot | null;
  theme: ThemeName;
  /** Maximum number of channels shown (the rest are summarised as "+N more"). */
  maxChannels?: number;
  variant?: 'compact' | 'expanded';
  emptyLabel?: string;
}

function ChannelTile({
  snapshot,
  channel,
  theme,
  expanded,
}: {
  snapshot: TensorSnapshot;
  channel: number;
  theme: ThemeName;
  expanded: boolean;
}) {
  const height = snapshot.shape[0] ?? 0;
  const width = snapshot.shape[1] ?? 0;
  const channels = snapshot.shape[2] ?? 1;
  const { values, min, max } = useMemo(() => {
    const count = width * height;
    const data = new Float32Array(count);
    let lo = Number.POSITIVE_INFINITY;
    let hi = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < count; i++) {
      const value = snapshot.data[i * channels + channel] ?? 0;
      data[i] = value;
      if (value < lo) lo = value;
      if (value > hi) hi = value;
    }
    return { values: data, min: lo, max: hi };
  }, [snapshot, channel, width, height, channels]);

  return (
    <div className="map-tile">
      <div className="map-frame">
        <FeatureMapCanvas
          values={values}
          width={width}
          height={height}
          colormap={FEATURE_COLORMAP[theme]}
          ariaLabel={`Feature map channel ${channel}, ${width} by ${height}, range ${formatParam(min)} to ${formatParam(max)}`}
          title={`Channel ${channel} · ${width} × ${height} · range ${formatParam(min)} … ${formatParam(max)} (per-channel normalisation)`}
        />
      </div>
      <span className="map-label">ch {channel}</span>
      {expanded ? (
        <span className="map-range">
          {formatParam(min)} … {formatParam(max)}
        </span>
      ) : null}
    </div>
  );
}

function VectorStrip({
  snapshot,
  theme,
  maxCells,
}: {
  snapshot: TensorSnapshot;
  theme: ThemeName;
  maxCells: number;
}) {
  const length = snapshot.shape[0] ?? snapshot.data.length;
  const cells = Math.min(length, maxCells);
  const { lut, maxAbs } = useMemo(() => {
    let peak = 0;
    for (let i = 0; i < snapshot.data.length; i++) {
      const magnitude = Math.abs(snapshot.data[i] ?? 0);
      if (magnitude > peak) peak = magnitude;
    }
    return { lut: buildColormapLut(WEIGHT_COLORMAP[theme], 256), maxAbs: peak };
  }, [snapshot, theme]);

  return (
    <div className="vector-preview">
      <div
        className="vector-strip"
        role="img"
        aria-label={`Activation vector with ${length} values; showing the first ${cells}`}
      >
        {Array.from({ length: cells }, (_, index) => {
          const value = snapshot.data[index] ?? 0;
          const t = maxAbs > 1e-12 ? (value / maxAbs + 1) / 2 : 0.5;
          const lutIndex = Math.max(0, Math.min(255, Math.round(t * 255)));
          const color = `rgb(${lut[lutIndex * 3] ?? 0}, ${lut[lutIndex * 3 + 1] ?? 0}, ${lut[lutIndex * 3 + 2] ?? 0})`;
          return (
            <span
              key={index}
              className="vector-cell"
              style={{ backgroundColor: color }}
              title={`[${index}] = ${formatParam(value)}`}
            />
          );
        })}
      </div>
      <span className="vector-caption">
        vector · {length.toLocaleString('en-US')} values
        {length > cells ? ` · first ${cells} shown` : ''} · diverging by max |v| = {formatParam(maxAbs)}
      </span>
    </div>
  );
}

/**
 * Preview of a real tensor snapshot:
 *  - spatial [H, W, C]: a grid of channel tiles whose aspect ratio is the real
 *    H:W; each tile is normalised by that channel's actual min/max.
 *  - flat [N]: a diverging colour strip of the leading values.
 */
export function TensorPreview({
  snapshot,
  theme,
  maxChannels = 4,
  variant = 'compact',
  emptyLabel = 'No activation captured',
}: TensorPreviewProps) {
  if (!snapshot) {
    return <div className="tensor-empty">{emptyLabel}</div>;
  }
  if (snapshot.shape.length === 3) {
    const channels = snapshot.shape[2] ?? 0;
    const shown = Math.min(channels, maxChannels);
    const expanded = variant === 'expanded';
    return (
      <div className={`tensor-preview${expanded ? ' is-expanded' : ''}`}>
        <div
          className="preview-grid"
          style={{ gridTemplateColumns: `repeat(${Math.min(shown, expanded ? 4 : 4)}, minmax(0, 1fr))` }}
        >
          {Array.from({ length: shown }, (_, channel) => (
            <ChannelTile
              key={channel}
              snapshot={snapshot}
              channel={channel}
              theme={theme}
              expanded={expanded}
            />
          ))}
        </div>
        {channels > shown ? (
          <span className="preview-more">
            +{channels - shown} more channel{channels - shown === 1 ? '' : 's'}
          </span>
        ) : null}
      </div>
    );
  }
  if (snapshot.shape.length === 1) {
    return (
      <div className={`tensor-preview${variant === 'expanded' ? ' is-expanded' : ''}`}>
        <VectorStrip snapshot={snapshot} theme={theme} maxCells={variant === 'expanded' ? 48 : 24} />
      </div>
    );
  }
  return <div className="tensor-empty">Unsupported tensor rank</div>;
}
