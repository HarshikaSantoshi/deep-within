import {
  FEATURE_COLORMAP,
  WEIGHT_COLORMAP,
  readableTextOn,
  sampleColormapRgb,
  type ThemeName,
} from '../../design/tokens';

/** Colour a value against the sequential feature colormap of the current theme. */
export function featureColor(
  value: number,
  min: number,
  max: number,
  theme: ThemeName,
): { background: string; color: string } | undefined {
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return undefined;
  }
  const span = max - min;
  const t = span > 0 ? (value - min) / span : 0.5;
  const rgb = sampleColormapRgb(FEATURE_COLORMAP[theme], t);
  return {
    background: `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`,
    color: readableTextOn(rgb),
  };
}

/** Colour a signed value with the diverging weight colormap. */
export function signedColor(
  value: number,
  maxAbs: number,
  theme: ThemeName,
): { background: string; color: string } {
  const t = maxAbs > 1e-12 ? (value / maxAbs + 1) / 2 : 0.5;
  const rgb = sampleColormapRgb(WEIGHT_COLORMAP[theme], t);
  return {
    background: `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`,
    color: readableTextOn(rgb),
  };
}
