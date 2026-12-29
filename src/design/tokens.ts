/**
 * Deep Within — visualization design tokens (TypeScript mirror).
 *
 * Canvas 2D visualizations cannot read CSS custom properties directly, so the
 * palettes used by feature-map, kernel and gradient renderers live here.
 * These values mirror `src/styles/tokens.css`; update both together.
 */

export type ThemeName = 'light' | 'dark';
export type Rgb = readonly [number, number, number];
export type RgbTriple = [number, number, number];

export interface Colormap {
  readonly id: string;
  readonly label: string;
  /** Evenly spaced RGB stops from t = 0 to t = 1. */
  readonly stops: readonly Rgb[];
}

export const THEME_STORAGE_KEY = 'deep-within.theme';

/** Sequential map for feature-map / activation previews. */
export const FEATURE_COLORMAP: Record<ThemeName, Colormap> = {
  light: {
    id: 'ivory-indigo',
    label: 'Ivory → Indigo',
    stops: [
      [246, 241, 230],
      [195, 202, 242],
      [91, 104, 220],
      [35, 43, 124],
    ],
  },
  dark: {
    id: 'midnight-lumen',
    label: 'Midnight → Lumen',
    stops: [
      [7, 11, 24],
      [31, 44, 104],
      [86, 104, 232],
      [87, 230, 216],
    ],
  },
};

/** Diverging map for signed values: kernels, weights and gradients. */
export const WEIGHT_COLORMAP: Record<ThemeName, Colormap> = {
  light: {
    id: 'indigo-ivory-teal',
    label: 'Indigo ↔ Ivory ↔ Teal',
    stops: [
      [52, 66, 184],
      [226, 229, 251],
      [246, 241, 230],
      [216, 242, 240],
      [14, 133, 133],
    ],
  },
  dark: {
    id: 'indigo-midnight-teal',
    label: 'Indigo ↔ Midnight ↔ Teal',
    stops: [
      [129, 144, 255],
      [42, 58, 107],
      [14, 21, 41],
      [27, 79, 85],
      [63, 224, 208],
    ],
  },
};

/** Channel identity colors used for RGB / grayscale legends and axes. */
export const CHANNEL_COLORS: Record<ThemeName, readonly [string, string, string]> = {
  light: ['#d9574a', '#2f9463', '#4654d6'],
  dark: ['#ff8178', '#5fd695', '#8190ff'],
};

/** Categorical series colors for charts (e.g. train vs validation curves). */
export const SERIES_COLORS: Record<ThemeName, readonly string[]> = {
  light: ['#4654d6', '#0e8585', '#9c6410', '#b3261e'],
  dark: ['#8190ff', '#3fe0d0', '#f0b45c', '#ff7d73'],
};

/**
 * Sample a colormap at t ∈ [0, 1] with linear interpolation in sRGB.
 * Returns integer RGB channels.
 */
export function sampleColormapRgb(colormap: Colormap, t: number): RgbTriple {
  const clamped = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0));
  const last = colormap.stops.length - 1;
  if (last <= 0) {
    const only = colormap.stops[0] ?? [0, 0, 0];
    return [only[0], only[1], only[2]];
  }
  const scaled = clamped * last;
  const index = Math.min(last - 1, Math.floor(scaled));
  const fraction = scaled - index;
  const a = colormap.stops[index] ?? [0, 0, 0];
  const b = colormap.stops[index + 1] ?? a;
  return [
    Math.round(a[0] + (b[0] - a[0]) * fraction),
    Math.round(a[1] + (b[1] - a[1]) * fraction),
    Math.round(a[2] + (b[2] - a[2]) * fraction),
  ];
}

/**
 * Sample a colormap at t ∈ [0, 1].
 * Returns an `rgb(r, g, b)` string ready for canvas fillStyle / SVG.
 */
export function sampleColormap(colormap: Colormap, t: number): string {
  const [r, g, b] = sampleColormapRgb(colormap, t);
  return `rgb(${r}, ${g}, ${b})`;
}

/** Precompute a 256-entry RGB lookup table for fast canvas rendering. */
export function buildColormapLut(colormap: Colormap, size = 256): Uint8Array {
  const lut = new Uint8Array(size * 3);
  for (let i = 0; i < size; i++) {
    const [r, g, b] = sampleColormapRgb(colormap, size === 1 ? 0 : i / (size - 1));
    lut[i * 3] = r;
    lut[i * 3 + 1] = g;
    lut[i * 3 + 2] = b;
  }
  return lut;
}

/** Readable text color (dark ink or white) for a given background RGB. */
export function readableTextOn(rgb: Rgb): string {
  const toLinear = (channel: number) => {
    const c = channel / 255;
    return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  };
  const luminance = 0.2126 * toLinear(rgb[0]) + 0.7152 * toLinear(rgb[1]) + 0.0722 * toLinear(rgb[2]);
  return luminance > 0.45 ? 'rgb(18, 22, 30)' : 'rgb(250, 248, 242)';
}
