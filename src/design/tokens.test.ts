import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  CHANNEL_COLORS,
  FEATURE_COLORMAP,
  SERIES_COLORS,
  WEIGHT_COLORMAP,
  sampleColormap,
  type Rgb,
} from './tokens';

function rgbToHex([r, g, b]: Rgb): string {
  const hex = (value: number) => value.toString(16).padStart(2, '0');
  return `#${hex(r)}${hex(g)}${hex(b)}`;
}

describe('canvas colormap tokens', () => {
  it('samples endpoints and clamps out-of-range values', () => {
    const map = FEATURE_COLORMAP.light;
    expect(sampleColormap(map, 0)).toBe('rgb(246, 241, 230)');
    expect(sampleColormap(map, 1)).toBe('rgb(35, 43, 124)');
    expect(sampleColormap(map, -4)).toBe('rgb(246, 241, 230)');
    expect(sampleColormap(map, 9)).toBe('rgb(35, 43, 124)');
    expect(sampleColormap(map, Number.NaN)).toBe('rgb(246, 241, 230)');
  });

  it('interpolates between interior stops', () => {
    const map = { id: 'test', label: 'Test', stops: [[0, 0, 0], [100, 200, 40]] } as const;
    expect(sampleColormap(map, 0.5)).toBe('rgb(50, 100, 20)');
  });
});

describe('design token mirror', () => {
  it('keeps every canvas palette color present in tokens.css', () => {
    const css = readFileSync(resolve(process.cwd(), 'src/styles/tokens.css'), 'utf8').toLowerCase();

    const colors = [
      ...FEATURE_COLORMAP.light.stops,
      ...FEATURE_COLORMAP.dark.stops,
      ...WEIGHT_COLORMAP.light.stops,
      ...WEIGHT_COLORMAP.dark.stops,
    ].map(rgbToHex);

    for (const hex of colors) {
      expect(css, `missing ${hex} in tokens.css`).toContain(hex);
    }

    for (const hex of [...CHANNEL_COLORS.light, ...CHANNEL_COLORS.dark, ...SERIES_COLORS.light, ...SERIES_COLORS.dark]) {
      expect(css, `missing ${hex} in tokens.css`).toContain(hex.toLowerCase());
    }
  });

  it('defines both light and dark themes', () => {
    const css = readFileSync(resolve(process.cwd(), 'src/styles/tokens.css'), 'utf8');
    expect(css).toContain(':root[data-theme=\'dark\']');
    expect(css).toContain('--color-bg:');
    expect(readFileSync(resolve(process.cwd(), 'src/styles/base.css'), 'utf8')).toContain(
      'prefers-reduced-motion',
    );
  });
});
