import { describe, expect, it } from 'vitest';
import {
  getSampleImage,
  resampleRgba,
  rgbaToInputTensor,
  SAMPLE_IDS,
  SAMPLE_SIZE,
  type RgbaImage,
} from './imageInput';

function solid(width: number, height: number, rgba: [number, number, number, number]): RgbaImage {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    data[i * 4] = rgba[0];
    data[i * 4 + 1] = rgba[1];
    data[i * 4 + 2] = rgba[2];
    data[i * 4 + 3] = rgba[3];
  }
  return { width, height, data };
}

describe('built-in sample images', () => {
  it('generates deterministic 96×96 RGBA images for every sample id', () => {
    expect(SAMPLE_IDS).toHaveLength(6);
    for (const id of SAMPLE_IDS) {
      const image = getSampleImage(id);
      expect(image.width).toBe(SAMPLE_SIZE);
      expect(image.height).toBe(SAMPLE_SIZE);
      expect(image.data).toHaveLength(SAMPLE_SIZE * SAMPLE_SIZE * 4);
      for (let i = 3; i < image.data.length; i += 4) {
        expect(image.data[i]).toBe(255);
      }
      // Cached: same reference on the next call.
      expect(getSampleImage(id)).toBe(image);
    }
  });

  it('produces visually distinct, non-constant samples', () => {
    const digests = SAMPLE_IDS.map((id) => {
      const image = getSampleImage(id);
      const unique = new Set<number>();
      for (let i = 0; i < image.data.length; i += 4) {
        unique.add((image.data[i] ?? 0) * 65536 + (image.data[i + 1] ?? 0) * 256 + (image.data[i + 2] ?? 0));
      }
      expect(unique.size).toBeGreaterThan(8);
      // Deterministic across calls.
      const again = getSampleImage(id, SAMPLE_SIZE);
      expect(Array.from(again.data.slice(0, 64))).toEqual(Array.from(image.data.slice(0, 64)));
      return Array.from(image.data.slice(0, 96)).join(',');
    });
    expect(new Set(digests).size).toBe(SAMPLE_IDS.length);
  });
});

describe('resampleRgba', () => {
  it('preserves a solid colour when downscaling and upscaling', () => {
    const source = solid(4, 4, [40, 120, 200, 255]);
    for (const [w, h] of [
      [2, 2],
      [1, 1],
      [3, 3],
      [8, 8],
      [6, 3],
    ] as const) {
      const resized = resampleRgba(source, w, h);
      expect(resized.width).toBe(w);
      expect(resized.height).toBe(h);
      expect(resized.data).toHaveLength(w * h * 4);
      for (let i = 0; i < w * h; i++) {
        expect(resized.data[i * 4]).toBe(40);
        expect(resized.data[i * 4 + 1]).toBe(120);
        expect(resized.data[i * 4 + 2]).toBe(200);
        expect(resized.data[i * 4 + 3]).toBe(255);
      }
    }
  });

  it('averages the four source pixels when 2×2 → 1×1', () => {
    // Pixels: red, green / blue, white
    const data = new Uint8ClampedArray([
      255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ]);
    const resized = resampleRgba({ width: 2, height: 2, data }, 1, 1);
    expect(Array.from(resized.data)).toEqual([128, 128, 128, 255]);
  });

  it('averages quadrants when 4×4 → 2×2', () => {
    // Top-left quadrant red, top-right green, bottom-left blue, bottom-right white.
    const data = new Uint8ClampedArray(4 * 4 * 4);
    for (let y = 0; y < 4; y++) {
      for (let x = 0; x < 4; x++) {
        const p = (y * 4 + x) * 4;
        const color =
          y < 2 ? (x < 2 ? [200, 0, 0] : [0, 200, 0]) : x < 2 ? [0, 0, 200] : [200, 200, 200];
        data[p] = color[0] ?? 0;
        data[p + 1] = color[1] ?? 0;
        data[p + 2] = color[2] ?? 0;
        data[p + 3] = 255;
      }
    }
    const resized = resampleRgba({ width: 4, height: 4, data }, 2, 2);
    expect(Array.from(resized.data.slice(0, 4))).toEqual([200, 0, 0, 255]);
    expect(Array.from(resized.data.slice(4, 8))).toEqual([0, 200, 0, 255]);
    expect(Array.from(resized.data.slice(8, 12))).toEqual([0, 0, 200, 255]);
    expect(Array.from(resized.data.slice(12, 16))).toEqual([200, 200, 200, 255]);
  });

  it('returns a copy for identical dimensions and rejects invalid targets', () => {
    const source = solid(2, 2, [10, 20, 30, 255]);
    const copy = resampleRgba(source, 2, 2);
    expect(copy).not.toBe(source);
    expect(copy.data).not.toBe(source.data);
    expect(Array.from(copy.data)).toEqual(Array.from(source.data));
    expect(() => resampleRgba(source, 0, 2)).toThrow(RangeError);
    expect(() => resampleRgba(source, 2, 1.5)).toThrow(RangeError);
  });
});

describe('rgbaToInputTensor', () => {
  it('converts RGB pixels to float32 in [0, 1] in row-major NHWC order', () => {
    const data = new Uint8ClampedArray([
      255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ]);
    const tensor = rgbaToInputTensor({ width: 2, height: 2, data }, 2, 2, 3);
    expect(tensor).toBeInstanceOf(Float32Array);
    expect(tensor).toHaveLength(12);
    expect(Array.from(tensor).map((value) => Math.round(value * 255))).toEqual([
      255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255,
    ]);
    for (const value of tensor) {
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThanOrEqual(1);
    }
  });

  it('uses Rec. 709 luma for grayscale inputs', () => {
    const data = new Uint8ClampedArray([
      255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ]);
    const tensor = rgbaToInputTensor({ width: 2, height: 2, data }, 2, 2, 1);
    expect(tensor).toHaveLength(4);
    expect(tensor[0]).toBeCloseTo(0.2126, 4);
    expect(tensor[1]).toBeCloseTo(0.7152, 4);
    expect(tensor[2]).toBeCloseTo(0.0722, 4);
    expect(tensor[3]).toBeCloseTo(1, 4);
  });

  it('resizes to the requested input shape before converting channels', () => {
    const data = new Uint8ClampedArray([
      255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ]);
    const rgb = rgbaToInputTensor({ width: 2, height: 2, data }, 1, 1, 3);
    expect(Array.from(rgb).map((value) => Math.round(value * 255))).toEqual([128, 128, 128]);
    const gray = rgbaToInputTensor({ width: 2, height: 2, data }, 1, 1, 1);
    expect(gray[0]).toBeCloseTo(128 / 255, 3);

    const upscaled = rgbaToInputTensor({ width: 1, height: 1, data: new Uint8ClampedArray([0, 128, 255, 255]) }, 2, 2, 3);
    expect(upscaled).toHaveLength(12);
    for (let i = 0; i < 4; i++) {
      expect(upscaled[i * 3]).toBe(0);
      expect(upscaled[i * 3 + 1]).toBeCloseTo(128 / 255, 2);
      expect(upscaled[i * 3 + 2]).toBe(1);
    }
  });

  it('converts a built-in sample to the exact requested shape', () => {
    const image = getSampleImage('rings');
    const tensor = rgbaToInputTensor(image, 32, 32, 3);
    expect(tensor).toHaveLength(32 * 32 * 3);
    const gray = rgbaToInputTensor(image, 28, 28, 1);
    expect(gray).toHaveLength(28 * 28);
    expect(gray.every((value) => value >= 0 && value <= 1)).toBe(true);
  });
});
