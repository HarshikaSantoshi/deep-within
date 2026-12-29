import { describe, expect, it } from 'vitest';
import type { KernelInitializer } from '../types';
import {
  biasInitializerValues,
  kernelInitializerScale,
  kernelInitializerValues,
  paramSeed,
  seededKernel,
} from './initializers';
import { createRandom } from './prng';

function meanAndStd(values: Float32Array): { mean: number; std: number } {
  let sum = 0;
  for (const value of values) sum += value;
  const mean = sum / values.length;
  let sq = 0;
  for (const value of values) sq += (value - mean) * (value - mean);
  return { mean, std: Math.sqrt(sq / values.length) };
}

describe('kernelInitializerScale', () => {
  it('computes the documented fan-in/fan-out scales', () => {
    const fanIn = 4;
    const fanOut = 8;
    expect(kernelInitializerScale('glorotUniform', fanIn, fanOut)).toEqual({
      distribution: 'uniform',
      limit: Math.sqrt(6 / 12),
    });
    expect(kernelInitializerScale('glorotNormal', fanIn, fanOut)).toEqual({
      distribution: 'normal',
      std: Math.sqrt(2 / 12),
    });
    expect(kernelInitializerScale('heNormal', fanIn, fanOut)).toEqual({
      distribution: 'normal',
      std: Math.sqrt(2 / 4),
    });
    expect(kernelInitializerScale('heUniform', fanIn, fanOut)).toEqual({
      distribution: 'uniform',
      limit: Math.sqrt(6 / 4),
    });
    expect(kernelInitializerScale('lecunNormal', fanIn, fanOut)).toEqual({
      distribution: 'normal',
      std: Math.sqrt(1 / 4),
    });
    expect(kernelInitializerScale('randomNormal', fanIn, fanOut)).toEqual({
      distribution: 'normal',
      std: 0.05,
    });
  });

  it('rejects non-positive fan values', () => {
    expect(() => kernelInitializerScale('heNormal', 0, 4)).toThrow(RangeError);
    expect(() => kernelInitializerScale('heNormal', 4, -1)).toThrow(RangeError);
  });
});

describe('kernelInitializerValues', () => {
  const uniformKinds: KernelInitializer[] = ['glorotUniform', 'heUniform'];
  const normalKinds: KernelInitializer[] = [
    'glorotNormal',
    'heNormal',
    'lecunNormal',
    'randomNormal',
  ];

  it('keeps uniform samples inside the theoretical limit', () => {
    for (const kind of uniformKinds) {
      const scale = kernelInitializerScale(kind, 12, 6);
      if (scale.distribution !== 'uniform') throw new Error('expected uniform');
      const values = kernelInitializerValues(kind, 4000, 12, 6, createRandom(11));
      for (const value of values) {
        expect(Math.abs(value)).toBeLessThanOrEqual(scale.limit);
      }
    }
  });

  it('produces approximately zero-mean samples with the expected spread', () => {
    const fanIn = 12;
    const fanOut = 6;
    for (const kind of [...uniformKinds, ...normalKinds]) {
      const scale = kernelInitializerScale(kind, fanIn, fanOut);
      const expectedStd =
        scale.distribution === 'uniform' ? scale.limit / Math.sqrt(3) : scale.std;
      const values = kernelInitializerValues(kind, 30000, fanIn, fanOut, createRandom(77));
      const { mean, std } = meanAndStd(values);
      expect(Math.abs(mean), `${kind} mean`).toBeLessThan(0.02 + expectedStd * 0.05);
      expect(Math.abs(std - expectedStd) / expectedStd, `${kind} std`).toBeLessThan(0.06);
    }
  });

  it('is deterministic for the same seed and differs for another seed', () => {
    const a = seededKernel('heNormal', 64, 9, 16, 5);
    const b = seededKernel('heNormal', 64, 9, 16, 5);
    const c = seededKernel('heNormal', 64, 9, 16, 6);
    expect(Array.from(a)).toEqual(Array.from(b));
    expect(Array.from(a)).not.toEqual(Array.from(c));
  });
});

describe('biasInitializerValues', () => {
  it('fills zeros for the zeros initializer', () => {
    const values = biasInitializerValues('zeros', 7, createRandom(3));
    expect(values).toHaveLength(7);
    expect(Array.from(values).every((value) => value === 0)).toBe(true);
  });

  it('uses stddev 0.05 for randomNormal and is deterministic', () => {
    const a = biasInitializerValues('randomNormal', 20000, createRandom(31));
    const b = biasInitializerValues('randomNormal', 20000, createRandom(31));
    expect(Array.from(a)).toEqual(Array.from(b));
    const { mean, std } = meanAndStd(a);
    expect(Math.abs(mean)).toBeLessThan(0.004);
    expect(Math.abs(std - 0.05)).toBeLessThan(0.004);
  });
});

describe('paramSeed', () => {
  it('derives independent seeds from seed, layer id and parameter name', () => {
    expect(paramSeed(1, 'conv1', 'kernel')).toBe(paramSeed(1, 'conv1', 'kernel'));
    expect(paramSeed(1, 'conv1', 'kernel')).not.toBe(paramSeed(2, 'conv1', 'kernel'));
    expect(paramSeed(1, 'conv1', 'kernel')).not.toBe(paramSeed(1, 'conv2', 'kernel'));
    expect(paramSeed(1, 'conv1', 'kernel')).not.toBe(paramSeed(1, 'conv1', 'bias'));
  });
});
