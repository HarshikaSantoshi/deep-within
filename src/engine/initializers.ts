import type { BiasInitializer, KernelInitializer } from '../types';
import { createRandom, hashSeed, type RandomSource } from './prng';

/** Stddev used by the `randomNormal` kernel initializer and bias init (Keras convention). */
export const RANDOM_NORMAL_STDDEV = 0.05;

export type InitializerScale =
  | { distribution: 'uniform'; limit: number }
  | { distribution: 'normal'; std: number };

/** Fan-in/fan-out scaling rules for kernel initializers. */
export function kernelInitializerScale(
  kind: KernelInitializer,
  fanIn: number,
  fanOut: number,
): InitializerScale {
  if (!Number.isFinite(fanIn) || !Number.isFinite(fanOut) || fanIn <= 0 || fanOut <= 0) {
    throw new RangeError(`fanIn and fanOut must be positive, received fanIn=${fanIn}, fanOut=${fanOut}.`);
  }
  switch (kind) {
    case 'glorotUniform':
      return { distribution: 'uniform', limit: Math.sqrt(6 / (fanIn + fanOut)) };
    case 'glorotNormal':
      return { distribution: 'normal', std: Math.sqrt(2 / (fanIn + fanOut)) };
    case 'heNormal':
      return { distribution: 'normal', std: Math.sqrt(2 / fanIn) };
    case 'heUniform':
      return { distribution: 'uniform', limit: Math.sqrt(6 / fanIn) };
    case 'lecunNormal':
      return { distribution: 'normal', std: Math.sqrt(1 / fanIn) };
    case 'randomNormal':
      return { distribution: 'normal', std: RANDOM_NORMAL_STDDEV };
  }
}

/**
 * Per-parameter seed derived from the architecture seed, layer id and parameter
 * name. Adding or reordering layers therefore does not reshuffle other layers'
 * initialized weights.
 */
export function paramSeed(architectureSeed: number, layerId: string, paramName: string): number {
  return hashSeed(architectureSeed, layerId, paramName);
}

export function kernelInitializerValues(
  kind: KernelInitializer,
  size: number,
  fanIn: number,
  fanOut: number,
  random: RandomSource,
): Float32Array {
  const scale = kernelInitializerScale(kind, fanIn, fanOut);
  const values = new Float32Array(size);
  if (scale.distribution === 'uniform') {
    for (let i = 0; i < size; i++) {
      values[i] = random.uniform(-scale.limit, scale.limit);
    }
  } else {
    for (let i = 0; i < size; i++) {
      values[i] = random.normal(0, scale.std);
    }
  }
  return values;
}

export function biasInitializerValues(
  kind: BiasInitializer,
  size: number,
  random: RandomSource,
): Float32Array {
  const values = new Float32Array(size);
  if (kind === 'randomNormal') {
    for (let i = 0; i < size; i++) {
      values[i] = random.normal(0, RANDOM_NORMAL_STDDEV);
    }
  }
  return values;
}

/** Convenience: generate a seeded kernel (used by tests and future tools). */
export function seededKernel(
  kind: KernelInitializer,
  size: number,
  fanIn: number,
  fanOut: number,
  seed: number,
): Float32Array {
  return kernelInitializerValues(kind, size, fanIn, fanOut, createRandom(seed));
}
