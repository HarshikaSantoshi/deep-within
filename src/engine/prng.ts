/**
 * Deterministic pseudo-random numbers for initialization, dropout masks and
 * data shuffling. All randomness in the engine is seeded from plain numbers
 * so identical seeds reproduce identical results across backends and devices.
 */

export type Rng = () => number;

/** FNV-1a hash over the string form of each part, with a final avalanche mix. */
export function hashSeed(...parts: ReadonlyArray<string | number>): number {
  let hash = 0x811c9dc5;
  const text = parts.map((part) => String(part)).join('\u241f');
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  hash ^= hash >>> 16;
  hash = Math.imul(hash, 0x85ebca6b);
  hash ^= hash >>> 13;
  hash = Math.imul(hash, 0xc2b2ae35);
  hash ^= hash >>> 16;
  return hash >>> 0;
}

/** Mulberry32 — small, fast, well-distributed 32-bit PRNG returning [0, 1). */
export function mulberry32(seed: number): Rng {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface RandomSource {
  /** Uniform float in [0, 1). */
  next(): number;
  /** Uniform float in [min, max). */
  uniform(min: number, max: number): number;
  /** Normal deviate via Box–Muller (mean 0, std 1 by default). */
  normal(mean?: number, std?: number): number;
  /** Uniform integer in [0, maxExclusive). */
  int(maxExclusive: number): number;
}

export function createRandom(seed: number): RandomSource {
  const next = mulberry32(seed);
  let spare: number | null = null;

  return {
    next,
    uniform(min, max) {
      return min + (max - min) * next();
    },
    normal(mean = 0, std = 1) {
      if (spare !== null) {
        const cached = spare;
        spare = null;
        return mean + std * cached;
      }
      let u = next();
      while (u <= Number.EPSILON) {
        u = next();
      }
      const v = next();
      const radius = Math.sqrt(-2 * Math.log(u));
      const angle = 2 * Math.PI * v;
      spare = radius * Math.sin(angle);
      return mean + std * (radius * Math.cos(angle));
    },
    int(maxExclusive) {
      if (!Number.isInteger(maxExclusive) || maxExclusive <= 0) {
        throw new RangeError(`int(maxExclusive) expects a positive integer, received ${maxExclusive}.`);
      }
      return Math.floor(next() * maxExclusive);
    },
  };
}
