import { describe, expect, it } from 'vitest';
import { createRandom, hashSeed, mulberry32 } from './prng';

describe('hashSeed', () => {
  it('is deterministic and sensitive to every part', () => {
    expect(hashSeed(42, 'conv1', 'kernel')).toBe(hashSeed(42, 'conv1', 'kernel'));
    expect(hashSeed(42, 'conv1', 'kernel')).not.toBe(hashSeed(43, 'conv1', 'kernel'));
    expect(hashSeed(42, 'conv1', 'kernel')).not.toBe(hashSeed(42, 'conv2', 'kernel'));
    expect(hashSeed(42, 'conv1', 'kernel')).not.toBe(hashSeed(42, 'conv1', 'bias'));
    expect(hashSeed(42, 'conv1', 'kernel')).not.toBe(hashSeed(42, 'conv1kernel'));
    expect(hashSeed('a', 'b')).not.toBe(hashSeed('ab'));
  });

  it('returns unsigned 32-bit integers', () => {
    for (const part of ['a', 'deep-within', 0, 2_147_483_647]) {
      const value = hashSeed(part, 'x');
      expect(Number.isInteger(value)).toBe(true);
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThanOrEqual(0xffffffff);
    }
  });
});

describe('mulberry32', () => {
  it('reproduces the same stream for the same seed and differs across seeds', () => {
    const a = mulberry32(123);
    const b = mulberry32(123);
    const c = mulberry32(124);
    const first = Array.from({ length: 16 }, () => a());
    const second = Array.from({ length: 16 }, () => b());
    const third = Array.from({ length: 16 }, () => c());
    expect(first).toEqual(second);
    expect(first).not.toEqual(third);
  });

  it('stays within [0, 1)', () => {
    const rng = mulberry32(7);
    for (let i = 0; i < 5000; i++) {
      const value = rng();
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThan(1);
    }
  });
});

describe('createRandom', () => {
  it('generates uniform values in range', () => {
    const random = createRandom(99);
    for (let i = 0; i < 2000; i++) {
      const value = random.uniform(-2, 5);
      expect(value).toBeGreaterThanOrEqual(-2);
      expect(value).toBeLessThan(5);
    }
  });

  it('generates normal deviates with the requested mean and standard deviation', () => {
    const random = createRandom(2024);
    const n = 40000;
    let sum = 0;
    let squareSum = 0;
    for (let i = 0; i < n; i++) {
      const value = random.normal(1.5, 0.75);
      sum += value;
      squareSum += value * value;
    }
    const mean = sum / n;
    const std = Math.sqrt(squareSum / n - mean * mean);
    expect(Math.abs(mean - 1.5)).toBeLessThan(0.03);
    expect(Math.abs(std - 0.75)).toBeLessThan(0.03);
  });

  it('produces integers within bounds and rejects invalid bounds', () => {
    const random = createRandom(5);
    for (let i = 0; i < 500; i++) {
      const value = random.int(10);
      expect(Number.isInteger(value)).toBe(true);
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThan(10);
    }
    expect(() => random.int(0)).toThrow(RangeError);
    expect(() => random.int(-3)).toThrow(RangeError);
    expect(() => random.int(1.5)).toThrow(RangeError);
  });
});
