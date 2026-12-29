import { describe, expect, it } from 'vitest';
import { computeAxisPadding, computeSpatialPadding } from './padding';

describe('computeAxisPadding', () => {
  it.each([
    // in, kernel, stride -> out, padBefore, padAfter (same)
    [4, 3, 2, 2, 0, 1],
    [5, 2, 2, 3, 0, 1],
    [5, 3, 2, 3, 1, 1],
    [6, 3, 2, 3, 0, 1],
    [3, 2, 1, 3, 0, 1],
    [3, 2, 2, 2, 0, 1],
    [1, 3, 2, 1, 1, 1],
    [2, 3, 1, 2, 1, 1],
    [4, 4, 3, 2, 1, 2],
    [6, 1, 1, 6, 0, 0],
    [7, 3, 2, 4, 1, 1],
    [9, 4, 2, 5, 1, 2],
  ])(
    'same padding: in=%i kernel=%i stride=%i → out=%i pads=[%i, %i]',
    (inSize, kernel, stride, outSize, padBefore, padAfter) => {
      expect(computeAxisPadding(inSize, kernel, stride, 'same')).toEqual({
        inSize,
        kernelSize: kernel,
        stride,
        outSize,
        padBefore,
        padAfter,
      });
    },
  );

  it.each([
    [5, 3, 1, 3],
    [5, 3, 2, 2],
    [6, 3, 2, 2],
    [4, 4, 1, 1],
    [1, 1, 5, 1],
    [7, 2, 3, 2],
  ])('valid padding: in=%i kernel=%i stride=%i → out=%i', (inSize, kernel, stride, outSize) => {
    expect(computeAxisPadding(inSize, kernel, stride, 'valid')).toEqual({
      inSize,
      kernelSize: kernel,
      stride,
      outSize,
      padBefore: 0,
      padAfter: 0,
    });
  });

  it('rejects kernels larger than the input with valid padding', () => {
    expect(() => computeAxisPadding(2, 3, 1, 'valid')).toThrow(RangeError);
    expect(() => computeAxisPadding(1, 2, 2, 'valid')).toThrow(RangeError);
  });

  it('rejects non-positive or non-integer dimensions', () => {
    expect(() => computeAxisPadding(0, 3, 1, 'same')).toThrow(RangeError);
    expect(() => computeAxisPadding(4, 0, 1, 'same')).toThrow(RangeError);
    expect(() => computeAxisPadding(4, 3, 0, 'same')).toThrow(RangeError);
    expect(() => computeAxisPadding(4.5, 3, 1, 'same')).toThrow(RangeError);
  });

  it('satisfies the same-padding output and padding identities across a sweep', () => {
    for (let inSize = 1; inSize <= 14; inSize++) {
      for (let kernel = 1; kernel <= 6; kernel++) {
        for (let stride = 1; stride <= 5; stride++) {
          const same = computeAxisPadding(inSize, kernel, stride, 'same');
          expect(same.outSize).toBe(Math.ceil(inSize / stride));
          const total = Math.max((same.outSize - 1) * stride + kernel - inSize, 0);
          expect(same.padBefore).toBe(Math.floor(total / 2));
          expect(same.padBefore + same.padAfter).toBe(total);
          // Every window position must overlap the input at least partially.
          const lastStart = (same.outSize - 1) * stride - same.padBefore;
          expect(lastStart).toBeLessThan(inSize);
          expect(lastStart + kernel).toBeGreaterThan(0);
          // The padded extent is large enough to cover the last window.
          expect(inSize + total).toBeGreaterThanOrEqual((same.outSize - 1) * stride + kernel);

          if (kernel <= inSize) {
            const valid = computeAxisPadding(inSize, kernel, stride, 'valid');
            expect(valid.outSize).toBe(Math.floor((inSize - kernel) / stride) + 1);
            expect(valid.padBefore).toBe(0);
            expect(valid.padAfter).toBe(0);
          } else {
            expect(() => computeAxisPadding(inSize, kernel, stride, 'valid')).toThrow(RangeError);
          }
        }
      }
    }
  });
});

describe('computeSpatialPadding', () => {
  it('handles asymmetric padding independently per axis', () => {
    expect(computeSpatialPadding([5, 4], [2, 3], [2, 1], 'same')).toEqual({
      outHeight: 3,
      outWidth: 4,
      padTop: 0,
      padBottom: 1,
      padLeft: 1,
      padRight: 1,
    });
  });

  it('reports the documented asymmetric examples', () => {
    // 4×4, 3×3 kernel, stride 2, same → 2×2 with one extra row/col at bottom/right.
    expect(computeSpatialPadding([4, 4], [3, 3], [2, 2], 'same')).toEqual({
      outHeight: 2,
      outWidth: 2,
      padTop: 0,
      padBottom: 1,
      padLeft: 0,
      padRight: 1,
    });
    // 5×5, 2×2 kernel, stride 2, same → 3×3 with one extra row/col at bottom/right.
    expect(computeSpatialPadding([5, 5], [2, 2], [2, 2], 'same')).toEqual({
      outHeight: 3,
      outWidth: 3,
      padTop: 0,
      padBottom: 1,
      padLeft: 0,
      padRight: 1,
    });
  });

  it('is zero-padded for valid mode', () => {
    expect(computeSpatialPadding([8, 6], [3, 3], [2, 2], 'valid')).toEqual({
      outHeight: 3,
      outWidth: 2,
      padTop: 0,
      padBottom: 0,
      padLeft: 0,
      padRight: 0,
    });
  });
});
