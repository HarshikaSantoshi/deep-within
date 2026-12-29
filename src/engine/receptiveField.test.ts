import { describe, expect, it } from 'vitest';
import type { PaddingMode } from '../types';
import { computeSpatialPadding } from './padding';
import {
  applyKernelReceptiveField,
  globalReceptiveField,
  initialReceptiveField,
  isSpatialReceptiveField,
  receptiveFieldPixelBounds,
  type SpatialReceptiveField,
} from './receptiveField';

interface KernelStep {
  kernel: [number, number];
  strides: [number, number];
  padding: PaddingMode;
}

/**
 * Independent ground truth: propagate the dependency set of one output pixel
 * backwards through the layer chain by enumerating every window element.
 */
function bruteForceDependency(
  chain: readonly KernelStep[],
  inputHW: readonly [number, number],
  outY: number,
  outX: number,
): { yStart: number; yEnd: number; xStart: number; xEnd: number } {
  const shapes: Array<{
    inH: number;
    inW: number;
    padTop: number;
    padLeft: number;
  }> = [];
  let h = inputHW[0];
  let w = inputHW[1];
  for (const step of chain) {
    const pad = computeSpatialPadding([h, w], step.kernel, step.strides, step.padding);
    shapes.push({ inH: h, inW: w, padTop: pad.padTop, padLeft: pad.padLeft });
    h = pad.outHeight;
    w = pad.outWidth;
  }

  let points: Array<[number, number]> = [[outY, outX]];
  for (let index = chain.length - 1; index >= 0; index--) {
    const step = chain[index] as KernelStep;
    const shape = shapes[index] as { inH: number; inW: number; padTop: number; padLeft: number };
    const next = new Set<number>();
    for (const [oy, ox] of points) {
      for (let ky = 0; ky < step.kernel[0]; ky++) {
        const iy = oy * step.strides[0] - shape.padTop + ky;
        if (iy < 0 || iy >= shape.inH) continue;
        for (let kx = 0; kx < step.kernel[1]; kx++) {
          const ix = ox * step.strides[1] - shape.padLeft + kx;
          if (ix < 0 || ix >= shape.inW) continue;
          next.add(iy * 1000 + ix);
        }
      }
    }
    points = Array.from(next).map((code) => [Math.floor(code / 1000), code % 1000]);
  }

  let yStart = Number.POSITIVE_INFINITY;
  let yEnd = Number.NEGATIVE_INFINITY;
  let xStart = Number.POSITIVE_INFINITY;
  let xEnd = Number.NEGATIVE_INFINITY;
  for (const [y, x] of points) {
    if (y < yStart) yStart = y;
    if (y > yEnd) yEnd = y;
    if (x < xStart) xStart = x;
    if (x > xEnd) xEnd = x;
  }
  return { yStart, yEnd, xStart, xEnd };
}

function clampBounds(
  bounds: { yStart: number; yEnd: number; xStart: number; xEnd: number },
  height: number,
  width: number,
) {
  return {
    yStart: Math.max(0, bounds.yStart),
    yEnd: Math.min(height - 1, bounds.yEnd),
    xStart: Math.max(0, bounds.xStart),
    xEnd: Math.min(width - 1, bounds.xEnd),
  };
}

describe('receptive field transitions', () => {
  it('starts at one pixel', () => {
    expect(initialReceptiveField()).toEqual({
      scope: 'spatial',
      size: [1, 1],
      jump: [1, 1],
      center: [0, 0],
    });
    expect(isSpatialReceptiveField(initialReceptiveField())).toBe(true);
  });

  it('tracks size, jump and center through kernels and padding', () => {
    const initial = initialReceptiveField();

    // 5×5, stride 1, no padding.
    const k5 = applyKernelReceptiveField(initial, [5, 5], [1, 1], [0, 0]);
    expect(k5).toEqual({ scope: 'spatial', size: [5, 5], jump: [1, 1], center: [2, 2] });

    // 2×2, stride 2, no padding → half-integer center.
    const k2 = applyKernelReceptiveField(initial, [2, 2], [2, 2], [0, 0]);
    expect(k2).toEqual({ scope: 'spatial', size: [2, 2], jump: [2, 2], center: [0.5, 0.5] });

    // 3×3, stride 2, same padding with padBefore = 0 (4×4 input).
    const k3s2 = applyKernelReceptiveField(initial, [3, 3], [2, 2], [0, 0]);
    expect(k3s2).toEqual({ scope: 'spatial', size: [3, 3], jump: [2, 2], center: [1, 1] });

    // 3×3, stride 2, same padding with padBefore = 1 (5×5 input).
    const k3s2padded = applyKernelReceptiveField(initial, [3, 3], [2, 2], [1, 1]);
    expect(k3s2padded).toEqual({ scope: 'spatial', size: [3, 3], jump: [2, 2], center: [0, 0] });
  });

  it('matches the LeNet-5 receptive field values', () => {
    let rf: SpatialReceptiveField = initialReceptiveField();
    rf = applyKernelReceptiveField(rf, [5, 5], [1, 1], [0, 0]);
    expect(rf).toEqual({ scope: 'spatial', size: [5, 5], jump: [1, 1], center: [2, 2] });
    rf = applyKernelReceptiveField(rf, [2, 2], [2, 2], [0, 0]);
    expect(rf).toEqual({ scope: 'spatial', size: [6, 6], jump: [2, 2], center: [2.5, 2.5] });
    rf = applyKernelReceptiveField(rf, [5, 5], [1, 1], [0, 0]);
    expect(rf).toEqual({ scope: 'spatial', size: [14, 14], jump: [2, 2], center: [6.5, 6.5] });
    rf = applyKernelReceptiveField(rf, [2, 2], [2, 2], [0, 0]);
    expect(rf).toEqual({ scope: 'spatial', size: [16, 16], jump: [4, 4], center: [7.5, 7.5] });
  });

  it('rejects spatial kernels on a global receptive field', () => {
    expect(() => applyKernelReceptiveField(globalReceptiveField([32, 32]), [3, 3], [1, 1], [0, 0])).toThrow();
    expect(isSpatialReceptiveField(globalReceptiveField([28, 28]))).toBe(false);
  });
});

describe('receptiveFieldPixelBounds', () => {
  it('returns inclusive integer bounds for odd and even kernels', () => {
    const k3 = applyKernelReceptiveField(initialReceptiveField(), [3, 3], [1, 1], [0, 0]);
    expect(receptiveFieldPixelBounds(k3, 0, 0)).toEqual({ yStart: 0, yEnd: 2, xStart: 0, xEnd: 2 });
    expect(receptiveFieldPixelBounds(k3, 2, 3)).toEqual({ yStart: 2, yEnd: 4, xStart: 3, xEnd: 5 });

    const k2 = applyKernelReceptiveField(initialReceptiveField(), [2, 2], [1, 1], [0, 0]);
    expect(receptiveFieldPixelBounds(k2, 0, 0)).toEqual({ yStart: 0, yEnd: 1, xStart: 0, xEnd: 1 });
    expect(receptiveFieldPixelBounds(k2, 1, 1)).toEqual({ yStart: 1, yEnd: 2, xStart: 1, xEnd: 2 });

    // Strided 3×3, stride 2, no padding: output (1, 0) is centered at (3, 1).
    const strided = applyKernelReceptiveField(initialReceptiveField(), [3, 3], [2, 2], [0, 0]);
    expect(receptiveFieldPixelBounds(strided, 1, 0)).toEqual({
      yStart: 2,
      yEnd: 4,
      xStart: 0,
      xEnd: 2,
    });
  });

  it('follows the documented LeNet chain bounds', () => {
    let rf: SpatialReceptiveField = initialReceptiveField();
    rf = applyKernelReceptiveField(rf, [5, 5], [1, 1], [0, 0]);
    rf = applyKernelReceptiveField(rf, [2, 2], [2, 2], [0, 0]);
    // size 6, jump 2, center 2.5 → output (0,0) covers input 0..5.
    expect(receptiveFieldPixelBounds(rf, 0, 0)).toEqual({ yStart: 0, yEnd: 5, xStart: 0, xEnd: 5 });
    // output (1,1) is centered at (4.5, 4.5) → 2..7.
    expect(receptiveFieldPixelBounds(rf, 1, 1)).toEqual({ yStart: 2, yEnd: 7, xStart: 2, xEnd: 7 });
  });
});

describe('receptive field vs brute-force dependency tracing', () => {
  const chains: Array<{ name: string; input: [number, number]; steps: KernelStep[] }> = [
    {
      name: 'single conv 3×3 same',
      input: [9, 8],
      steps: [{ kernel: [3, 3], strides: [1, 1], padding: 'same' }],
    },
    {
      name: 'conv + strided pool + even conv',
      input: [9, 8],
      steps: [
        { kernel: [3, 3], strides: [2, 2], padding: 'same' },
        { kernel: [2, 2], strides: [2, 2], padding: 'same' },
        { kernel: [2, 2], strides: [1, 1], padding: 'same' },
      ],
    },
    {
      name: 'asymmetric stride-3 same chain',
      input: [9, 8],
      steps: [
        { kernel: [4, 4], strides: [3, 3], padding: 'same' },
        { kernel: [3, 3], strides: [2, 2], padding: 'same' },
        { kernel: [2, 2], strides: [1, 1], padding: 'valid' },
      ],
    },
    {
      name: 'valid-padding shrinking chain',
      input: [9, 8],
      steps: [
        { kernel: [5, 5], strides: [1, 1], padding: 'valid' },
        { kernel: [2, 2], strides: [2, 2], padding: 'valid' },
        { kernel: [2, 2], strides: [1, 1], padding: 'valid' },
      ],
    },
    {
      name: 'pool borders and 1×1 conv',
      input: [9, 8],
      steps: [
        { kernel: [2, 2], strides: [2, 2], padding: 'same' },
        { kernel: [3, 3], strides: [1, 1], padding: 'same' },
        { kernel: [1, 1], strides: [1, 1], padding: 'valid' },
      ],
    },
    {
      name: 'three stacked even kernels',
      input: [9, 8],
      steps: [
        { kernel: [2, 2], strides: [1, 1], padding: 'same' },
        { kernel: [2, 2], strides: [1, 1], padding: 'same' },
        { kernel: [2, 2], strides: [1, 1], padding: 'same' },
      ],
    },
    {
      name: 'strided pooling stack',
      input: [9, 8],
      steps: [
        { kernel: [3, 3], strides: [2, 2], padding: 'same' },
        { kernel: [3, 3], strides: [2, 2], padding: 'same' },
        { kernel: [2, 2], strides: [2, 2], padding: 'same' },
      ],
    },
    {
      name: 'asymmetric axes',
      input: [9, 8],
      steps: [
        { kernel: [3, 2], strides: [1, 2], padding: 'same' },
        { kernel: [2, 4], strides: [2, 1], padding: 'same' },
        { kernel: [3, 1], strides: [2, 3], padding: 'same' },
      ],
    },
  ];

  it.each(chains)('$name matches window enumeration at every layer and border', ({ input, steps }) => {
    let rf: SpatialReceptiveField = initialReceptiveField();
    let h = input[0];
    let w = input[1];

    for (let depth = 0; depth < steps.length; depth++) {
      const step = steps[depth] as KernelStep;
      const pad = computeSpatialPadding([h, w], step.kernel, step.strides, step.padding);
      rf = applyKernelReceptiveField(rf, step.kernel, step.strides, [pad.padTop, pad.padLeft]);
      h = pad.outHeight;
      w = pad.outWidth;

      const positions: Array<[number, number]> = [
        [0, 0],
        [0, w - 1],
        [h - 1, 0],
        [h - 1, w - 1],
        [Math.floor(h / 2), Math.floor(w / 2)],
      ];
      for (const [oy, ox] of positions) {
        const expected = bruteForceDependency(steps.slice(0, depth + 1), input, oy, ox);
        const actual = clampBounds(receptiveFieldPixelBounds(rf, oy, ox), input[0], input[1]);
        expect(actual, `depth ${depth} pixel (${oy}, ${ox})`).toEqual(expected);
      }
    }
  });
});
