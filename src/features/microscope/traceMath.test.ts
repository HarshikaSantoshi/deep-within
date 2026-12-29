import * as tf from '@tensorflow/tfjs';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { Architecture, LayerNode, TensorSnapshot } from '../../types';
import { computeSpatialPadding } from '../../engine/padding';
import { ModelRuntime } from '../../engine/runtime';
import { ensureCpuBackend, inputNode, convNode, makeArchitecture } from '../../engine/testUtils';
import {
  buildConv2DTrace,
  channelValues,
  clampSelection,
  patchOrigin,
  positionToStep,
  resolveOutputPosition,
  stepToPosition,
  valueRange,
  type Conv2DTraceConfig,
} from './traceMath';

function snap(layerId: string, shape: number[], data: Float32Array): TensorSnapshot {
  const { min, max } = valueRange(data);
  return { layerId, shape, data, min, max };
}

const VALID_2x2: Conv2DTraceConfig = {
  kernelSize: [2, 2],
  strides: [1, 1],
  padding: 'valid',
  filters: 1,
  useBias: true,
};

let baselineTensors = 0;

beforeAll(async () => {
  await ensureCpuBackend();
  baselineTensors = tf.memory().numTensors;
});

afterAll(() => {
  expect(tf.memory().numTensors).toBe(baselineTensors);
});

describe('buildConv2DTrace — arithmetic', () => {
  it('re-derives the output pixel from the patch, kernel and bias (valid padding)', () => {
    // 3×3 input with values 1..9, 2×2 kernel [1,2,3,4], bias 0.5.
    const input = snap('input', [3, 3, 1], Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9]));
    const output = snap('conv', [2, 2, 1], Float32Array.from([0, 0, 0, 0]));
    const kernel = Float32Array.from([1, 2, 3, 4]);
    const bias = Float32Array.from([0.5]);

    const trace = buildConv2DTrace(input, output, kernel, bias, VALID_2x2, {
      outY: 1,
      outX: 1,
      channel: 0,
      filter: 0,
    });

    expect(trace.patch.map((cell) => cell.value)).toEqual([5, 6, 8, 9]);
    expect(trace.patch.every((cell) => !cell.isPadding)).toBe(true);
    expect(trace.patch.map((cell) => cell.product)).toEqual([5, 12, 24, 36]);
    expect(trace.channelSums).toEqual([77]);
    expect(trace.totalSum).toBe(77);
    expect(trace.bias).toBe(0.5);
    expect(trace.computed).toBe(77.5);
    expect(trace.termCount).toBe(4);
    expect(trace.windowOrigin).toEqual({ y: 1, x: 1 });
    // The output snapshot is a stand-in here, so the engine comparison must fail
    // loudly rather than pretend to match.
    expect(trace.matchesEngine).toBe(false);
    expect(trace.delta).toBe(77.5);
  });

  it('flags zero-padding cells for asymmetric same padding', () => {
    // 5×5 input, 4×4 kernel, stride 2, same:
    // out = ceil(5/2) = 3, totalPad = 2·2 + 4 − 5 = 3 → top/left 1, bottom/right 2.
    const input = snap(
      'input',
      [5, 5, 1],
      Float32Array.from({ length: 25 }, (_, i) => i + 1),
    );
    const output = snap('conv', [3, 3, 1], new Float32Array(9));
    const kernel = new Float32Array(16).fill(1);
    const config: Conv2DTraceConfig = {
      kernelSize: [4, 4],
      strides: [2, 2],
      padding: 'same',
      filters: 1,
      useBias: false,
    };

    const topLeft = buildConv2DTrace(input, output, kernel, null, config, {
      outY: 0,
      outX: 0,
      channel: 0,
      filter: 0,
    });
    expect(topLeft.padding).toMatchObject({
      outHeight: 3,
      outWidth: 3,
      padTop: 1,
      padLeft: 1,
      padBottom: 2,
      padRight: 2,
    });
    expect(topLeft.windowOrigin).toEqual({ y: -1, x: -1 });
    // Row ky=0 sits at input row −1 (padding); rows ky≥1 are real but column
    // kx=0 still hangs off the left edge.
    expect(topLeft.patch.slice(0, 4).every((cell) => cell.isPadding)).toBe(true);
    expect(topLeft.patch[4]).toMatchObject({ isPadding: true, inputY: null, inputX: null });
    expect(topLeft.patch[5]).toMatchObject({ isPadding: false, inputY: 0, inputX: 0, value: 1 });
    expect(topLeft.patch[6]).toMatchObject({ isPadding: false, inputY: 0, inputX: 1, value: 2 });
    expect(topLeft.patch[9]).toMatchObject({ isPadding: false, inputY: 1, inputX: 0, value: 6 });
    expect(topLeft.patch[13]).toMatchObject({ isPadding: false, inputY: 2, inputX: 0, value: 11 });
    expect(topLeft.patch.filter((cell) => cell.isPadding)).toHaveLength(7);
    expect(topLeft.bias).toBe(0);

    const bottomRight = buildConv2DTrace(input, output, kernel, null, config, {
      outY: 2,
      outX: 2,
      channel: 0,
      filter: 0,
    });
    // Window starts at input row/col 3 → rows/cols 5–6 fall into the
    // bottom/right padding (padAfter = 2 on both axes).
    expect(bottomRight.windowOrigin).toEqual({ y: 3, x: 3 });
    expect(bottomRight.patch[0]).toMatchObject({ inputY: 3, inputX: 3, value: 19, isPadding: false });
    expect(bottomRight.patch[1]).toMatchObject({ inputY: 3, inputX: 4, value: 20, isPadding: false });
    expect(bottomRight.patch[2]).toMatchObject({ isPadding: true });
    expect(bottomRight.patch[5]).toMatchObject({ inputY: 4, inputX: 4, value: 25, isPadding: false });
    expect(bottomRight.patch[8]).toMatchObject({ isPadding: true });
    expect(bottomRight.patch.filter((cell) => cell.isPadding)).toHaveLength(12);
    // Padded coordinates stay non-negative even when input coordinates go negative.
    expect(topLeft.patch[0]).toMatchObject({ paddedY: 0, paddedX: 0, inputY: null, inputX: null });
  });

  it('accumulates per-channel sums across input channels', () => {
    // 1×2 input, 1×1 kernel, two channels: out = c0·2 + c1·3 + bias.
    const input = snap('input', [1, 2, 2], Float32Array.from([1, 10, 2, 20]));
    const output = snap('conv', [1, 2, 1], new Float32Array(2));
    const kernel = Float32Array.from([2, 3]);
    const bias = Float32Array.from([0.25]);
    const config: Conv2DTraceConfig = {
      kernelSize: [1, 1],
      strides: [1, 1],
      padding: 'valid',
      filters: 1,
      useBias: true,
    };

    const at0 = buildConv2DTrace(input, output, kernel, bias, config, {
      outY: 0,
      outX: 0,
      channel: 0,
      filter: 0,
    });
    expect(at0.channelSums).toEqual([2, 30]);
    expect(at0.totalSum).toBe(32);
    expect(at0.computed).toBe(32.25);

    const at1 = buildConv2DTrace(input, output, kernel, bias, config, {
      outY: 0,
      outX: 1,
      channel: 1,
      filter: 0,
    });
    expect(at1.channelSums).toEqual([4, 60]);
    expect(at1.computed).toBe(64.25);
    // The selected channel drives the patch/kernel grids only (1×1 kernel → one cell).
    expect(at1.patch.map((cell) => cell.value)).toEqual([20]);
    expect(at1.patch.map((cell) => cell.weight)).toEqual([3]);
    expect(at1.patch.map((cell) => cell.product)).toEqual([60]);
  });

  it('clamps out-of-range selections and validates shapes', () => {
    const input = snap('input', [3, 3, 1], new Float32Array(9));
    const output = snap('conv', [2, 2, 1], new Float32Array(4));
    const kernel = new Float32Array(4);
    const bias = Float32Array.from([0]);

    const trace = buildConv2DTrace(input, output, kernel, bias, VALID_2x2, {
      outY: 99,
      outX: -4,
      channel: 7,
      filter: 3,
    });
    expect(trace.selection).toEqual({ outY: 1, outX: 0, channel: 0, filter: 0 });

    expect(() =>
      buildConv2DTrace(input, output, Float32Array.from([1, 2]), bias, VALID_2x2, {
        outY: 0,
        outX: 0,
        channel: 0,
        filter: 0,
      }),
    ).toThrow(/kernel holds 2 values/);

    const flat = snap('flat', [4], new Float32Array(4));
    expect(() =>
      buildConv2DTrace(flat, output, kernel, bias, VALID_2x2, {
        outY: 0,
        outX: 0,
        channel: 0,
        filter: 0,
      }),
    ).toThrow(/spatial \[H, W, C\]/);

    expect(() =>
      buildConv2DTrace(input, output, kernel, null, { ...VALID_2x2, useBias: true }, {
        outY: 0,
        outX: 0,
        channel: 0,
        filter: 0,
      }),
    ).toThrow(/bias must hold 1 values/);
  });
});

describe('selection and position helpers', () => {
  it('clamps selections to tensor dimensions', () => {
    expect(
      clampSelection({ outY: -3, outX: 9, channel: 2, filter: 1 }, {
        outHeight: 4,
        outWidth: 4,
        inChannels: 3,
        filters: 8,
      }),
    ).toEqual({ outY: 0, outX: 3, channel: 2, filter: 1 });
  });

  it('round-trips step ↔ position', () => {
    for (let step = 0; step < 12; step++) {
      const { outY, outX } = stepToPosition(step, 4);
      expect(positionToStep(outY, outX, 4)).toBe(step);
    }
    expect(stepToPosition(6, 4)).toEqual({ outY: 1, outX: 2 });
  });

  it('reports the window origin from padding and stride', () => {
    const padding = computeSpatialPadding([8, 8], [3, 3], [2, 2], 'same');
    expect(patchOrigin(0, 0, padding, [2, 2])).toEqual({ windowY: 0, windowX: 0 });
    expect(patchOrigin(2, 3, padding, [2, 2])).toEqual({ windowY: 4, windowX: 6 });
    const valid = computeSpatialPadding([8, 8], [3, 3], [1, 1], 'valid');
    expect(patchOrigin(1, 2, valid, [1, 1])).toEqual({ windowY: 1, windowX: 2 });
  });

  it('resolves input clicks to covering output positions', () => {
    const same = computeSpatialPadding([8, 8], [3, 3], [2, 2], 'same');
    // stride 2, kernel 3: pixels are covered by two windows; closest centre wins.
    expect(resolveOutputPosition(4, 4, same, [3, 3], [2, 2], 4, 4)).toEqual({ outY: 1, outX: 1 });
    expect(resolveOutputPosition(0, 0, same, [3, 3], [2, 2], 4, 4)).toEqual({ outY: 0, outX: 0 });
    expect(resolveOutputPosition(7, 7, same, [3, 3], [2, 2], 4, 4)).toEqual({ outY: 3, outX: 3 });

    // valid padding with stride 3 leaves gaps; the nearest window centre is used.
    const gap = computeSpatialPadding([8, 8], [2, 2], [3, 3], 'valid');
    expect(gap.outHeight).toBe(3);
    expect(resolveOutputPosition(7, 7, gap, [2, 2], [3, 3], 3, 3)).toEqual({ outY: 2, outX: 2 });
    expect(resolveOutputPosition(1, 1, gap, [2, 2], [3, 3], 3, 3)).toEqual({ outY: 0, outX: 0 });
    // Pixel 2 sits in the gap between windows 0 and 1 → nearest centre (window 1).
    expect(resolveOutputPosition(2, 2, gap, [2, 2], [3, 3], 3, 3)).toEqual({ outY: 1, outX: 1 });
  });

  it('extracts channels and ranges from snapshots', () => {
    const snapshot = snap('x', [2, 2, 2], Float32Array.from([1, 10, 2, 20, 3, 30, 4, 40]));
    expect(Array.from(channelValues(snapshot, 1))).toEqual([10, 20, 30, 40]);
    expect(valueRange(channelValues(snapshot, 0))).toEqual({ min: 1, max: 4 });
    expect(valueRange(new Float32Array(0))).toEqual({ min: 0, max: 0 });
  });
});

describe('buildConv2DTrace — parity with real engine tensors', () => {
  interface ParityCase {
    name: string;
    architecture: Architecture;
    traceLayerId: string;
    /** Snapshot id that feeds the traced layer's input. */
    inputLayerId: string;
  }

  const cases: ParityCase[] = [
    {
      name: 'same padding, stride 2, 3 input channels, bias (asymmetric pad)',
      architecture: makeArchitecture(
        [inputNode(8, 8, 3), convNode('conv1', 4, 3, 2, 'same', true)],
        { id: 'parity-same' },
      ),
      traceLayerId: 'conv1',
      inputLayerId: 'input',
    },
    {
      name: 'valid padding, stride 1, no bias',
      architecture: makeArchitecture(
        [inputNode(7, 7, 1), convNode('conv1', 2, 3, 1, 'valid', false)],
        { id: 'parity-valid' },
      ),
      traceLayerId: 'conv1',
      inputLayerId: 'input',
    },
    {
      name: 'second conv tracing the first conv’s activation',
      architecture: makeArchitecture(
        [
          inputNode(8, 8, 1),
          convNode('conv1', 2, 3, 1, 'same', true),
          convNode('conv2', 3, 3, 2, 'same', true),
        ],
        { id: 'parity-deep' },
      ),
      traceLayerId: 'conv2',
      inputLayerId: 'conv1',
    },
  ];

  for (const testCase of cases) {
    it(`matches every output pixel for ${testCase.name}`, () => {
      const runtime = new ModelRuntime(testCase.architecture);
      try {
        const node = testCase.architecture.layers.find(
          (layer): layer is Extract<LayerNode, { type: 'conv2d' }> => layer.id === testCase.traceLayerId,
        );
        expect(node).toBeDefined();
        if (!node) return;
        const config: Conv2DTraceConfig = {
          kernelSize: node.config.kernelSize,
          strides: node.config.strides,
          padding: node.config.padding,
          filters: node.config.filters,
          useBias: node.config.useBias,
        };

        const [height, width, channels] = runtime.inputShape;
        const values = Float32Array.from({ length: height * width * channels }, (_, i) => {
          // Deterministic, non-uniform values in [0, 1) — no zeros to hide errors.
          return ((i * 37 + 11) % 97) / 97;
        });
        const inputTensor = tf.tensor4d(values, [1, height, width, channels]);
        try {
          const result = runtime.forward(inputTensor, { mode: 'eval', capture: 'all', sampleIndex: 0 });
          try {
            const inputSnapshot = result.snapshots.get(testCase.inputLayerId);
            const outputSnapshot = result.snapshots.get(testCase.traceLayerId);
            expect(inputSnapshot).toBeDefined();
            expect(outputSnapshot).toBeDefined();
            if (!inputSnapshot || !outputSnapshot) return;

            const kernel = runtime.weights.getValues(testCase.traceLayerId, 'kernel');
            const bias = node.config.useBias
              ? runtime.weights.getValues(testCase.traceLayerId, 'bias')
              : null;

            const outHeight = outputSnapshot.shape[0] ?? 0;
            const outWidth = outputSnapshot.shape[1] ?? 0;
            const filters = outputSnapshot.shape[2] ?? 0;
            const inChannels = inputSnapshot.shape[2] ?? 0;
            let checked = 0;
            let worstDelta = 0;
            for (let outY = 0; outY < outHeight; outY++) {
              for (let outX = 0; outX < outWidth; outX++) {
                for (let filter = 0; filter < filters; filter++) {
                  for (let channel = 0; channel < inChannels; channel++) {
                    const trace = buildConv2DTrace(
                      inputSnapshot,
                      outputSnapshot,
                      kernel,
                      bias,
                      config,
                      { outY, outX, channel, filter },
                    );
                    expect(trace.matchesEngine).toBe(true);
                    worstDelta = Math.max(worstDelta, Math.abs(trace.delta));
                    checked += 1;
                  }
                }
              }
            }
            expect(checked).toBe(outHeight * outWidth * filters * inChannels);
            expect(worstDelta).toBeLessThan(1e-3);
          } finally {
            result.dispose();
          }
        } finally {
          inputTensor.dispose();
        }
      } finally {
        runtime.dispose();
      }
    });
  }
});
