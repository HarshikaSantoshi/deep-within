import * as tf from '@tensorflow/tfjs';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type {
  BatchNormDetail,
  DropoutMaskDetail,
  TensorSnapshot,
} from '../../types';
import { ModelRuntime } from '../../engine/runtime';
import {
  activationNode,
  avgPoolNode,
  bnNode,
  convNode,
  denseNode,
  dropoutNode,
  ensureCpuBackend,
  flattenNode,
  inputNode,
  makeArchitecture,
  maxPoolNode,
  softmaxNode,
} from '../../engine/testUtils';
import {
  activationFormula,
  applyActivation,
  buildActivationTrace,
  buildBatchNormTrace,
  buildDenseTrace,
  buildDropoutTrace,
  buildFlattenTrace,
  buildHistogram,
  buildPool2DTrace,
  buildSoftmaxTrace,
  computeBatchMoments,
  denseWeightAt,
  flattenIndex,
  sampleActivationCurve,
  sampleDropoutMask,
  softmaxGroupLabel,
  unflattenIndex,
  type ActivationType,
  type Pool2DConfig,
} from './layerTraceMath';

let baselineTensors = 0;

beforeAll(async () => {
  await ensureCpuBackend();
  baselineTensors = tf.memory().numTensors;
});

afterAll(() => {
  expect(tf.memory().numTensors).toBe(baselineTensors);
});

function snap(layerId: string, shape: number[], data: ArrayLike<number>): TensorSnapshot {
  const values = Float32Array.from(data);
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const value of values) {
    if (value < min) min = value;
    if (value > max) max = value;
  }
  return {
    layerId,
    shape,
    data: values,
    min: values.length > 0 ? min : Number.NaN,
    max: values.length > 0 ? max : Number.NaN,
  };
}

describe('activation traces', () => {
  it('applies the real activation formulas and reports parity honestly', () => {
    expect(applyActivation('relu', -2)).toBe(0);
    expect(applyActivation('relu', 2.5)).toBe(2.5);
    expect(applyActivation('leakyRelu', -2, 0.1)).toBeCloseTo(-0.2, 7);
    expect(applyActivation('leakyRelu', 2, 0.1)).toBe(2);
    expect(applyActivation('sigmoid', 0)).toBeCloseTo(0.5, 7);
    expect(applyActivation('tanh', 1)).toBeCloseTo(Math.tanh(1), 7);
    expect(activationFormula('relu')).toContain('max(0, x)');
    expect(activationFormula('sigmoid')).toContain('e⁻ˣ');

    const curve = sampleActivationCurve('relu', 0.2, -2, 2, 5);
    expect(curve).toHaveLength(5);
    expect(curve[0]).toEqual({ x: -2, y: 0 });
    expect(curve[1]).toEqual({ x: -1, y: 0 });
    expect(curve[3]).toEqual({ x: 1, y: 1 });
    expect(curve[4]).toEqual({ x: 2, y: 2 });

    const input = snap('in', [3], [-2, 0, 3]);
    const output = snap('out', [3], [0, 0, 3]);
    const positive = buildActivationTrace(input, output, 'relu', 0.2, 2);
    expect(positive).toMatchObject({
      index: 2,
      x: 3,
      computed: 3,
      engine: 3,
      delta: 0,
      matchesEngine: true,
      inputMin: -2,
      inputMax: 3,
    });
    const negative = buildActivationTrace(input, output, 'relu', 0.2, 0);
    expect(negative).toMatchObject({ x: -2, computed: 0, engine: 0, matchesEngine: true });

    // A tampered output must be flagged, never hidden.
    const wrong = buildActivationTrace(input, snap('out', [3], [0, 0, 2.5]), 'relu', 0.2, 2);
    expect(wrong.matchesEngine).toBe(false);
    expect(wrong.delta).toBeCloseTo(0.5, 7);
  });

  it('matches the live engine for every activation type', () => {
    const types: ActivationType[] = ['relu', 'leakyRelu', 'sigmoid', 'tanh'];
    const values = [-3.5, -1.25, -0.2, 0, 0.4, 1.8, 2.2, -0.75];
    for (const type of types) {
      const runtime = new ModelRuntime(
        makeArchitecture([inputNode(4, 2, 1), activationNode(type, 'act', 0.1)]),
      );
      const input = tf.tensor4d(values, [1, 4, 2, 1]);
      try {
        const result = runtime.forward(input, { mode: 'eval', capture: 'all' });
        try {
          const inputSnapshot = result.snapshots.get('input');
          const outputSnapshot = result.snapshots.get('act');
          expect(inputSnapshot?.data).toHaveLength(values.length);
          expect(outputSnapshot?.data).toHaveLength(values.length);
          for (let i = 0; i < values.length; i++) {
            const trace = buildActivationTrace(
              inputSnapshot!,
              outputSnapshot!,
              type,
              0.1,
              i,
            );
            expect(trace.matchesEngine, `${type}[${i}] Δ=${trace.delta}`).toBe(true);
            expect(trace.engine).toBeCloseTo(outputSnapshot!.data[i] ?? Number.NaN, 6);
          }
        } finally {
          result.dispose();
        }
      } finally {
        input.dispose();
        runtime.dispose();
      }
    }
  });
});

describe('pooling traces', () => {
  const input3x3 = snap('pool-in', [3, 3, 1], [1, 2, 3, 4, 5, 6, 7, 8, 9]);
  const emptyOut = snap('pool-out', [2, 2, 1], [0, 0, 0, 0]);
  const maxSame: Pool2DConfig = {
    kind: 'max',
    poolSize: [2, 2],
    strides: [2, 2],
    padding: 'same',
  };
  const avgSame: Pool2DConfig = { ...maxSame, kind: 'avg' };

  it('excludes padding cells from max windows', () => {
    const topLeft = buildPool2DTrace(input3x3, emptyOut, maxSame, {
      outY: 0,
      outX: 0,
      channel: 0,
    });
    expect(topLeft.cells.map((cell) => cell.value)).toEqual([1, 2, 4, 5]);
    expect(topLeft.cells.every((cell) => !cell.isPadding)).toBe(true);
    expect(topLeft.validCount).toBe(4);
    expect(topLeft.paddingCount).toBe(0);
    expect(topLeft.sum).toBe(12);
    expect(topLeft.divisor).toBe(4);
    expect(topLeft.computed).toBe(5);
    expect(topLeft.argmax).toEqual({ ky: 1, kx: 1, inputY: 1, inputX: 1, value: 5 });
    expect(topLeft.cells[3]?.isWinner).toBe(true);
    expect(topLeft.cells.slice(0, 3).every((cell) => !cell.isWinner)).toBe(true);
    expect(topLeft.matchesEngine).toBe(false); // stand-in output of 0

    const bottomRight = buildPool2DTrace(input3x3, emptyOut, maxSame, {
      outY: 1,
      outX: 1,
      channel: 0,
    });
    expect(bottomRight.padding).toMatchObject({
      outHeight: 2,
      outWidth: 2,
      padTop: 0,
      padLeft: 0,
      padBottom: 1,
      padRight: 1,
    });
    expect(bottomRight.windowOrigin).toEqual({ y: 2, x: 2 });
    expect(bottomRight.cells.map((cell) => cell.value)).toEqual([9, 0, 0, 0]);
    expect(bottomRight.cells.map((cell) => cell.isPadding)).toEqual([false, true, true, true]);
    expect(bottomRight.validCount).toBe(1);
    expect(bottomRight.paddingCount).toBe(3);
    expect(bottomRight.computed).toBe(9);
    expect(bottomRight.argmax).toEqual({ ky: 0, kx: 0, inputY: 2, inputX: 2, value: 9 });
  });

  it('uses only valid cells in the average-pool divisor', () => {
    const topLeft = buildPool2DTrace(input3x3, emptyOut, avgSame, {
      outY: 0,
      outX: 0,
      channel: 0,
    });
    expect(topLeft.validCount).toBe(4);
    expect(topLeft.divisor).toBe(4);
    expect(topLeft.computed).toBe(3);
    expect(topLeft.argmax).toBeNull();
    expect(topLeft.cells.every((cell) => !cell.isWinner)).toBe(true);

    const bottomRight = buildPool2DTrace(input3x3, emptyOut, avgSame, {
      outY: 1,
      outX: 1,
      channel: 0,
    });
    expect(bottomRight.validCount).toBe(1);
    expect(bottomRight.divisor).toBe(1);
    expect(bottomRight.paddingCount).toBe(3);
    expect(bottomRight.computed).toBe(9);
    expect(bottomRight.argmax).toBeNull();
  });

  it('breaks max-pool ties at the first row-major cell', () => {
    const tied = snap('in', [2, 2, 1], [5, 5, 1, 5]);
    const result = buildPool2DTrace(
      tied,
      snap('out', [1, 1, 1], [5]),
      { kind: 'max', poolSize: [2, 2], strides: [2, 2], padding: 'valid' },
      { outY: 0, outX: 0, channel: 0 },
    );
    expect(result.argmax).toEqual({ ky: 0, kx: 0, inputY: 0, inputX: 0, value: 5 });
    expect(result.matchesEngine).toBe(true);
    expect(result.delta).toBe(0);
  });

  it('matches the live engine for max and average pooling with negative border values', () => {
    const values = [-5, -2, -7, -1, -9, -3, -8, -4, -6];
    const expected = {
      max: [-1, -3, -4, -6],
      avg: [-4.25, -5, -6, -6],
    };
    for (const kind of ['max', 'avg'] as const) {
      const runtime = new ModelRuntime(
        makeArchitecture([
          inputNode(3, 3, 1),
          kind === 'max'
            ? maxPoolNode('pool', 2, 2, 'same')
            : avgPoolNode('pool', 2, 2, 'same'),
        ]),
      );
      const input = tf.tensor4d(values, [1, 3, 3, 1]);
      try {
        const result = runtime.forward(input, { mode: 'eval', capture: 'all' });
        try {
          const inputSnapshot = result.snapshots.get('input');
          const outputSnapshot = result.snapshots.get('pool');
          expect(outputSnapshot?.shape).toEqual([2, 2, 1]);
          let index = 0;
          for (let outY = 0; outY < 2; outY++) {
            for (let outX = 0; outX < 2; outX++, index++) {
              const trace = buildPool2DTrace(
                inputSnapshot!,
                outputSnapshot!,
                kind === 'max' ? maxSame : avgSame,
                { outY, outX, channel: 0 },
              );
              expect(trace.matchesEngine, `${kind} (${outY}, ${outX}) Δ=${trace.delta}`).toBe(
                true,
              );
              expect(trace.computed).toBeCloseTo(expected[kind][index] ?? Number.NaN, 5);
              if (kind === 'max') {
                expect(trace.argmax).not.toBeNull();
              } else {
                expect(trace.argmax).toBeNull();
              }
            }
          }
        } finally {
          result.dispose();
        }
      } finally {
        input.dispose();
        runtime.dispose();
      }
    }
  });
});

describe('batch-norm traces', () => {
  const spatialInput = snap(
    'bn-in',
    [2, 2, 2],
    Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]),
  );

  it('computes per-channel population moments for spatial and flat inputs', () => {
    const moments = computeBatchMoments(spatialInput);
    expect(moments.channels).toBe(2);
    expect(moments.axes).toEqual([0, 1, 2]);
    expect(moments.countPerChannel).toBe(4);
    expect(Array.from(moments.mean)).toEqual([4, 5]);
    expect(Array.from(moments.variance)).toEqual([5, 5]);

    const flat = snap('bn-flat', [3], [3, 6, 9]);
    const flatMoments = computeBatchMoments(flat);
    expect(flatMoments.channels).toBe(3);
    expect(flatMoments.axes).toEqual([0]);
    expect(flatMoments.countPerChannel).toBe(1);
    expect(Array.from(flatMoments.mean)).toEqual([3, 6, 9]);
    expect(Array.from(flatMoments.variance)).toEqual([0, 0, 0]);
  });

  it('re-derives affine normalization from the selected channel statistics', () => {
    const moments = computeBatchMoments(spatialInput);
    const trace = buildBatchNormTrace(
      spatialInput,
      snap('bn-out', [2, 2, 2], new Float32Array(8)),
      {
        mode: 'eval',
        source: 'moving',
        mean: moments.mean,
        variance: moments.variance,
        epsilon: 0.001,
        gamma: [1.5, -2],
        beta: [0.5, 1],
        scale: true,
        center: true,
        flatIndex: 5,
      },
    );
    const invStd = 1 / Math.sqrt(5 + 0.001);
    expect(trace).toMatchObject({
      spatial: true,
      channels: 2,
      flatIndex: 5,
      channel: 1,
      y: 1,
      x: 0,
      input: 6,
      statMean: 5,
      statVariance: 5,
      epsilon: 0.001,
      gamma: -2,
      beta: 1,
      engine: 0,
      matchesEngine: false,
    });
    expect(trace.invStd).toBeCloseTo(invStd, 8);
    expect(trace.normalized).toBeCloseTo(invStd, 8);
    expect(trace.computed).toBeCloseTo(-2 * invStd + 1, 8);
    expect(trace.delta).toBeCloseTo(trace.computed, 8);
    expect(Array.from(trace.distribution.values)).toEqual([2, 4, 6, 8]);
    expect(trace.distribution).toMatchObject({ count: 4, min: 2, max: 8, mean: 5 });
    expect(trace.distribution.std).toBeCloseTo(Math.sqrt(5), 5);
  });

  it('treats disabled scale/center as exact identity parameters and rejects missing real weights', () => {
    const moments = computeBatchMoments(spatialInput);
    const noAffine = buildBatchNormTrace(
      spatialInput,
      snap('bn-out', [2, 2, 2], new Float32Array(8)),
      {
        mode: 'train',
        source: 'batch',
        mean: moments.mean,
        variance: moments.variance,
        epsilon: 0,
        scale: false,
        center: false,
        flatIndex: 0,
      },
    );
    expect(noAffine.gamma).toBe(1);
    expect(noAffine.beta).toBe(0);
    expect(noAffine.computed).toBe((1 - 4) / Math.sqrt(5));

    expect(() =>
      buildBatchNormTrace(spatialInput, snap('bn-out', [2, 2, 2], new Float32Array(8)), {
        mode: 'eval',
        source: 'moving',
        mean: moments.mean,
        variance: moments.variance,
        epsilon: 0.001,
        scale: true,
        center: false,
        flatIndex: 0,
      }),
    ).toThrow(/gamma/);
    expect(() =>
      buildBatchNormTrace(spatialInput, snap('bn-out', [2, 2, 2], new Float32Array(8)), {
        mode: 'eval',
        source: 'moving',
        mean: moments.mean,
        variance: moments.variance,
        epsilon: 0.001,
        scale: false,
        center: true,
        flatIndex: 0,
      }),
    ).toThrow(/beta/);
  });

  it('matches the live engine in eval and train modes and reports the stats it used', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([
        inputNode(2, 2, 3),
        bnNode('bn', { epsilon: 0.01, momentum: 0.9, center: true, scale: true }),
      ]),
    );
    runtime.weights.setValues('bn', 'gamma', [1.5, -0.5, 2]);
    runtime.weights.setValues('bn', 'beta', [0.1, 0.2, -0.3]);
    runtime.weights.setValues('bn', 'movingMean', [0.25, -0.5, 1]);
    runtime.weights.setValues('bn', 'movingVariance', [2, 3, 4]);
    const input = tf.tensor4d(
      Float32Array.from({ length: 12 }, (_, i) => i + 1),
      [1, 2, 2, 3],
    );
    const gamma = runtime.weights.getValues('bn', 'gamma');
    const beta = runtime.weights.getValues('bn', 'beta');
    try {
      const evalResult = runtime.forward(input, {
        mode: 'eval',
        capture: 'all',
        captureDetails: true,
      });
      try {
        const detail = evalResult.layerDetails.get('bn') as BatchNormDetail | undefined;
        const evalInput = evalResult.snapshots.get('input');
        const evalOutput = evalResult.snapshots.get('bn');
        expect(detail).toBeDefined();
        expect(detail?.source).toBe('moving');
        expect(Array.from(detail?.mean ?? [])).toEqual([0.25, -0.5, 1]);
        expect(Array.from(detail?.variance ?? [])).toEqual([2, 3, 4]);
        expect(evalInput?.shape).toEqual([2, 2, 3]);
        expect(evalOutput?.shape).toEqual([2, 2, 3]);
        for (const flatIndex of [0, 5, 7, 11]) {
          const trace = buildBatchNormTrace(
            evalInput!,
            evalOutput!,
            {
              mode: 'eval',
              source: 'moving',
              mean: detail!.mean,
              variance: detail!.variance,
              epsilon: detail!.epsilon,
              gamma,
              beta,
              scale: true,
              center: true,
              flatIndex,
            },
          );
          expect(trace.matchesEngine, `eval[${flatIndex}] Δ=${trace.delta}`).toBe(true);
          expect(trace.mode).toBe('eval');
        }
      } finally {
        evalResult.dispose();
      }

      const trainResult = runtime.forward(input, {
        mode: 'train',
        rngSeed: 5,
        updateMovingStats: false,
        capture: 'all',
        captureDetails: true,
      });
      try {
        const detail = trainResult.layerDetails.get('bn') as BatchNormDetail | undefined;
        const trainInput = trainResult.snapshots.get('input');
        const trainOutput = trainResult.snapshots.get('bn');
        expect(detail).toMatchObject({
          kind: 'batchNorm',
          mode: 'train',
          source: 'batch',
          axes: [0, 1, 2],
        });
        const expectedMoments = computeBatchMoments(trainInput!);
        for (let c = 0; c < 3; c++) {
          expect(detail?.mean[c]).toBeCloseTo(expectedMoments.mean[c] ?? Number.NaN, 5);
          expect(detail?.variance[c]).toBeCloseTo(expectedMoments.variance[c] ?? Number.NaN, 4);
        }
        for (const flatIndex of [0, 5, 7, 11]) {
          const trace = buildBatchNormTrace(
            trainInput!,
            trainOutput!,
            {
              mode: 'train',
              source: 'batch',
              mean: detail!.mean,
              variance: detail!.variance,
              epsilon: detail!.epsilon,
              gamma,
              beta,
              scale: true,
              center: true,
              flatIndex,
            },
          );
          expect(trace.matchesEngine, `train[${flatIndex}] Δ=${trace.delta}`).toBe(true);
          expect(trace.mode).toBe('train');
        }
        // Frozen moving stats must not change under updateMovingStats=false.
        expect(Array.from(runtime.weights.getValues('bn', 'movingMean'))).toEqual([0.25, -0.5, 1]);
        expect(Array.from(runtime.weights.getValues('bn', 'movingVariance'))).toEqual([2, 3, 4]);
      } finally {
        trainResult.dispose();
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('normalizes flat features using batch statistics (axes [0])', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(2, 2, 1), flattenNode('flat'), bnNode('bn')]),
    );
    runtime.weights.setValues('bn', 'beta', [0.1, 0.2, 0.3, 0.4]);
    const input = tf.tensor4d(Float32Array.from([1, 4, 2, 3]), [1, 2, 2, 1]);
    try {
      const result = runtime.forward(input, {
        mode: 'train',
        updateMovingStats: false,
        capture: 'all',
        captureDetails: true,
      });
      try {
        const detail = result.layerDetails.get('bn') as BatchNormDetail | undefined;
        const flatSnapshot = result.snapshots.get('flat');
        const outputSnapshot = result.snapshots.get('bn');
        expect(detail).toMatchObject({ mode: 'train', source: 'batch', axes: [0] });
        expect(Array.from(detail?.mean ?? [])).toEqual([1, 4, 2, 3]);
        expect(Array.from(detail?.variance ?? [])).toEqual([0, 0, 0, 0]);
        const gamma = runtime.weights.getValues('bn', 'gamma');
        const beta = runtime.weights.getValues('bn', 'beta');
        for (let flatIndex = 0; flatIndex < 4; flatIndex++) {
          const trace = buildBatchNormTrace(flatSnapshot!, outputSnapshot!, {
            mode: 'train',
            source: 'batch',
            mean: detail!.mean,
            variance: detail!.variance,
            epsilon: detail!.epsilon,
            gamma,
            beta,
            scale: true,
            center: true,
            flatIndex,
          });
          expect(trace.spatial).toBe(false);
          expect(trace.y).toBeNull();
          expect(trace.x).toBeNull();
          expect(trace.channel).toBe(flatIndex);
          expect(trace.distribution.count).toBe(1);
          expect(trace.matchesEngine, `flat[${flatIndex}] Δ=${trace.delta}`).toBe(true);
        }
      } finally {
        result.dispose();
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('builds honest pixel histograms', () => {
    const histogram = buildHistogram([0, 1, 2, 3, 4], 2);
    expect(histogram.min).toBe(0);
    expect(histogram.max).toBe(4);
    expect(histogram.counts).toEqual([2, 3]);
    expect(histogram.total).toBe(5);

    const constant = buildHistogram([2, 2, 2], 4);
    expect(constant.min).toBe(2);
    expect(constant.max).toBe(2);
    expect(constant.counts).toEqual([3, 0, 0, 0]);

    const empty = buildHistogram([], 3);
    expect(empty.total).toBe(0);
    expect(empty.counts).toEqual([0, 0, 0]);
    expect(Number.isNaN(empty.min)).toBe(true);
  });
});

describe('dropout traces', () => {
  it('re-derives the seeded inverted mask and never applies scaling in eval mode', () => {
    const input = snap('drop-in', [2, 2, 1], [1, 2, 3, 4]);
    const train = buildDropoutTrace(input, snap('drop-out', [2, 2, 1], [2, 0, 6, 0]), {
      mode: 'train',
      rate: 0.5,
      keepProb: 0.5,
      scale: 2,
      applied: true,
      mask: Float32Array.from([2, 0, 2, 0]),
      flatIndex: 2,
    });
    expect(train).toMatchObject({
      mode: 'train',
      rate: 0.5,
      keepProb: 0.5,
      scale: 2,
      applied: true,
      hasMask: true,
      maskValue: 2,
      input: 3,
      computed: 6,
      engine: 6,
      delta: 0,
      matchesEngine: true,
      total: 4,
      keptCount: 2,
      droppedCount: 2,
    });

    const dropped = buildDropoutTrace(input, snap('drop-out', [2, 2, 1], [2, 0, 6, 0]), {
      mode: 'train',
      rate: 0.5,
      keepProb: 0.5,
      scale: 2,
      applied: true,
      mask: Float32Array.from([2, 0, 2, 0]),
      flatIndex: 1,
    });
    expect(dropped).toMatchObject({
      input: 2,
      maskValue: 0,
      computed: 0,
      engine: 0,
      matchesEngine: true,
    });

    const evalTrace = buildDropoutTrace(
      input,
      snap('drop-out', [2, 2, 1], [1, 2, 3, 4]),
      {
        mode: 'eval',
        rate: 0.5,
        keepProb: 0.5,
        scale: 1,
        applied: false,
        mask: null,
        flatIndex: 3,
      },
    );
    expect(evalTrace).toMatchObject({
      mode: 'eval',
      applied: false,
      hasMask: false,
      maskValue: 1,
      input: 4,
      computed: 4,
      engine: 4,
      matchesEngine: true,
      keptCount: 4,
      droppedCount: 0,
    });
  });

  it('slices the sample-0 mask from a full-batch capture', () => {
    const fullBatch: DropoutMaskDetail = {
      kind: 'dropout',
      mode: 'train',
      rate: 0.5,
      keepProb: 0.5,
      scale: 2,
      applied: true,
      shape: [2, 2, 2, 1],
      mask: Float32Array.from([2, 0, 2, 0, 0, 2, 0, 2]),
    };
    expect(Array.from(sampleDropoutMask(fullBatch, 4) ?? [])).toEqual([2, 0, 2, 0]);
    expect(Array.from(sampleDropoutMask(fullBatch, 99) ?? [])).toEqual([2, 0, 2, 0, 0, 2, 0, 2]);
    expect(sampleDropoutMask({ ...fullBatch, mask: null }, 4)).toBeNull();
  });

  it('matches the live engine in train and eval modes using the reported mask', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(2, 2, 1), dropoutNode('drop', 0.5)]),
    );
    const values = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
    const input = tf.tensor4d(values, [2, 2, 2, 1]);
    try {
      const trainResult = runtime.forward(input, {
        mode: 'train',
        rngSeed: 42,
        capture: 'all',
        captureDetails: true,
      });
      try {
        const detail = trainResult.layerDetails.get('drop') as DropoutMaskDetail | undefined;
        const inputSnapshot = trainResult.snapshots.get('input');
        const outputSnapshot = trainResult.snapshots.get('drop');
        expect(inputSnapshot?.shape).toEqual([2, 2, 1]);
        expect(outputSnapshot?.shape).toEqual([2, 2, 1]);
        expect(detail?.mask).toHaveLength(8);
        const sampleMask = sampleDropoutMask(detail!, 4);
        expect(sampleMask).not.toBeNull();
        let dropped = 0;
        for (let i = 0; i < 4; i++) {
          const trace = buildDropoutTrace(inputSnapshot!, outputSnapshot!, {
            mode: detail!.mode,
            rate: detail!.rate,
            keepProb: detail!.keepProb,
            scale: detail!.scale,
            applied: detail!.applied,
            mask: sampleMask,
            flatIndex: i,
          });
          expect(trace.matchesEngine, `train[${i}] Δ=${trace.delta}`).toBe(true);
          expect(trace.input).toBeCloseTo(values[i] ?? Number.NaN, 6);
          if (trace.maskValue === 0) dropped++;
        }
        expect(dropped).toBeGreaterThan(0);
      } finally {
        trainResult.dispose();
      }

      const evalResult = runtime.forward(input, {
        mode: 'eval',
        capture: 'all',
        captureDetails: true,
      });
      try {
        const detail = evalResult.layerDetails.get('drop') as DropoutMaskDetail | undefined;
        const inputSnapshot = evalResult.snapshots.get('input');
        const outputSnapshot = evalResult.snapshots.get('drop');
        expect(detail).toMatchObject({ mode: 'eval', applied: false, mask: null });
        const sampleMask = detail?.mask ? sampleDropoutMask(detail, 4) : null;
        for (let i = 0; i < 4; i++) {
          const trace = buildDropoutTrace(inputSnapshot!, outputSnapshot!, {
            mode: 'eval',
            rate: detail!.rate,
            keepProb: detail!.keepProb,
            scale: detail!.scale,
            applied: detail!.applied,
            mask: sampleMask,
            flatIndex: i,
          });
          expect(trace.matchesEngine).toBe(true);
          expect(trace.maskValue).toBe(1);
          expect(trace.computed).toBe(trace.engine);
          expect(trace.droppedCount).toBe(0);
        }
      } finally {
        evalResult.dispose();
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});

describe('flatten traces', () => {
  it('maps flat indices to and from NHWC coordinates', () => {
    expect(flattenIndex(0, 1, 2, 2, 3)).toBe(5);
    expect(unflattenIndex(5, 2, 3)).toEqual({ y: 0, x: 1, c: 2 });
    expect(unflattenIndex(7, 2, 3)).toEqual({ y: 1, x: 0, c: 1 });
    expect(unflattenIndex(11, 2, 3)).toEqual({ y: 1, x: 1, c: 2 });
    for (let flat = 0; flat < 12; flat++) {
      const coords = unflattenIndex(flat, 2, 3);
      expect(flattenIndex(coords.y, coords.x, coords.c, 2, 3)).toBe(flat);
    }
  });

  it('re-derives the flat value and clamps indices instead of guessing', () => {
    const data = Float32Array.from({ length: 12 }, (_, i) => i);
    const input = snap('flat-in', [2, 2, 3], data);
    const output = snap('flat-out', [12], data);
    const mid = buildFlattenTrace(input, output, 5);
    expect(mid).toMatchObject({
      height: 2,
      width: 2,
      channels: 3,
      total: 12,
      flatIndex: 5,
      y: 0,
      x: 1,
      c: 2,
      input: 5,
      engine: 5,
      delta: 0,
      matchesEngine: true,
    });
    const clamped = buildFlattenTrace(input, output, 999);
    expect(clamped).toMatchObject({ flatIndex: 11, y: 1, x: 1, c: 2, input: 11, engine: 11 });
    const mismatch = buildFlattenTrace(
      input,
      snap('flat-out', [12], data.map((value, index) => (index === 5 ? 99 : value))),
      5,
    );
    expect(mismatch.matchesEngine).toBe(false);
    expect(mismatch.delta).toBe(-94);
  });

  it('matches the live engine row-major flatten for every output index', () => {
    const values = Float32Array.from({ length: 12 }, (_, i) => i);
    const runtime = new ModelRuntime(makeArchitecture([inputNode(2, 2, 3), flattenNode('flat')]));
    const input = tf.tensor4d(values, [1, 2, 2, 3]);
    try {
      const result = runtime.forward(input, { mode: 'eval', capture: 'all' });
      try {
        const inputSnapshot = result.snapshots.get('input');
        const outputSnapshot = result.snapshots.get('flat');
        expect(inputSnapshot?.shape).toEqual([2, 2, 3]);
        expect(outputSnapshot?.shape).toEqual([12]);
        for (let flat = 0; flat < 12; flat++) {
          const trace = buildFlattenTrace(inputSnapshot!, outputSnapshot!, flat);
          expect(trace.matchesEngine, `flat[${flat}] Δ=${trace.delta}`).toBe(true);
          expect(trace.engine).toBe(flat);
          expect(trace.input).toBe(flat);
          expect(flattenIndex(trace.y, trace.x, trace.c, trace.width, trace.channels)).toBe(flat);
        }
        expect(buildFlattenTrace(inputSnapshot!, outputSnapshot!, 5)).toMatchObject({
          y: 0,
          x: 1,
          c: 2,
        });
        expect(buildFlattenTrace(inputSnapshot!, outputSnapshot!, 7)).toMatchObject({
          y: 1,
          x: 0,
          c: 1,
        });
      } finally {
        result.dispose();
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});

describe('dense traces', () => {
  it('re-derives the weighted sum, running partial sum and bias honestly', () => {
    const input = snap('dense-in', [3], [1, -2, 3]);
    const kernel = Float32Array.from([2, -1, 0.5, 4, -3, 2]);
    const bias = Float32Array.from([0.5, -1]);
    const emptyOut = snap('dense-out', [2], [0, 0]);
    expect(denseWeightAt(kernel, 2, 2, 0)).toBe(-3);
    expect(denseWeightAt(kernel, 2, 1, 1)).toBe(4);

    const second = buildDenseTrace(
      input,
      emptyOut,
      kernel,
      bias,
      { inFeatures: 3, units: 2, useBias: true },
      { unit: 1, term: 1 },
    );
    expect(second).toMatchObject({
      inFeatures: 3,
      units: 2,
      unit: 1,
      term: 1,
      x: -2,
      weight: 4,
      product: -8,
      partialSum: -9,
      totalSum: -3,
      bias: -1,
      computed: -4,
      engine: 0,
      delta: -4,
      matchesEngine: false,
    });

    const matching = buildDenseTrace(
      input,
      snap('dense-out', [2], [-7.5, -4]),
      kernel,
      bias,
      { inFeatures: 3, units: 2, useBias: true },
      { unit: 0, term: 2 },
    );
    expect(matching).toMatchObject({
      partialSum: -8,
      totalSum: -8,
      bias: 0.5,
      computed: -7.5,
      engine: -7.5,
      delta: 0,
      matchesEngine: true,
    });

    const noBias = buildDenseTrace(
      input,
      snap('dense-out', [2], [-8, -3]),
      kernel,
      null,
      { inFeatures: 3, units: 2, useBias: false },
      { unit: 99, term: 99 },
    );
    expect(noBias).toMatchObject({
      unit: 1,
      term: 2,
      x: 3,
      weight: 2,
      product: 6,
      totalSum: -3,
      bias: 0,
      computed: -3,
      engine: -3,
      matchesEngine: true,
    });

    expect(() =>
      buildDenseTrace(
        input,
        emptyOut,
        kernel,
        null,
        { inFeatures: 3, units: 2, useBias: true },
        { unit: 0, term: 0 },
      ),
    ).toThrow(/bias/);
    expect(() =>
      buildDenseTrace(
        input,
        emptyOut,
        kernel.subarray(0, 4),
        bias,
        { inFeatures: 3, units: 2, useBias: true },
        { unit: 0, term: 0 },
      ),
    ).toThrow(/kernel/);
  });

  it('matches the live engine for every unit/term with and without bias', () => {
    const inputValues = Float32Array.from([0.5, -1, 2, 0.25]);
    for (const useBias of [true, false]) {
      const units = 3;
      const runtime = new ModelRuntime(
        makeArchitecture(
          [inputNode(2, 2, 1), flattenNode('flat'), denseNode('fc', units, useBias)],
          { seed: 77 },
        ),
      );
      const kernel = Float32Array.from([
        0.5, -0.25, 1, 1.5, 0.75, -0.5, -1, 2, 0.25, 0.125, -1.5, 0.5,
      ]);
      const bias = Float32Array.from([0.5, -1, 2]);
      runtime.weights.setValues('fc', 'kernel', kernel);
      if (useBias) runtime.weights.setValues('fc', 'bias', bias);
      const input = tf.tensor4d(inputValues, [1, 2, 2, 1]);
      try {
        const result = runtime.forward(input, { mode: 'eval', capture: 'all' });
        try {
          const inputSnapshot = result.snapshots.get('flat');
          const outputSnapshot = result.snapshots.get('fc');
          expect(inputSnapshot?.shape).toEqual([4]);
          expect(outputSnapshot?.shape).toEqual([units]);
          const kernelValues = runtime.weights.getValues('fc', 'kernel');
          const biasValues = useBias ? runtime.weights.getValues('fc', 'bias') : null;
          for (let unit = 0; unit < units; unit++) {
            for (let term = 0; term < 4; term++) {
              const trace = buildDenseTrace(
                inputSnapshot!,
                outputSnapshot!,
                kernelValues,
                biasValues,
                { inFeatures: 4, units, useBias },
                { unit, term },
              );
              expect(trace.matchesEngine, `unit ${unit} term ${term} Δ=${trace.delta}`).toBe(true);
              expect(trace.engine).toBeCloseTo(outputSnapshot!.data[unit] ?? Number.NaN, 6);
              expect(trace.x).toBeCloseTo(inputValues[term] ?? Number.NaN, 6);
              if (term === 3) {
                expect(trace.partialSum).toBeCloseTo(trace.totalSum, 6);
                expect(trace.computed).toBeCloseTo(trace.totalSum + trace.bias, 5);
              }
            }
          }
        } finally {
          result.dispose();
        }
      } finally {
        input.dispose();
        runtime.dispose();
      }
    }
  });
});

describe('softmax traces', () => {
  it('computes stabilized exponentials, normalizer and probabilities for the selected class', () => {
    const logits = snap('sm-in', [3], [1, 2, 3]);
    const zeroOut = snap('sm-out', [3], [0, 0, 0]);
    const trace = buildSoftmaxTrace(logits, zeroOut, 2);
    const normalizer = 1 + Math.exp(-1) + Math.exp(-2);
    expect(trace).toMatchObject({
      shape: [3],
      lastDim: 3,
      groupCount: 1,
      flatIndex: 2,
      groupIndex: 0,
      classIndex: 2,
      maxLogit: 3,
      engine: 0,
      matchesEngine: false,
    });
    expect(Array.from(trace.logits)).toEqual([1, 2, 3]);
    expect(trace.exps[0]).toBeCloseTo(Math.exp(-2), 6);
    expect(trace.exps[1]).toBeCloseTo(Math.exp(-1), 6);
    expect(trace.exps[2]).toBeCloseTo(1, 6);
    expect(trace.normalizer).toBeCloseTo(normalizer, 6);
    expect(trace.computed).toBeCloseTo(1 / normalizer, 6);
    expect(trace.delta).toBeCloseTo(1 / normalizer, 6);
    expect(trace.engineSum).toBe(0);

    const exactOut = snap('sm-out', [3], [
      Math.exp(-2) / normalizer,
      Math.exp(-1) / normalizer,
      1 / normalizer,
    ]);
    for (let c = 0; c < 3; c++) {
      const checked = buildSoftmaxTrace(logits, exactOut, c);
      expect(checked.matchesEngine).toBe(true);
      expect(checked.computed).toBeCloseTo(checked.probabilities[c] ?? Number.NaN, 8);
    }

    // Huge logits must not overflow thanks to max subtraction.
    const large = buildSoftmaxTrace(
      snap('sm-in', [3], [1000, 1001, 1002]),
      zeroOut,
      0,
    );
    expect(large.maxLogit).toBe(1002);
    expect(large.normalizer).toBeCloseTo(1 + Math.exp(-1) + Math.exp(-2), 6);
    expect(large.computed).toBeCloseTo(Math.exp(-2) / normalizer, 6);
    expect(Number.isFinite(large.computed)).toBe(true);
    expect(large.probabilities.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 6);
  });

  it('normalizes over the last axis for spatial tensors and labels groups honestly', () => {
    const values = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
    const logits = snap('sm-in', [2, 2, 2], values);
    const trace = buildSoftmaxTrace(logits, snap('sm-out', [2, 2, 2], new Float32Array(8)), 5);
    expect(trace).toMatchObject({
      shape: [2, 2, 2],
      lastDim: 2,
      groupCount: 4,
      flatIndex: 5,
      groupIndex: 2,
      classIndex: 1,
    });
    expect(Array.from(trace.logits)).toEqual([5, 6]);
    expect(trace.maxLogit).toBe(6);
    expect(trace.computed).toBeCloseTo(1 / (1 + Math.exp(-1)), 6);
    expect(softmaxGroupLabel([2, 2, 2], 2)).toBe('position (0, 1), softmax over 2 channels (c 0)');
    expect(softmaxGroupLabel([3], 0)).toBe('vector');
  });

  it('matches the live engine for extreme logits and for a spatial softmax', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([
        inputNode(2, 2, 1),
        flattenNode('flat'),
        denseNode('fc', 3),
        softmaxNode('sm'),
      ]),
    );
    runtime.weights.setValues('fc', 'kernel', new Float32Array(12));
    runtime.weights.setValues('fc', 'bias', [1000, 1001, 1002]);
    const input = tf.ones([1, 2, 2, 1], 'float32');
    try {
      const result = runtime.forward(input, { mode: 'eval', capture: 'all' });
      try {
        const logitsSnapshot = result.snapshots.get('fc');
        const outputSnapshot = result.snapshots.get('sm');
        expect(Array.from(logitsSnapshot?.data ?? [])).toEqual([1000, 1001, 1002]);
        const normalizer = 1 + Math.exp(-1) + Math.exp(-2);
        for (let c = 0; c < 3; c++) {
          const trace = buildSoftmaxTrace(logitsSnapshot!, outputSnapshot!, c);
          expect(trace.matchesEngine, `class ${c} Δ=${trace.delta}`).toBe(true);
          expect(trace.groupIndex).toBe(0);
          expect(trace.classIndex).toBe(c);
          expect(trace.computed).toBeCloseTo(Math.exp(c - 2) / normalizer, 6);
          expect(trace.engineSum).toBeCloseTo(1, 5);
        }
      } finally {
        result.dispose();
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }

    const spatialRuntime = new ModelRuntime(
      makeArchitecture([
        inputNode(2, 2, 1),
        convNode('conv', 3, 1, 1, 'valid'),
        softmaxNode('sm'),
      ]),
    );
    const spatialInput = tf.tensor4d(
      Float32Array.from([0.5, -1, 2, 0.25]),
      [1, 2, 2, 1],
    );
    try {
      const result = spatialRuntime.forward(spatialInput, { mode: 'eval', capture: 'all' });
      try {
        const logitsSnapshot = result.snapshots.get('conv');
        const outputSnapshot = result.snapshots.get('sm');
        expect(logitsSnapshot?.shape).toEqual([2, 2, 3]);
        expect(outputSnapshot?.shape).toEqual([2, 2, 3]);
        for (const flatIndex of [0, 2, 5, 7, 11]) {
          const trace = buildSoftmaxTrace(logitsSnapshot!, outputSnapshot!, flatIndex);
          expect(trace.matchesEngine, `spatial[${flatIndex}] Δ=${trace.delta}`).toBe(true);
          expect(trace.lastDim).toBe(3);
          expect(trace.groupCount).toBe(4);
          expect(trace.groupIndex).toBe(Math.floor(flatIndex / 3));
          expect(trace.engineSum).toBeCloseTo(1, 5);
          expect(trace.probabilities.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 5);
        }
      } finally {
        result.dispose();
      }
    } finally {
      spatialInput.dispose();
      spatialRuntime.dispose();
    }
  });
});
