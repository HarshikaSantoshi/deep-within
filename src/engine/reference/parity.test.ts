import * as tf from '@tensorflow/tfjs';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { KernelInitializer, PaddingMode } from '../../types';
import { createRandom } from '../prng';
import { ModelRuntime, type ForwardOptions } from '../runtime';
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
} from '../testUtils';
import {
  avgPoolRef,
  batchNormEvalRef,
  batchNormTrainRef,
  conv2dRef,
  maxPoolRef,
  softmaxRef,
} from './cpuReference';

let baselineTensors = 0;

beforeAll(async () => {
  await ensureCpuBackend();
  baselineTensors = tf.memory().numTensors;
});

afterAll(() => {
  expect(tf.memory().numTensors).toBe(baselineTensors);
});

function randomValues(count: number, seed: number, min = -1.5, max = 1.5): Float32Array {
  const rng = createRandom(seed);
  const values = new Float32Array(count);
  for (let i = 0; i < count; i++) values[i] = rng.uniform(min, max);
  return values;
}

function randomInput(
  shape: [number, number, number, number],
  seed: number,
  min = -1.5,
  max = 1.5,
): tf.Tensor4D {
  const count = shape[0] * shape[1] * shape[2] * shape[3];
  return tf.tensor4d(randomValues(count, seed, min, max), shape);
}

function toFloat32(data: tf.Tensor): Float32Array {
  const raw = data.dataSync();
  return raw instanceof Float32Array ? new Float32Array(raw) : Float32Array.from(raw);
}

function outputOf(
  runtime: ModelRuntime,
  input: tf.Tensor,
  options: ForwardOptions = {},
): { data: Float32Array; shape: number[] } {
  const result = runtime.forward(input, { mode: 'eval', ...options });
  try {
    return { data: toFloat32(result.output), shape: result.output.shape.slice() };
  } finally {
    result.dispose();
  }
}

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let worst = 0;
  for (let i = 0; i < a.length; i++) {
    const diff = Math.abs((a[i] ?? 0) - (b[i] ?? 0));
    if (diff > worst) worst = diff;
  }
  return worst;
}

function expectClose(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tolerance = 1e-4,
  label = '',
): void {
  expect(actual.length, `${label} length`).toBe(expected.length);
  const diff = maxAbsDiff(actual, expected);
  expect(diff, `${label} max abs diff ${diff}`).toBeLessThanOrEqual(tolerance);
}

/** tf.layers.apply is typed as a union; these tests always call it with one tensor. */
function asTensor(value: unknown): tf.Tensor {
  if (!(value instanceof tf.Tensor)) {
    throw new Error('Expected tf.layers to return a single tensor.');
  }
  return value;
}

describe('Conv2D parity (tf.layers + independent CPU reference)', () => {
  const cases: Array<{
    name: string;
    h: number;
    w: number;
    c: 1 | 3;
    filters: number;
    kernel: [number, number];
    strides: [number, number];
    padding: PaddingMode;
    bias: boolean;
    initializer?: KernelInitializer;
  }> = [
    { name: '3×3 s1 same bias', h: 6, w: 6, c: 1, filters: 2, kernel: [3, 3], strides: [1, 1], padding: 'same', bias: true },
    { name: '3×3 s2 same rgb', h: 6, w: 6, c: 3, filters: 3, kernel: [3, 3], strides: [2, 2], padding: 'same', bias: true },
    { name: '3×3 s2 valid no bias', h: 6, w: 6, c: 3, filters: 2, kernel: [3, 3], strides: [2, 2], padding: 'valid', bias: false },
    { name: '2×2 s2 same asymmetric', h: 5, w: 5, c: 1, filters: 4, kernel: [2, 2], strides: [2, 2], padding: 'same', bias: true },
    { name: '4×4 s3 same even kernel', h: 7, w: 7, c: 3, filters: 2, kernel: [4, 4], strides: [3, 3], padding: 'same', bias: false },
    { name: '2×3 kernel strides 2×1', h: 5, w: 4, c: 1, filters: 2, kernel: [2, 3], strides: [2, 1], padding: 'same', bias: true },
    { name: '1×1 s1 valid', h: 6, w: 6, c: 1, filters: 1, kernel: [1, 1], strides: [1, 1], padding: 'valid', bias: true },
    { name: '5×5 s2 same heNormal', h: 8, w: 8, c: 3, filters: 5, kernel: [5, 5], strides: [2, 2], padding: 'same', bias: false, initializer: 'heNormal' },
  ];

  it.each(cases)('$name matches tf.layers.conv2d and CPU reference', (tc) => {
    const architecture = makeArchitecture([
      inputNode(tc.h, tc.w, tc.c),
      convNode('conv', tc.filters, tc.kernel, tc.strides, tc.padding, tc.bias, tc.initializer),
    ]);
    const runtime = new ModelRuntime(architecture);
    const input = randomInput([2, tc.h, tc.w, tc.c], 101 + tc.filters);
    const trash: tf.Tensor[] = [];
    try {
      const mine = outputOf(runtime, input, { mode: 'eval' });

      const layer = tf.layers.conv2d({
        filters: tc.filters,
        kernelSize: tc.kernel,
        strides: tc.strides,
        padding: tc.padding,
        useBias: tc.bias,
        dataFormat: 'channelsLast',
      });
      const probe = asTensor(layer.apply(input));
      probe.dispose();
      const kernel = tf.tensor(
        runtime.weights.getValues('conv', 'kernel'),
        runtime.weights.get('conv', 'kernel').shape,
      );
      trash.push(kernel);
      const weights: tf.Tensor[] = [kernel];
      if (tc.bias) {
        const bias = tf.tensor(runtime.weights.getValues('conv', 'bias'), [tc.filters]);
        trash.push(bias);
        weights.push(bias);
      }
      layer.setWeights(weights);
      const ref = asTensor(layer.apply(input));
      trash.push(ref);
      expect(mine.shape).toEqual(ref.shape);
      expectClose(mine.data, toFloat32(ref), 1e-4, `${tc.name} tf.layers`);

      const cpu = conv2dRef(
        toFloat32(input),
        [2, tc.h, tc.w, tc.c],
        runtime.weights.getValues('conv', 'kernel'),
        [tc.kernel[0], tc.kernel[1], tc.c, tc.filters],
        tc.strides,
        tc.padding,
        tc.bias ? runtime.weights.getValues('conv', 'bias') : undefined,
      );
      expect(mine.shape).toEqual(cpu.shape);
      expectClose(mine.data, cpu.data, 1e-3, `${tc.name} cpu`);
      trash.push(...layer.getWeights());
    } finally {
      tf.dispose(trash);
      input.dispose();
      runtime.dispose();
    }
  });
});

describe('Pooling parity (tf.layers + independent CPU reference)', () => {
  const cases: Array<{
    name: string;
    h: number;
    w: number;
    c: 1 | 3;
    size: number;
    strides: number;
    padding: PaddingMode;
  }> = [
    { name: '2×2 s2 valid', h: 4, w: 4, c: 1, size: 2, strides: 2, padding: 'valid' },
    { name: '2×2 s2 same 3×3', h: 3, w: 3, c: 1, size: 2, strides: 2, padding: 'same' },
    { name: '2×2 s2 same 5×5 rgb', h: 5, w: 5, c: 3, size: 2, strides: 2, padding: 'same' },
    { name: '3×3 s2 same 5×5', h: 5, w: 5, c: 1, size: 3, strides: 2, padding: 'same' },
    { name: '3×3 s2 same 4×4 rgb', h: 4, w: 4, c: 3, size: 3, strides: 2, padding: 'same' },
    { name: '2×2 s1 same 6×5', h: 6, w: 5, c: 1, size: 2, strides: 1, padding: 'same' },
    { name: '3×3 s1 same 5×5', h: 5, w: 5, c: 1, size: 3, strides: 1, padding: 'same' },
    { name: '3×3 s2 valid 6×6 rgb', h: 6, w: 6, c: 3, size: 3, strides: 2, padding: 'valid' },
  ];

  for (const kind of ['max', 'avg'] as const) {
    it.each(cases)(`${kind} pool: $name matches tf.layers and CPU reference`, (tc) => {
      const poolNode =
        kind === 'max'
          ? maxPoolNode('pool', tc.size, tc.strides, tc.padding)
          : avgPoolNode('pool', tc.size, tc.strides, tc.padding);
      const runtime = new ModelRuntime(makeArchitecture([inputNode(tc.h, tc.w, tc.c), poolNode]));
      const input = randomInput([2, tc.h, tc.w, tc.c], 211 + tc.size);
      const trash: tf.Tensor[] = [];
      try {
        const mine = outputOf(runtime, input, { mode: 'eval' });
        const inShape: [number, number, number, number] = [2, tc.h, tc.w, tc.c];
        const window: [number, number] = [tc.size, tc.size];
        const strides: [number, number] = [tc.strides, tc.strides];
        const cpu =
          kind === 'max'
            ? maxPoolRef(toFloat32(input), inShape, window, strides, tc.padding)
            : avgPoolRef(toFloat32(input), inShape, window, strides, tc.padding);
        expect(mine.shape).toEqual(cpu.shape);
        expectClose(mine.data, cpu.data, 1e-4, `${kind} ${tc.name} cpu`);

        const layer =
          kind === 'max'
            ? tf.layers.maxPooling2d({ poolSize: window, strides, padding: tc.padding, dataFormat: 'channelsLast' })
            : tf.layers.averagePooling2d({ poolSize: window, strides, padding: tc.padding, dataFormat: 'channelsLast' });
        const ref = asTensor(layer.apply(input));
        trash.push(ref);
        expect(mine.shape).toEqual(ref.shape);
        expectClose(mine.data, toFloat32(ref), 1e-4, `${kind} ${tc.name} tf.layers`);
      } finally {
        tf.dispose(trash);
        input.dispose();
        runtime.dispose();
      }
    });
  }
});

describe('Activation parity', () => {
  it.each([
    { type: 'relu' as const, alpha: 0.2 },
    { type: 'leakyRelu' as const, alpha: 0.2 },
    { type: 'leakyRelu' as const, alpha: 0 },
    { type: 'sigmoid' as const, alpha: 0.2 },
    { type: 'tanh' as const, alpha: 0.2 },
  ])('$type (alpha=$alpha) matches tf.layers', ({ type, alpha }) => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(4, 4, 3), activationNode(type, 'act', alpha)]),
    );
    const input = randomInput([2, 4, 4, 3], 31, -3, 3);
    try {
      const mine = outputOf(runtime, input);
      const layer =
        type === 'leakyRelu'
          ? tf.layers.leakyReLU({ alpha })
          : tf.layers.activation({ activation: type });
      const ref = asTensor(layer.apply(input));
      expect(mine.shape).toEqual(ref.shape);
      expectClose(mine.data, toFloat32(ref), 1e-5, type);
      ref.dispose();
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});

describe('Flatten ordering parity', () => {
  it('flattens row-major over NHWC and matches tf.layers.flatten', () => {
    const [n, h, w, c] = [2, 3, 2, 3] as const;
    const values = new Float32Array(n * h * w * c);
    for (let ni = 0; ni < n; ni++) {
      for (let hi = 0; hi < h; hi++) {
        for (let wi = 0; wi < w; wi++) {
          for (let ci = 0; ci < c; ci++) {
            values[((ni * h + hi) * w + wi) * c + ci] = ni * 1000 + hi * 100 + wi * 10 + ci;
          }
        }
      }
    }
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(h, w, c), flattenNode()]),
    );
    const input = tf.tensor4d(values, [n, h, w, c]);
    try {
      const mine = outputOf(runtime, input);
      expect(mine.shape).toEqual([n, h * w * c]);

      // Explicit independent mapping: flat index j → (ni, hi, wi, ci).
      const expected: number[] = [];
      for (let ni = 0; ni < n; ni++) {
        for (let hi = 0; hi < h; hi++) {
          for (let wi = 0; wi < w; wi++) {
            for (let ci = 0; ci < c; ci++) {
              expected.push(ni * 1000 + hi * 100 + wi * 10 + ci);
            }
          }
        }
      }
      expect(Array.from(mine.data)).toEqual(expected);

      const ref = asTensor(tf.layers.flatten().apply(input));
      expect(Array.from(toFloat32(ref))).toEqual(Array.from(mine.data));
      ref.dispose();
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});

describe('Dense parity', () => {
  it.each([true, false])('matches tf.layers.dense (bias=%s)', (useBias) => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(3, 3, 1), flattenNode(), denseNode('fc', 5, useBias, 'heNormal')]),
    );
    const input = randomInput([2, 3, 3, 1], 71);
    const trash: tf.Tensor[] = [];
    try {
      const mine = outputOf(runtime, input);
      const layer = tf.layers.dense({ units: 5, useBias });
      const probeInput = tf.zeros([1, 9]);
      const probe = asTensor(layer.apply(probeInput));
      probe.dispose();
      probeInput.dispose();
      const kernel = tf.tensor(runtime.weights.getValues('fc', 'kernel'), [9, 5]);
      trash.push(kernel);
      const weights: tf.Tensor[] = [kernel];
      if (useBias) {
        const bias = tf.tensor(runtime.weights.getValues('fc', 'bias'), [5]);
        trash.push(bias);
        weights.push(bias);
      }
      layer.setWeights(weights);
      const flat = asTensor(tf.layers.flatten().apply(input));
      const ref = asTensor(layer.apply(flat));
      trash.push(flat, ref);
      expect(mine.shape).toEqual(ref.shape);
      expectClose(mine.data, toFloat32(ref), 1e-4, 'dense');
      trash.push(...layer.getWeights());
    } finally {
      tf.dispose(trash);
      input.dispose();
      runtime.dispose();
    }
  });
});

describe('Softmax parity and stability', () => {
  it('matches tf.layers.softmax and a numerically stable CPU reference', () => {
    const baseLayers = [inputNode(3, 3, 1), flattenNode(), denseNode('fc', 4, true, 'heNormal')];
    const logitsRuntime = new ModelRuntime(makeArchitecture(baseLayers, { seed: 55 }));
    const probsRuntime = new ModelRuntime(
      makeArchitecture([...baseLayers, softmaxNode('sm')], { seed: 55 }),
    );
    const input = randomInput([2, 3, 3, 1], 88);
    const trash: tf.Tensor[] = [];
    try {
      const logits = outputOf(logitsRuntime, input);
      const probs = outputOf(probsRuntime, input);
      // Same dense weights because layer ids and seed match.
      expect(Array.from(probsRuntime.weights.getValues('fc', 'kernel'))).toEqual(
        Array.from(logitsRuntime.weights.getValues('fc', 'kernel')),
      );

      const logitsTensor = tf.tensor2d(logits.data, [2, 4]);
      trash.push(logitsTensor);
      const ref = asTensor(tf.layers.softmax({ axis: -1 }).apply(logitsTensor));
      trash.push(ref);
      expectClose(probs.data, toFloat32(ref), 1e-6, 'softmax tf.layers');
      expectClose(probs.data, softmaxRef(logits.data, 2, 4), 1e-6, 'softmax cpu');
      for (let row = 0; row < 2; row++) {
        const sum = (probs.data[row * 4] ?? 0) + (probs.data[row * 4 + 1] ?? 0) + (probs.data[row * 4 + 2] ?? 0) + (probs.data[row * 4 + 3] ?? 0);
        expect(sum).toBeCloseTo(1, 5);
      }
    } finally {
      tf.dispose(trash);
      input.dispose();
      logitsRuntime.dispose();
      probsRuntime.dispose();
    }
  });

  it('is finite and normalized for very large logits (subtract-max stability)', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([
        inputNode(2, 2, 1),
        flattenNode(),
        denseNode('fc', 4),
        softmaxNode('sm'),
      ]),
    );
    const input = tf.zeros([1, 2, 2, 1]);
    try {
      runtime.weights.setValues('fc', 'kernel', new Float32Array(16));
      runtime.weights.setValues('fc', 'bias', [1000, 1001, 1002, 1003]);
      const probs = outputOf(runtime, input);
      const expected = softmaxRef([1000, 1001, 1002, 1003], 1, 4);
      expect(Array.from(probs.data).every((value) => Number.isFinite(value))).toBe(true);
      expectClose(probs.data, expected, 1e-6, 'large logits');
      const sum = Array.from(probs.data).reduce((total, value) => total + value, 0);
      expect(sum).toBeCloseTo(1, 5);

      runtime.weights.setValues('fc', 'bias', [-1000, -1001, -1002, -1003]);
      const negative = outputOf(runtime, input);
      expectClose(negative.data, softmaxRef([-1000, -1001, -1002, -1003], 1, 4), 1e-6, 'negative logits');
      expect(Array.from(negative.data).every((value) => Number.isFinite(value))).toBe(true);
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});

interface BnCase {
  name: string;
  spatial: boolean;
  batch: number;
  height: number;
  width: number;
  channels: 1 | 3;
  momentum: number;
  epsilon: number;
  center: boolean;
  scale: boolean;
}

describe('BatchNorm parity (train/eval, tf.layers + CPU reference)', () => {
  const cases: BnCase[] = [
    { name: '4D default', spatial: true, batch: 4, height: 2, width: 2, channels: 3, momentum: 0.9, epsilon: 1e-3, center: true, scale: true },
    { name: '2D flat', spatial: false, batch: 4, height: 2, width: 2, channels: 1, momentum: 0.9, epsilon: 1e-3, center: true, scale: true },
    { name: 'batch size 1 flat', spatial: false, batch: 1, height: 2, width: 2, channels: 1, momentum: 0.9, epsilon: 1e-3, center: true, scale: true },
    { name: 'custom momentum/epsilon', spatial: true, batch: 4, height: 2, width: 3, channels: 3, momentum: 0.5, epsilon: 1e-5, center: true, scale: true },
  ];

  it.each(cases)('$name matches tf.layers in train and eval', (tc) => {
    const layers = tc.spatial
      ? [inputNode(tc.height, tc.width, tc.channels), bnNode('bn', { momentum: tc.momentum, epsilon: tc.epsilon, center: tc.center, scale: tc.scale })]
      : [inputNode(tc.height, tc.width, tc.channels), flattenNode(), bnNode('bn', { momentum: tc.momentum, epsilon: tc.epsilon, center: tc.center, scale: tc.scale })];
    const runtime = new ModelRuntime(makeArchitecture(layers));
    const input = randomInput([tc.batch, tc.height, tc.width, tc.channels], 301 + tc.batch, -3, 3);
    const trash: tf.Tensor[] = [];
    try {
      // tf.layers must see the same layout as the engine: flattened for flat BN.
      const tfInput = tc.spatial ? input : asTensor(tf.layers.flatten().apply(input));
      if (!tc.spatial) trash.push(tfInput);
      // Flat BN normalizes over the flattened feature count, not image channels.
      const bnChannels = tc.spatial ? tc.channels : tc.height * tc.width * tc.channels;
      const bnLayer = tf.layers.batchNormalization({
        axis: -1,
        momentum: tc.momentum,
        epsilon: tc.epsilon,
        center: tc.center,
        scale: tc.scale,
      });
      const probe = asTensor(bnLayer.apply(tfInput, { training: true }));
      probe.dispose();

      const copyWeightsToTf = () => {
        const weights: tf.Tensor[] = [];
        if (tc.scale) {
          const gamma = tf.tensor(runtime.weights.getValues('bn', 'gamma'), [bnChannels]);
          trash.push(gamma);
          weights.push(gamma);
        }
        if (tc.center) {
          const beta = tf.tensor(runtime.weights.getValues('bn', 'beta'), [bnChannels]);
          trash.push(beta);
          weights.push(beta);
        }
        const mean = tf.tensor(runtime.weights.getValues('bn', 'movingMean'), [bnChannels]);
        const variance = tf.tensor(runtime.weights.getValues('bn', 'movingVariance'), [bnChannels]);
        trash.push(mean, variance);
        weights.push(mean, variance);
        bnLayer.setWeights(weights);
      };

      // --- First train call: both start from identical initial weights ---
      copyWeightsToTf();
      const trainRef = asTensor(bnLayer.apply(tfInput, { training: true }));
      trash.push(trainRef);
      const trainMine = outputOf(runtime, input, { mode: 'train' });
      expectClose(trainMine.data, toFloat32(trainRef), 2e-4, `${tc.name} train output`);

      // Moving statistics after the train call.
      const tfWeights = bnLayer.getWeights();
      const tfMean = toFloat32(tfWeights[tfWeights.length - 2] as tf.Tensor);
      const tfVariance = toFloat32(tfWeights[tfWeights.length - 1] as tf.Tensor);
      expectClose(runtime.weights.getValues('bn', 'movingMean'), tfMean, 2e-5, `${tc.name} movingMean`);
      expectClose(
        runtime.weights.getValues('bn', 'movingVariance'),
        tfVariance,
        2e-4,
        `${tc.name} movingVariance`,
      );
      expect(runtime.weights.getOrigin('bn', 'movingMean')).toBe('trained');
      expect(runtime.weights.getOrigin('bn', 'movingVariance')).toBe('trained');

      // Independent CPU reference for train normalization + stats.
      const gamma = tc.scale ? runtime.weights.getValues('bn', 'gamma') : undefined;
      const beta = tc.center ? runtime.weights.getValues('bn', 'beta') : undefined;
      // Values were gamma=1, beta=0 at the time of the forward pass.
      const cpuTrain = batchNormTrainRef(
        toFloat32(tfInput),
        tc.spatial ? [tc.height, tc.width] : null,
        tc.batch,
        bnChannels,
        tc.epsilon,
        gamma,
        beta,
      );
      expectClose(trainMine.data, cpuTrain.data, 2e-4, `${tc.name} cpu train`);

      // --- Second train call: moving stats update composes ---
      const trainRef2 = asTensor(bnLayer.apply(tfInput, { training: true }));
      trash.push(trainRef2);
      const trainMine2 = outputOf(runtime, input, { mode: 'train' });
      expectClose(trainMine2.data, toFloat32(trainRef2), 2e-4, `${tc.name} second train`);
      const tfWeights2 = bnLayer.getWeights();
      expectClose(
        runtime.weights.getValues('bn', 'movingMean'),
        toFloat32(tfWeights2[tfWeights2.length - 2] as tf.Tensor),
        2e-5,
        `${tc.name} movingMean 2`,
      );
      expectClose(
        runtime.weights.getValues('bn', 'movingVariance'),
        toFloat32(tfWeights2[tfWeights2.length - 1] as tf.Tensor),
        2e-4,
        `${tc.name} movingVariance 2`,
      );

      // --- Eval mode uses the updated moving statistics ---
      const evalRef = asTensor(bnLayer.apply(tfInput, { training: false }));
      trash.push(evalRef);
      const evalMine = outputOf(runtime, input, { mode: 'eval' });
      expectClose(evalMine.data, toFloat32(evalRef), 2e-4, `${tc.name} eval output`);

      const cpuEval = batchNormEvalRef(
        toFloat32(tfInput),
        bnChannels,
        tc.epsilon,
        runtime.weights.getValues('bn', 'movingMean'),
        runtime.weights.getValues('bn', 'movingVariance'),
        gamma,
        beta,
      );
      expectClose(evalMine.data, cpuEval, 2e-4, `${tc.name} cpu eval`);

      // Eval must not mutate moving statistics.
      const meanBefore = Array.from(runtime.weights.getValues('bn', 'movingMean'));
      outputOf(runtime, input, { mode: 'eval' });
      expect(Array.from(runtime.weights.getValues('bn', 'movingMean'))).toEqual(meanBefore);
      trash.push(...bnLayer.getWeights());
    } finally {
      tf.dispose(trash);
      input.dispose();
      runtime.dispose();
    }
  });

  it.each([
    { name: 'no center', center: false, scale: true },
    { name: 'no scale', center: true, scale: false },
    { name: 'neither center nor scale', center: false, scale: false },
  ])('$name: train math vs CPU reference and eval vs tf.layers', ({ center, scale }) => {
    // tfjs-layers 4.22 throws in BatchNormalization training mode when center or
    // scale is false, so train behavior is verified against the CPU reference and
    // eval behavior against tf.layers (which works in eval mode).
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(3, 3, 3), bnNode('bn', { momentum: 0.9, epsilon: 1e-3, center, scale })]),
    );
    const input = randomInput([3, 3, 3, 3], 555, -3, 3);
    const trash: tf.Tensor[] = [];
    try {
      const gamma = scale ? runtime.weights.getValues('bn', 'gamma') : undefined;
      const beta = center ? runtime.weights.getValues('bn', 'beta') : undefined;
      const cpuTrain = batchNormTrainRef(toFloat32(input), [3, 3], 3, 3, 1e-3, gamma, beta);
      const train = outputOf(runtime, input, { mode: 'train' });
      expectClose(train.data, cpuTrain.data, 2e-4, 'train cpu');

      const expectedMean = cpuTrain.mean.map((m) => (1 - 0.9) * m);
      const expectedVariance = cpuTrain.variance.map((v) => 0.9 * 1 + (1 - 0.9) * v);
      expectClose(runtime.weights.getValues('bn', 'movingMean'), expectedMean, 2e-5, 'movingMean');
      expectClose(
        runtime.weights.getValues('bn', 'movingVariance'),
        expectedVariance,
        2e-4,
        'movingVariance',
      );

      const bnLayer = tf.layers.batchNormalization({
        axis: -1,
        momentum: 0.9,
        epsilon: 1e-3,
        center,
        scale,
      });
      const probe = asTensor(bnLayer.apply(input));
      probe.dispose();
      const weights: tf.Tensor[] = [];
      if (scale) {
        const t = tf.tensor(runtime.weights.getValues('bn', 'gamma'), [3]);
        trash.push(t);
        weights.push(t);
      }
      if (center) {
        const t = tf.tensor(runtime.weights.getValues('bn', 'beta'), [3]);
        trash.push(t);
        weights.push(t);
      }
      const mean = tf.tensor(runtime.weights.getValues('bn', 'movingMean'), [3]);
      const variance = tf.tensor(runtime.weights.getValues('bn', 'movingVariance'), [3]);
      trash.push(mean, variance);
      weights.push(mean, variance);
      bnLayer.setWeights(weights);
      const evalRef = asTensor(bnLayer.apply(input, { training: false }));
      trash.push(evalRef);
      const evalMine = outputOf(runtime, input, { mode: 'eval' });
      expectClose(evalMine.data, toFloat32(evalRef), 2e-4, 'eval tf.layers');
      trash.push(...bnLayer.getWeights());
    } finally {
      tf.dispose(trash);
      input.dispose();
      runtime.dispose();
    }
  });

  it('updateMovingStats=false normalizes with batch stats without mutating running stats', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(3, 3, 3), bnNode('bn', { momentum: 0.9, epsilon: 1e-3 })]),
    );
    const input = randomInput([3, 3, 3, 3], 404, -2, 2);
    try {
      const before = {
        mean: Array.from(runtime.weights.getValues('bn', 'movingMean')),
        variance: Array.from(runtime.weights.getValues('bn', 'movingVariance')),
      };
      const frozen = outputOf(runtime, input, { mode: 'train', updateMovingStats: false });
      expect(Array.from(runtime.weights.getValues('bn', 'movingMean'))).toEqual(before.mean);
      expect(Array.from(runtime.weights.getValues('bn', 'movingVariance'))).toEqual(before.variance);
      expect(runtime.weights.getOrigin('bn', 'movingMean')).toBe('initialized');

      const live = outputOf(runtime, input, { mode: 'train' });
      expectClose(frozen.data, live.data, 1e-6, 'train output unaffected by stat update');
      expect(Array.from(runtime.weights.getValues('bn', 'movingMean'))).not.toEqual(before.mean);
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});

describe('Dropout behavior', () => {
  it('is the identity in eval mode and matches tf.layers dropout in eval', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(4, 4, 3), dropoutNode('drop', 0.5)]),
    );
    const input = randomInput([2, 4, 4, 3], 909);
    const trash: tf.Tensor[] = [];
    try {
      const evalOut = outputOf(runtime, input, { mode: 'eval' });
      expect(Array.from(evalOut.data)).toEqual(Array.from(toFloat32(input)));
      const layer = tf.layers.dropout({ rate: 0.5 });
      const ref = asTensor(layer.apply(input, { training: false }));
      if (ref !== input) trash.push(ref);
      expect(Array.from(toFloat32(ref))).toEqual(Array.from(evalOut.data));
      // Eval never changes provenance.
      expect(runtime.weights.list()).toEqual([]);
    } finally {
      tf.dispose(trash);
      input.dispose();
      runtime.dispose();
    }
  });

  it('applies a seeded inverted mask in train mode', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(4, 4, 3), dropoutNode('drop', 0.25)]),
    );
    const input = randomInput([2, 4, 4, 3], 123);
    try {
      const inData = toFloat32(input);
      const a = outputOf(runtime, input, { mode: 'train', rngSeed: 42 });
      const b = outputOf(runtime, input, { mode: 'train', rngSeed: 42 });
      const c = outputOf(runtime, input, { mode: 'train', rngSeed: 43 });
      expect(Array.from(a.data)).toEqual(Array.from(b.data));
      expect(Array.from(a.data)).not.toEqual(Array.from(c.data));

      let zeros = 0;
      for (let i = 0; i < inData.length; i++) {
        const expected = (inData[i] ?? 0) * (1 / 0.75);
        const actual = a.data[i] ?? 0;
        if (actual === 0) {
          zeros += 1;
        } else {
          expect(actual).toBeCloseTo(expected, 5);
        }
      }
      const droppedFraction = zeros / inData.length;
      expect(droppedFraction).toBeGreaterThan(0.15);
      expect(droppedFraction).toBeLessThan(0.4);
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('seeds masks independently per layer id', () => {
    const input = tf.ones([1, 4, 4, 3]);
    const r1 = new ModelRuntime(makeArchitecture([inputNode(4, 4, 3), dropoutNode('d1', 0.5)]));
    const r2 = new ModelRuntime(makeArchitecture([inputNode(4, 4, 3), dropoutNode('d2', 0.5)]));
    try {
      const a = outputOf(r1, input, { mode: 'train', rngSeed: 7 });
      const b = outputOf(r2, input, { mode: 'train', rngSeed: 7 });
      expect(Array.from(a.data)).not.toEqual(Array.from(b.data));
      // Values are only 0 or 1/(1-0.5) = 2.
      for (const value of a.data) {
        expect(value === 0 || Math.abs(value - 2) < 1e-6).toBe(true);
      }
    } finally {
      input.dispose();
      r1.dispose();
      r2.dispose();
    }
  });

  it('rate 0 is identity in train mode', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(3, 3, 1), dropoutNode('drop', 0)]),
    );
    const input = randomInput([1, 3, 3, 1], 5);
    try {
      const train = outputOf(runtime, input, { mode: 'train', rngSeed: 1 });
      expect(Array.from(train.data)).toEqual(Array.from(toFloat32(input)));
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});

describe('Full-chain parity against an equivalent tf.layers model', () => {
  function buildChainArchitecture() {
    return makeArchitecture(
      [
        inputNode(8, 8, 3),
        convNode('c1', 4, 3, 1, 'same'),
        activationNode('relu', 'relu1'),
        maxPoolNode('pool1', 2, 2, 'valid'),
        convNode('c2', 6, 3, 1, 'valid'),
        bnNode('bn1', { momentum: 0.8, epsilon: 1e-3 }),
        activationNode('leakyRelu', 'lrelu1', 0.1),
        flattenNode(),
        denseNode('fc1', 8),
        activationNode('tanh', 'tanh1'),
        denseNode('fc2', 3, true),
      ],
      { seed: 777 },
    );
  }

  type TfLayer = {
    apply: (input: tf.Tensor, kwargs?: { training?: boolean }) => unknown;
    getWeights: () => tf.Tensor[];
  };

  function applyTf(layer: TfLayer, input: tf.Tensor, kwargs?: { training?: boolean }): tf.Tensor {
    const output = asTensor(layer.apply(input, kwargs));
    if (!(output instanceof tf.Tensor)) {
      throw new Error('Expected tf.layers to return a single tensor.');
    }
    return output;
  }

  function runTfChain(runtime: ModelRuntime, input: tf.Tensor, training: boolean) {
    const trash: tf.Tensor[] = [];
    const mk = (values: Float32Array, shape: number[]) => {
      const t = tf.tensor(values, shape, 'float32');
      trash.push(t);
      return t;
    };
    const build = (layer: TfLayer, probe: tf.Tensor) => {
      applyTf(layer, probe).dispose();
    };
    const weights = runtime.weights;
    let x: tf.Tensor = input;

    const c1 = tf.layers.conv2d({ filters: 4, kernelSize: 3, strides: 1, padding: 'same', useBias: true, dataFormat: 'channelsLast' });
    build(c1, x);
    c1.setWeights([mk(weights.getValues('c1', 'kernel'), [3, 3, 3, 4]), mk(weights.getValues('c1', 'bias'), [4])]);
    let y = applyTf(c1, x);
    trash.push(y);
    x = y;

    y = applyTf(tf.layers.activation({ activation: 'relu' }), x);
    trash.push(y);
    x = y;

    y = applyTf(tf.layers.maxPooling2d({ poolSize: 2, strides: 2, padding: 'valid', dataFormat: 'channelsLast' }), x);
    trash.push(y);
    x = y;

    const c2 = tf.layers.conv2d({ filters: 6, kernelSize: 3, strides: 1, padding: 'valid', useBias: true, dataFormat: 'channelsLast' });
    build(c2, x);
    c2.setWeights([mk(weights.getValues('c2', 'kernel'), [3, 3, 4, 6]), mk(weights.getValues('c2', 'bias'), [6])]);
    y = applyTf(c2, x);
    trash.push(y);
    x = y;

    const bn = tf.layers.batchNormalization({ axis: -1, momentum: 0.8, epsilon: 1e-3, center: true, scale: true });
    build(bn, x);
    bn.setWeights([
      mk(weights.getValues('bn1', 'gamma'), [6]),
      mk(weights.getValues('bn1', 'beta'), [6]),
      mk(weights.getValues('bn1', 'movingMean'), [6]),
      mk(weights.getValues('bn1', 'movingVariance'), [6]),
    ]);
    y = applyTf(bn, x, { training });
    trash.push(y);
    x = y;

    y = applyTf(tf.layers.leakyReLU({ alpha: 0.1 }), x);
    trash.push(y);
    x = y;

    y = applyTf(tf.layers.flatten(), x);
    trash.push(y);
    x = y;

    const fc1 = tf.layers.dense({ units: 8, useBias: true });
    build(fc1, x);
    fc1.setWeights([mk(weights.getValues('fc1', 'kernel'), [24, 8]), mk(weights.getValues('fc1', 'bias'), [8])]);
    y = applyTf(fc1, x);
    trash.push(y);
    x = y;

    y = applyTf(tf.layers.activation({ activation: 'tanh' }), x);
    trash.push(y);
    x = y;

    const fc2 = tf.layers.dense({ units: 3, useBias: true });
    build(fc2, x);
    fc2.setWeights([mk(weights.getValues('fc2', 'kernel'), [8, 3]), mk(weights.getValues('fc2', 'bias'), [3])]);
    y = applyTf(fc2, x);
    trash.push(y);
    x = y;

    const layerWeights = [
      ...c1.getWeights(),
      ...c2.getWeights(),
      ...bn.getWeights(),
      ...fc1.getWeights(),
      ...fc2.getWeights(),
    ];
    return { output: x, bn, trash, layerWeights };
  }

  it('matches in train mode (including BN moving stats) and then in eval mode', () => {
    const runtime = new ModelRuntime(buildChainArchitecture());
    const input = randomInput([3, 8, 8, 3], 606, -1.2, 1.2);
    try {
      // Train pass
      const tfTrain = runTfChain(runtime, input, true);
      const mineTrain = outputOf(runtime, input, { mode: 'train' });
      expect(mineTrain.shape).toEqual([3, 3]);
      expect(mineTrain.shape).toEqual(tfTrain.output.shape);
      expectClose(mineTrain.data, toFloat32(tfTrain.output), 5e-4, 'chain train');

      const bnWeights = tfTrain.bn.getWeights();
      expectClose(
        runtime.weights.getValues('bn1', 'movingMean'),
        toFloat32(bnWeights[2] as tf.Tensor),
        2e-5,
        'chain movingMean',
      );
      expectClose(
        runtime.weights.getValues('bn1', 'movingVariance'),
        toFloat32(bnWeights[3] as tf.Tensor),
        2e-4,
        'chain movingVariance',
      );
      tf.dispose([...tfTrain.trash, ...tfTrain.layerWeights]);

      // Eval pass uses the updated moving statistics on both sides.
      const tfEval = runTfChain(runtime, input, false);
      const mineEval = outputOf(runtime, input, { mode: 'eval' });
      expectClose(mineEval.data, toFloat32(tfEval.output), 5e-4, 'chain eval');
      tf.dispose([...tfEval.trash, ...tfEval.layerWeights]);

      // A second train pass remains in agreement.
      const tfTrain2 = runTfChain(runtime, input, true);
      const mineTrain2 = outputOf(runtime, input, { mode: 'train' });
      expectClose(mineTrain2.data, toFloat32(tfTrain2.output), 5e-4, 'chain train 2');
      tf.dispose([...tfTrain2.trash, ...tfTrain2.layerWeights]);
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});
