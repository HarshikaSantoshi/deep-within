import * as tf from '@tensorflow/tfjs';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { Architecture } from '../../types';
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
import { softmaxCrossEntropyRef } from './cpuReference';

let baselineTensors = 0;

beforeAll(async () => {
  await ensureCpuBackend();
  baselineTensors = tf.memory().numTensors;
});

afterAll(() => {
  expect(tf.memory().numTensors).toBe(baselineTensors);
});

function randomValues(count: number, seed: number, min = -1, max = 1): Float32Array {
  const rng = createRandom(seed);
  const values = new Float32Array(count);
  for (let i = 0; i < count; i++) values[i] = rng.uniform(min, max);
  return values;
}

function toFloat32(tensor: tf.Tensor): Float32Array {
  const raw = tensor.dataSync();
  return raw instanceof Float32Array ? new Float32Array(raw) : Float32Array.from(raw);
}

/** Loss computed from logits using the same fused softmax cross-entropy op. */
function logitsLoss(
  runtime: ModelRuntime,
  input: tf.Tensor,
  labels: Int32Array,
  classes: number,
  options: ForwardOptions,
): number {
  const result = runtime.forward(input, options);
  try {
    return tf.tidy(() => {
      const logits = result.output as tf.Tensor2D;
      const labelsTensor = tf.tensor1d(labels, 'int32');
      const oneHot = tf.oneHot(labelsTensor, classes, 1, 0, 'float32');
      return tf.losses.softmaxCrossEntropy(oneHot, logits).dataSync()[0] ?? Number.NaN;
    });
  } finally {
    result.dispose();
  }
}

/** Loss computed in JS from the model's actual softmax probabilities. */
function probabilitiesLoss(
  runtime: ModelRuntime,
  input: tf.Tensor,
  labels: Int32Array,
  classes: number,
  options: ForwardOptions,
): number {
  const result = runtime.forward(input, options);
  try {
    const probs = toFloat32(result.output);
    let loss = 0;
    for (let b = 0; b < labels.length; b++) {
      const p = Math.max(probs[b * classes + (labels[b] ?? 0)] ?? 0, 1e-12);
      loss += -Math.log(p);
    }
    return loss / labels.length;
  } finally {
    result.dispose();
  }
}

function analyticGradients(
  runtime: ModelRuntime,
  input: tf.Tensor,
  labels: Int32Array,
  options: ForwardOptions,
): { loss: number; accuracy: number; grads: Map<string, Float32Array> } {
  const result = runtime.lossAndGradients(input, labels, options);
  try {
    const grads = new Map<string, Float32Array>();
    for (const entry of result.gradients) {
      grads.set(`${entry.layerId}/${entry.name}`, toFloat32(entry.grad));
    }
    return {
      loss: result.loss.dataSync()[0] ?? Number.NaN,
      accuracy: result.accuracy.dataSync()[0] ?? Number.NaN,
      grads,
    };
  } finally {
    result.dispose();
  }
}

function pickIndices(length: number, maxCount: number): number[] {
  if (length <= maxCount) {
    return Array.from({ length }, (_, index) => index);
  }
  const indices = new Set<number>();
  for (let i = 0; i < maxCount; i++) {
    indices.add(Math.round((i * (length - 1)) / (maxCount - 1)));
  }
  return Array.from(indices).sort((a, b) => a - b);
}

interface GradientCase {
  name: string;
  architecture: Architecture;
  batch: number;
  labels: number[];
  classes: number;
  options: ForwardOptions;
  lossKind?: 'logits' | 'probabilities';
  seed?: number;
  maxPerParam?: number;
  absTolerance?: number;
  relTolerance?: number;
  eps?: number;
}

/**
 * Central finite differences vs. analytic gradients from
 * `runtime.lossAndGradients`. Every trainable parameter is perturbed
 * elementwise with the model's own weights (no mocks).
 */
function verifyFiniteDifferences(tc: GradientCase): number {
  const runtime = new ModelRuntime(tc.architecture);
  const inputShape = runtime.inputShape;
  const count = tc.batch * inputShape[0] * inputShape[1] * inputShape[2];
  const input = tf.tensor4d(
    randomValues(count, tc.seed ?? 17, -1.2, 1.2),
    [tc.batch, inputShape[0], inputShape[1], inputShape[2]],
  );
  const labels = Int32Array.from(tc.labels);
  const eps = tc.eps ?? 2e-3;
  const absTol = tc.absTolerance ?? 4e-3;
  const relTol = tc.relTolerance ?? 0.025;
  const maxPerParam = tc.maxPerParam ?? 16;
  let checked = 0;

  const lossKind = tc.lossKind ?? 'logits';
  const lossAt = () =>
    lossKind === 'logits'
      ? logitsLoss(runtime, input, labels, tc.classes, tc.options)
      : probabilitiesLoss(runtime, input, labels, tc.classes, tc.options);

  try {
    const analytic = analyticGradients(runtime, input, labels, tc.options);
    const forwardLoss = lossAt();
    expect(forwardLoss, `${tc.name} loss matches analytic loss`).toBeCloseTo(analytic.loss, 3);

    // Independent sanity check of the loss value from CPU reference.
    if (lossKind === 'logits') {
      const result = runtime.forward(input, tc.options);
      try {
        const logits = toFloat32(result.output);
        const reference = softmaxCrossEntropyRef(logits, tc.batch, tc.classes, labels);
        expect(analytic.loss, `${tc.name} loss vs cpu reference`).toBeCloseTo(reference.loss, 4);
        expect(analytic.accuracy, `${tc.name} accuracy vs cpu reference`).toBeCloseTo(
          reference.accuracy,
          5,
        );
      } finally {
        result.dispose();
      }
    }

    for (const record of runtime.weights.list()) {
      if (!record.trainable) continue;
      const key = `${record.layerId}/${record.name}`;
      const gradValues = analytic.grads.get(key);
      expect(gradValues, `${tc.name} gradient for ${key}`).toBeDefined();
      if (!gradValues) continue;
      const original = runtime.weights.getValues(record.layerId, record.name);
      expect(gradValues.length).toBe(original.length);

      for (const index of pickIndices(original.length, maxPerParam)) {
        const plus = new Float32Array(original);
        plus[index] = (plus[index] ?? 0) + eps;
        runtime.weights.setValues(record.layerId, record.name, plus);
        const lossPlus = lossAt();

        const minus = new Float32Array(original);
        minus[index] = (minus[index] ?? 0) - eps;
        runtime.weights.setValues(record.layerId, record.name, minus);
        const lossMinus = lossAt();

        runtime.weights.setValues(record.layerId, record.name, original);

        const numeric = (lossPlus - lossMinus) / (2 * eps);
        const analyticValue = gradValues[index] ?? 0;
        const tolerance = absTol + relTol * Math.max(Math.abs(numeric), Math.abs(analyticValue));
        const diff = Math.abs(numeric - analyticValue);
        expect(
          diff,
          `${tc.name} ${key}[${index}] numeric=${numeric} analytic=${analyticValue} diff=${diff} tol=${tolerance}`,
        ).toBeLessThanOrEqual(tolerance);
        checked += 1;
      }
    }
  } finally {
    input.dispose();
    runtime.dispose();
  }
  return checked;
}

describe('gradient verification with finite differences', () => {
  it('Conv2D (same, stride 1) with flatten + dense', () => {
    const checked = verifyFiniteDifferences({
      name: 'conv same s1',
      architecture: makeArchitecture([
        inputNode(4, 4, 1),
        convNode('c1', 2, 3, 1, 'same'),
        flattenNode(),
        denseNode('fc', 3),
      ]),
      batch: 3,
      labels: [0, 1, 2],
      classes: 3,
      options: { mode: 'eval' },
    });
    expect(checked).toBeGreaterThan(30);
  });

  it('Conv2D (valid, stride 2) with bias disabled', () => {
    verifyFiniteDifferences({
      name: 'conv valid s2',
      architecture: makeArchitecture([
        inputNode(6, 6, 3),
        convNode('c1', 2, 3, 2, 'valid', false),
        flattenNode(),
        denseNode('fc', 4),
      ]),
      batch: 2,
      labels: [3, 1],
      classes: 4,
      options: { mode: 'eval' },
    });
  });

  it('Max Pooling with same padding at borders', () => {
    verifyFiniteDifferences({
      name: 'maxpool same',
      architecture: makeArchitecture([
        inputNode(5, 5, 1),
        maxPoolNode('pool', 2, 2, 'same'),
        flattenNode(),
        denseNode('fc', 3),
      ]),
      batch: 3,
      labels: [0, 2, 1],
      classes: 3,
      options: { mode: 'eval' },
    });
  });

  it('Average Pooling with same padding (excluding padded cells)', () => {
    verifyFiniteDifferences({
      name: 'avgpool same',
      architecture: makeArchitecture([
        inputNode(5, 5, 1),
        avgPoolNode('pool', 2, 2, 'same'),
        flattenNode(),
        denseNode('fc', 3),
      ]),
      batch: 3,
      labels: [2, 0, 1],
      classes: 3,
      options: { mode: 'eval' },
    });
  });

  it('Average Pooling (valid) backpropagates correctly through an earlier Conv2D', () => {
    verifyFiniteDifferences({
      name: 'avgpool valid through conv',
      architecture: makeArchitecture([
        inputNode(5, 5, 1),
        convNode('c1', 2, 3, 1, 'same'),
        avgPoolNode('pool', 2, 2, 'valid'),
        flattenNode(),
        denseNode('fc', 3),
      ]),
      batch: 3,
      labels: [0, 1, 2],
      classes: 3,
      options: { mode: 'eval' },
    });
  });

  it('Average Pooling (same, border divisor) backpropagates correctly through an earlier Conv2D', () => {
    verifyFiniteDifferences({
      name: 'avgpool same through conv',
      architecture: makeArchitecture([
        inputNode(5, 5, 1),
        convNode('c1', 2, 3, 1, 'same'),
        avgPoolNode('pool', 2, 2, 'same'),
        flattenNode(),
        denseNode('fc', 3),
      ]),
      batch: 3,
      labels: [0, 2, 1],
      classes: 3,
      options: { mode: 'eval' },
    });
  });

  it('Max Pooling (same, borders) backpropagates correctly through an earlier Conv2D', () => {
    verifyFiniteDifferences({
      name: 'maxpool same through conv',
      architecture: makeArchitecture([
        inputNode(5, 5, 1),
        convNode('c1', 2, 3, 1, 'same'),
        maxPoolNode('pool', 2, 2, 'same'),
        flattenNode(),
        denseNode('fc', 3),
      ]),
      batch: 3,
      labels: [1, 0, 2],
      classes: 3,
      options: { mode: 'eval' },
    });
  });

  it.each([
    { type: 'relu' as const },
    { type: 'leakyRelu' as const },
    { type: 'sigmoid' as const },
    { type: 'tanh' as const },
  ])('$type activation between dense layers', ({ type }) => {
    verifyFiniteDifferences({
      name: type,
      architecture: makeArchitecture([
        inputNode(4, 4, 1),
        flattenNode(),
        denseNode('fc1', 4),
        activationNode(type, 'act', 0.15),
        denseNode('fc2', 3),
      ]),
      batch: 3,
      labels: [0, 1, 2],
      classes: 3,
      options: { mode: 'eval' },
      seed: 41,
    });
  });

  it('BatchNorm in train mode (batch statistics, frozen moving stats)', () => {
    verifyFiniteDifferences({
      name: 'batchnorm train',
      architecture: makeArchitecture([
        inputNode(3, 3, 3),
        convNode('c1', 2, 3, 1, 'same'),
        bnNode('bn', { momentum: 0.9, epsilon: 1e-3 }),
        flattenNode(),
        denseNode('fc', 3),
      ]),
      batch: 3,
      labels: [0, 1, 2],
      classes: 3,
      options: { mode: 'train', updateMovingStats: false },
      seed: 53,
    });
  });

  it('BatchNorm in eval mode (moving statistics)', () => {
    verifyFiniteDifferences({
      name: 'batchnorm eval',
      architecture: makeArchitecture([
        inputNode(3, 3, 3),
        convNode('c1', 2, 3, 1, 'same'),
        bnNode('bn', { momentum: 0.9, epsilon: 1e-3 }),
        flattenNode(),
        denseNode('fc', 3),
      ]),
      batch: 3,
      labels: [1, 2, 0],
      classes: 3,
      options: { mode: 'eval' },
      seed: 59,
    });
  });

  it('BatchNorm on flat features in train mode', () => {
    verifyFiniteDifferences({
      name: 'batchnorm flat train',
      architecture: makeArchitecture([
        inputNode(2, 2, 1),
        flattenNode(),
        bnNode('bn', { momentum: 0.9, epsilon: 1e-3 }),
        denseNode('fc', 3),
      ]),
      batch: 4,
      labels: [0, 1, 2, 0],
      classes: 3,
      options: { mode: 'train', updateMovingStats: false },
      seed: 61,
    });
  });

  it('Dropout in train mode with a fixed seeded mask', () => {
    verifyFiniteDifferences({
      name: 'dropout train',
      architecture: makeArchitecture([
        inputNode(3, 3, 1),
        flattenNode(),
        denseNode('fc1', 4),
        dropoutNode('drop', 0.3),
        denseNode('fc2', 3),
      ]),
      batch: 4,
      labels: [0, 1, 2, 1],
      classes: 3,
      options: { mode: 'train', rngSeed: 123 },
      seed: 67,
    });
  });

  it('Dropout in eval mode is the identity and has the same gradients as no dropout', () => {
    const withDropout = makeArchitecture([
      inputNode(3, 3, 1),
      flattenNode(),
      denseNode('fc1', 4),
      dropoutNode('drop', 0.5),
      denseNode('fc2', 3),
    ]);
    const withoutDropout = makeArchitecture([
      inputNode(3, 3, 1),
      flattenNode(),
      denseNode('fc1', 4),
      denseNode('fc2', 3),
    ]);
    const input = tf.tensor4d(randomValues(4 * 3 * 3, 71, -1, 1), [4, 3, 3, 1]);
    const labels = Int32Array.from([0, 1, 2, 0]);
    const rA = new ModelRuntime(withDropout);
    const rB = new ModelRuntime(withoutDropout);
    try {
      const a = analyticGradients(rA, input, labels, { mode: 'eval' });
      const b = analyticGradients(rB, input, labels, { mode: 'eval' });
      expect(a.loss).toBeCloseTo(b.loss, 5);
      for (const [key, values] of a.grads) {
        const other = b.grads.get(key);
        expect(other, key).toBeDefined();
        for (let i = 0; i < values.length; i++) {
          expect(values[i]).toBeCloseTo(other?.[i] ?? 0, 5);
        }
      }
    } finally {
      input.dispose();
      rA.dispose();
      rB.dispose();
    }
  });

  it('Softmax + fused cross-entropy (trailing softmax) gradients match finite differences', () => {
    const checked = verifyFiniteDifferences({
      name: 'softmax fused',
      architecture: makeArchitecture([
        inputNode(3, 3, 1),
        flattenNode(),
        denseNode('fc', 4),
        softmaxNode('sm'),
      ]),
      batch: 3,
      labels: [0, 3, 1],
      classes: 4,
      options: { mode: 'eval' },
      lossKind: 'probabilities',
      seed: 73,
      absTolerance: 6e-3,
      relTolerance: 0.035,
    });
    expect(checked).toBeGreaterThanOrEqual(20);
  });

  it('fuses a trailing Softmax into the loss: identical loss and gradients without the layer', () => {
    const layers = [inputNode(3, 3, 1), flattenNode(), denseNode('fc', 4)];
    const withSoftmax = new ModelRuntime(makeArchitecture([...layers, softmaxNode('sm')], { seed: 81 }));
    const withoutSoftmax = new ModelRuntime(makeArchitecture(layers, { seed: 81 }));
    const input = tf.tensor4d(randomValues(3 * 3 * 3, 83, -1, 1), [3, 3, 3, 1]);
    const labels = Int32Array.from([2, 0, 3]);
    try {
      const a = analyticGradients(withSoftmax, input, labels, { mode: 'eval' });
      const b = analyticGradients(withoutSoftmax, input, labels, { mode: 'eval' });
      expect(a.loss).toBeCloseTo(b.loss, 6);
      expect(a.accuracy).toBe(b.accuracy);
      const gradA = a.grads.get('fc/kernel') ?? new Float32Array();
      const gradB = b.grads.get('fc/kernel') ?? new Float32Array();
      expect(gradA.length).toBe(gradB.length);
      for (let i = 0; i < gradA.length; i++) {
        expect(gradA[i], `gradient[${i}]`).toBeCloseTo(gradB[i] ?? 0, 5);
      }
      // Fused loss equals the cross-entropy of the actual softmax probabilities.
      const probsLoss = probabilitiesLoss(withSoftmax, input, labels, 4, { mode: 'eval' });
      expect(a.loss).toBeCloseTo(probsLoss, 5);
    } finally {
      input.dispose();
      withSoftmax.dispose();
      withoutSoftmax.dispose();
    }
  });

  it('end-to-end CNN with Conv, ReLU, AvgPool, Flatten, Dense, Tanh and Softmax', () => {
    const checked = verifyFiniteDifferences({
      name: 'composite cnn',
      architecture: makeArchitecture(
        [
          inputNode(6, 6, 1),
          convNode('c1', 2, 3, 1, 'same'),
          activationNode('relu', 'relu1'),
          avgPoolNode('pool1', 2, 2, 'same'),
          flattenNode(),
          denseNode('fc1', 5),
          activationNode('tanh', 'tanh1'),
          denseNode('fc2', 3),
          softmaxNode('sm'),
        ],
        { seed: 97 },
      ),
      batch: 3,
      labels: [0, 2, 1],
      classes: 3,
      options: { mode: 'eval' },
      lossKind: 'probabilities',
      // Chosen so no ReLU pre-activation lies within eps of 0 (FD is invalid across a kink).
      seed: 112,
      maxPerParam: 8,
    });
    expect(checked).toBeGreaterThan(30);
  });
});
