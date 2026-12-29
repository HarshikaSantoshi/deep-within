import * as tf from '@tensorflow/tfjs';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { Architecture } from '../types';
import { EngineError } from './errors';
import { createRandom } from './prng';
import { inferArchitecture } from './shapeInference';
import { ModelRuntime } from './runtime';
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
} from './testUtils';
import { conv2dRef, softmaxCrossEntropyRef } from './reference/cpuReference';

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

function expectEngineError(fn: () => unknown, code: string): EngineError {
  try {
    fn();
  } catch (error) {
    expect(error).toBeInstanceOf(EngineError);
    const engineError = error as EngineError;
    expect(engineError.code, engineError.message).toBe(code);
    return engineError;
  }
  throw new Error(`Expected EngineError(${code}) but nothing was thrown.`);
}

function smallCnn(): Architecture {
  return makeArchitecture(
    [
      inputNode(6, 6, 1),
      convNode('c1', 2, 3, 1, 'same'),
      activationNode('relu', 'relu1'),
      maxPoolNode('pool1', 2, 2, 'valid'),
      flattenNode(),
      denseNode('fc', 4),
      softmaxNode('sm'),
    ],
    { seed: 321 },
  );
}

function evalNet(): Architecture {
  return makeArchitecture([
    inputNode(4, 4, 1),
    convNode('c1', 2, 3, 1, 'same'),
    flattenNode(),
    denseNode('fc', 3),
  ]);
}

describe('ModelRuntime construction and input validation', () => {
  it('rejects invalid architectures with structured issues', () => {
    const bad = makeArchitecture([inputNode(4, 4, 1), denseNode('fc', 3)]);
    const error = expectEngineError(() => new ModelRuntime(bad), 'INVALID_ARCHITECTURE');
    expect(error.issues?.[0]?.code).toBe('DENSE_REQUIRES_FLAT');
    expect(error.message).toContain('Dense requires a flat');
  });

  it('rejects architectures that exceed resource limits', () => {
    const hugeParams = makeArchitecture([
      inputNode(28, 28, 1),
      flattenNode(),
      denseNode('fc', 4096),
    ]);
    const paramsError = expectEngineError(() => new ModelRuntime(hugeParams), 'RESOURCE_LIMIT');
    expect(paramsError.issues?.some((entry) => entry.code === 'RESOURCE_TOO_MANY_PARAMS')).toBe(true);

    const hugeInput = makeArchitecture([inputNode(300, 300, 1)]);
    const inputError = expectEngineError(() => new ModelRuntime(hugeInput), 'RESOURCE_LIMIT');
    expect(inputError.issues?.[0]?.code).toBe('RESOURCE_INPUT_TOO_LARGE');
  });

  it('validates dtype, rank, spatial shape and sample index', () => {
    const runtime = new ModelRuntime(evalNet());
    try {
      const intInput = tf.zeros([1, 4, 4, 1], 'int32');
      expectEngineError(() => runtime.forward(intInput), 'INPUT_DTYPE');
      intInput.dispose();

      const rank3 = tf.zeros([4, 4, 1], 'float32');
      expectEngineError(() => runtime.forward(rank3), 'INPUT_RANK');
      rank3.dispose();

      const wrongChannels = tf.zeros([1, 4, 4, 3], 'float32');
      expectEngineError(() => runtime.forward(wrongChannels), 'INPUT_SHAPE_MISMATCH');
      wrongChannels.dispose();

      const wrongSize = tf.zeros([1, 5, 4, 1], 'float32');
      expectEngineError(() => runtime.forward(wrongSize), 'INPUT_SHAPE_MISMATCH');
      wrongSize.dispose();

      const batch2 = tf.zeros([2, 4, 4, 1], 'float32');
      expectEngineError(() => runtime.forward(batch2, { sampleIndex: 2 }), 'SAMPLE_INDEX');
      expectEngineError(() => runtime.forward(batch2, { sampleIndex: -1 }), 'SAMPLE_INDEX');
      expectEngineError(() => runtime.forward(batch2, { capture: ['ghost'] }), 'UNKNOWN_CAPTURE_LAYER');
      batch2.dispose();
    } finally {
      runtime.dispose();
    }
  });

  it('throws DISPOSED after dispose for every operation and is idempotent', () => {
    const runtime = new ModelRuntime(evalNet());
    const input = tf.zeros([1, 4, 4, 1], 'float32');
    runtime.dispose();
    runtime.dispose();
    try {
      expectEngineError(() => runtime.forward(input), 'DISPOSED');
      expectEngineError(() => runtime.lossAndGradients(input, [0]), 'DISPOSED');
      expectEngineError(() => runtime.inspectGradients(input, [0]), 'DISPOSED');
      expectEngineError(() => runtime.exportWeights(), 'DISPOSED');
      expectEngineError(() => runtime.weights.list(), 'DISPOSED');
    } finally {
      input.dispose();
    }
  });

  it('keeps input ownership separate from output ownership for pass-through stacks', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(3, 3, 1), dropoutNode('drop', 0.5)]),
    );
    const input = tf.tensor4d(randomValues(9, 5), [1, 3, 3, 1]);
    try {
      const before = Array.from(toFloat32(input));
      const result = runtime.forward(input, { mode: 'eval' });
      expect(result.output).not.toBe(input);
      expect(Array.from(toFloat32(result.output))).toEqual(before);
      result.dispose();
      // The caller's input must still be alive after result.dispose().
      expect(Array.from(toFloat32(input))).toEqual(before);
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});

describe('Forward pass and snapshots', () => {
  it('runs a real forward pass and reports a truthful summary', () => {
    const runtime = new ModelRuntime(smallCnn());
    const input = tf.tensor4d(randomValues(6 * 6, 9), [1, 6, 6, 1]);
    try {
      const result = runtime.forward(input, { mode: 'eval' });
      try {
        expect(result.output.shape).toEqual([1, 4]);
        expect(result.summary.architectureId).toBe(runtime.architecture.id);
        expect(result.summary.mode).toBe('eval');
        expect(result.summary.backend).toBe('cpu');
        expect(result.summary.inputShape).toEqual([1, 6, 6, 1]);
        expect(result.summary.outputShape).toEqual([1, 4]);
        expect(result.summary.layers.map((layer) => layer.layerId)).toEqual([
          'c1',
          'relu1',
          'pool1',
          'flatten',
          'fc',
          'sm',
        ]);
        expect(result.summary.layers[0]?.outputShape).toEqual([1, 6, 6, 2]);
        expect(result.summary.layers[2]?.outputShape).toEqual([1, 3, 3, 2]);
        expect(result.summary.layers[4]?.outputShape).toEqual([1, 4]);
        for (const layer of result.summary.layers) {
          expect(layer.forwardMs).toBeGreaterThanOrEqual(0);
        }
        expect(result.summary.totalMs).toBeGreaterThanOrEqual(0);

        const probs = toFloat32(result.output);
        expect(probs.every((value) => Number.isFinite(value) && value >= 0 && value <= 1)).toBe(true);
        expect(Array.from(probs).reduce((total, value) => total + value, 0)).toBeCloseTo(1, 5);
      } finally {
        result.dispose();
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('captures real intermediate tensors with per-sample shapes', () => {
    const runtime = new ModelRuntime(evalNet());
    const inputData = randomValues(2 * 4 * 4, 15, -1.5, 1.5);
    const input = tf.tensor4d(inputData, [2, 4, 4, 1]);
    try {
      const result = runtime.forward(input, { mode: 'eval', capture: 'all' });
      try {
        expect(Array.from(result.snapshots.keys())).toEqual(['input', 'c1', 'flatten', 'fc']);
        const inputSnap = result.snapshots.get('input');
        expect(inputSnap?.shape).toEqual([4, 4, 1]);
        expect(Array.from(inputSnap?.data ?? [])).toEqual(Array.from(inputData.slice(0, 16)));

        const convSnap = result.snapshots.get('c1');
        expect(convSnap?.shape).toEqual([4, 4, 2]);
        const convRef = conv2dRef(
          inputData.slice(0, 16),
          [1, 4, 4, 1],
          runtime.weights.getValues('c1', 'kernel'),
          [3, 3, 1, 2],
          [1, 1],
          'same',
          runtime.weights.getValues('c1', 'bias'),
        );
        const convData = convSnap?.data ?? new Float32Array(0);
        expect(convData.length).toBe(convRef.data.length);
        for (let i = 0; i < convRef.data.length; i++) {
          expect(convData[i], `conv snapshot[${i}]`).toBeCloseTo(convRef.data[i] ?? 0, 4);
        }
        const values = Array.from(convSnap?.data ?? []);
        expect(convSnap?.min).toBeCloseTo(Math.min(...values), 6);
        expect(convSnap?.max).toBeCloseTo(Math.max(...values), 6);

        const flatSnap = result.snapshots.get('flatten');
        expect(flatSnap?.shape).toEqual([32]);
        const fcSnap = result.snapshots.get('fc');
        expect(fcSnap?.shape).toEqual([3]);
        expect(Array.from(fcSnap?.data ?? [])).toEqual(Array.from(toFloat32(result.output).slice(0, 3)));
      } finally {
        result.dispose();
      }

      // Selecting specific layers returns only those, and sampleIndex picks the right element.
      const selected = runtime.forward(input, {
        mode: 'eval',
        capture: ['input', 'fc'],
        sampleIndex: 1,
      });
      try {
        expect(Array.from(selected.snapshots.keys())).toEqual(['input', 'fc']);
        expect(Array.from(selected.snapshots.get('input')?.data ?? [])).toEqual(
          Array.from(inputData.slice(16, 32)),
        );
        expect(Array.from(selected.snapshots.get('fc')?.data ?? [])).toEqual(
          Array.from(toFloat32(selected.output).slice(3, 6)),
        );
      } finally {
        selected.dispose();
      }

      // Default capture is none.
      const plain = runtime.forward(input, { mode: 'eval' });
      try {
        expect(plain.snapshots.size).toBe(0);
      } finally {
        plain.dispose();
      }

      // Snapshots are JS copies: mutating them must not affect later runs.
      const first = runtime.forward(input, { mode: 'eval', capture: ['fc'] });
      const snapshotData = first.snapshots.get('fc')?.data;
      if (snapshotData) snapshotData[0] = 12345;
      first.dispose();
      const second = runtime.forward(input, { mode: 'eval', capture: ['fc'] });
      expect(second.snapshots.get('fc')?.data[0]).not.toBe(12345);
      second.dispose();
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('does not mutate weights in eval mode', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(2, 2, 3), bnNode('bn'), flattenNode(), denseNode('fc', 2)]),
    );
    const input = tf.tensor4d(randomValues(2 * 2 * 2 * 3, 17, -2, 2), [2, 2, 2, 3]);
    try {
      const before = runtime.weights.snapshot();
      const result = runtime.forward(input, { mode: 'eval' });
      result.dispose();
      expect(runtime.weights.snapshot()).toEqual(before);
      expect(runtime.weights.list().every((record) => record.origin === 'initialized')).toBe(true);
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('updates BatchNorm moving statistics in train mode and marks them trained', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(2, 2, 3), bnNode('bn', { momentum: 0.9, epsilon: 1e-3 })]),
    );
    const input = tf.tensor4d(randomValues(4 * 2 * 2 * 3, 19, -2, 2), [4, 2, 2, 3]);
    try {
      const beforeMean = Array.from(runtime.weights.getValues('bn', 'movingMean'));
      const beforeVariance = Array.from(runtime.weights.getValues('bn', 'movingVariance'));
      const result = runtime.forward(input, { mode: 'train', updateMovingStats: true });
      result.dispose();
      expect(runtime.weights.getOrigin('bn', 'movingMean')).toBe('trained');
      expect(runtime.weights.getOrigin('bn', 'movingVariance')).toBe('trained');
      expect(runtime.weights.getOrigin('bn', 'gamma')).toBe('initialized');
      expect(runtime.weights.getOrigin('bn', 'beta')).toBe('initialized');
      expect(Array.from(runtime.weights.getValues('bn', 'movingMean'))).not.toEqual(beforeMean);
      expect(Array.from(runtime.weights.getValues('bn', 'movingVariance'))).not.toEqual(beforeVariance);

      // updateMovingStats: false leaves stats and provenance untouched.
      const frozenMean = Array.from(runtime.weights.getValues('bn', 'movingMean'));
      const frozen = runtime.forward(input, { mode: 'train', updateMovingStats: false });
      frozen.dispose();
      expect(Array.from(runtime.weights.getValues('bn', 'movingMean'))).toEqual(frozenMean);
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('produces deterministic dropout masks for a given rngSeed and different masks otherwise', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(3, 3, 1), dropoutNode('drop', 0.5)]),
    );
    const input = tf.ones([1, 3, 3, 1]);
    try {
      const run = (rngSeed: number) => {
        const result = runtime.forward(input, { mode: 'train', rngSeed });
        try {
          return Array.from(toFloat32(result.output));
        } finally {
          result.dispose();
        }
      };
      expect(run(5)).toEqual(run(5));
      expect(run(5)).not.toEqual(run(6));
      expect(run(5)).not.toEqual(Array.from(toFloat32(input)));
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});

describe('Loss and gradients', () => {
  it('computes real loss and accuracy that match an independent CPU reference', () => {
    const runtime = new ModelRuntime(evalNet());
    const input = tf.tensor4d(randomValues(3 * 4 * 4, 23), [3, 4, 4, 1]);
    const labels = [2, 0, 1];
    try {
      const forward = runtime.forward(input, { mode: 'eval' });
      const logits = toFloat32(forward.output);
      forward.dispose();
      const reference = softmaxCrossEntropyRef(logits, 3, 3, labels);

      const result = runtime.lossAndGradients(input, labels, { mode: 'eval' });
      try {
        const loss = result.loss.dataSync()[0] ?? Number.NaN;
        const accuracy = result.accuracy.dataSync()[0] ?? Number.NaN;
        expect(loss).toBeCloseTo(reference.loss, 5);
        expect(accuracy).toBeCloseTo(reference.accuracy, 5);
        expect(result.loss.shape).toEqual([]);
        expect(result.accuracy.shape).toEqual([]);
        expect(result.summary.outputShape).toEqual([3, 3]);

        // Gradient map exposes every trainable parameter and matches the list.
        const trainable = runtime.weights.list().filter((record) => record.trainable);
        expect(result.gradients).toHaveLength(trainable.length);
        expect(Object.keys(result.gradsByName).sort()).toEqual(
          trainable.map((record) => record.variableName).sort(),
        );
        for (const entry of result.gradients) {
          expect(result.gradsByName[entry.variableName]).toBe(entry.grad);
          expect(entry.grad.shape).toEqual(
            runtime.weights.get(entry.layerId, entry.name).shape,
          );
          const values = toFloat32(entry.grad);
          expect(values.every((value) => Number.isFinite(value))).toBe(true);
        }
        // Loss and gradients did not change weights or provenance.
        expect(runtime.weights.list().every((record) => record.origin === 'initialized')).toBe(true);
      } finally {
        result.dispose();
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('fuses a trailing Softmax into the loss instead of applying it twice', () => {
    const layers = [inputNode(4, 4, 1), convNode('c1', 2, 3, 1, 'same'), flattenNode(), denseNode('fc', 3)];
    const withSoftmax = new ModelRuntime(makeArchitecture([...layers, softmaxNode('sm')]));
    const withoutSoftmax = new ModelRuntime(makeArchitecture(layers));
    const input = tf.tensor4d(randomValues(2 * 16, 29), [2, 4, 4, 1]);
    const labels = [1, 2];
    try {
      const a = withSoftmax.lossAndGradients(input, labels, { mode: 'eval' });
      const b = withoutSoftmax.lossAndGradients(input, labels, { mode: 'eval' });
      try {
        expect(a.loss.dataSync()[0]).toBeCloseTo(b.loss.dataSync()[0] ?? Number.NaN, 6);
        expect(a.summary.layers.map((layer) => layer.layerId)).toEqual(['c1', 'flatten', 'fc']);
        expect(b.summary.layers.map((layer) => layer.layerId)).toEqual(['c1', 'flatten', 'fc']);
        expect(a.gradients.map((entry) => entry.layerId)).toEqual(b.gradients.map((entry) => entry.layerId));
      } finally {
        a.dispose();
        b.dispose();
      }
    } finally {
      input.dispose();
      withSoftmax.dispose();
      withoutSoftmax.dispose();
    }
  });

  it('validates labels and training output shape', () => {
    const runtime = new ModelRuntime(evalNet());
    const input = tf.zeros([2, 4, 4, 1]);
    try {
      expectEngineError(() => runtime.lossAndGradients(input, [0]), 'INVALID_LABELS');
      expectEngineError(() => runtime.lossAndGradients(input, [0, 3]), 'INVALID_LABELS');
      expectEngineError(() => runtime.lossAndGradients(input, [0, -1]), 'INVALID_LABELS');
      expectEngineError(() => runtime.lossAndGradients(input, [0, 1.5]), 'INVALID_LABELS');
    } finally {
      input.dispose();
      runtime.dispose();
    }

    const spatialOutput = new ModelRuntime(
      makeArchitecture([inputNode(4, 4, 1), convNode('c1', 2, 3, 1, 'same')]),
    );
    try {
      const spatialInput = tf.zeros([1, 4, 4, 1]);
      expectEngineError(
        () => spatialOutput.lossAndGradients(spatialInput, [0]),
        'LOSS_REQUIRES_FLAT_OUTPUT',
      );
      spatialInput.dispose();
    } finally {
      spatialOutput.dispose();
    }

    const noTrainable = new ModelRuntime(
      makeArchitecture([inputNode(2, 2, 1), flattenNode(), softmaxNode('sm')]),
    );
    try {
      const flatInput = tf.zeros([1, 2, 2, 1]);
      expectEngineError(
        () => noTrainable.lossAndGradients(flatInput, [0]),
        'NO_TRAINABLE_PARAMS',
      );
      flatInput.dispose();
    } finally {
      noTrainable.dispose();
    }
  });

  it('marks BatchNorm moving statistics trained after a train-mode loss step', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([
        inputNode(2, 2, 3),
        bnNode('bn', { momentum: 0.9, epsilon: 1e-3 }),
        flattenNode(),
        denseNode('fc', 2),
      ]),
    );
    const input = tf.tensor4d(randomValues(4 * 2 * 2 * 3, 31, -2, 2), [4, 2, 2, 3]);
    try {
      const result = runtime.lossAndGradients(input, [0, 1, 0, 1], { mode: 'train' });
      result.dispose();
      expect(runtime.weights.getOrigin('bn', 'movingMean')).toBe('trained');
      expect(runtime.weights.getOrigin('bn', 'movingVariance')).toBe('trained');
      expect(runtime.weights.getOrigin('bn', 'gamma')).toBe('initialized');
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('inspects real gradient statistics without mutating weights or moving stats', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([
        inputNode(2, 2, 3),
        bnNode('bn', { momentum: 0.9, epsilon: 1e-3 }),
        flattenNode(),
        denseNode('fc', 2),
      ]),
    );
    const input = tf.tensor4d(randomValues(4 * 2 * 2 * 3, 37, -2, 2), [4, 2, 2, 3]);
    const labels = [0, 1, 0, 1];
    try {
      const weightsBefore = runtime.weights.snapshot();
      const inspection = runtime.inspectGradients(input, labels, { mode: 'train' });
      expect(runtime.weights.snapshot()).toEqual(weightsBefore);

      // Compare against the live tensors.
      const live = runtime.lossAndGradients(input, labels, {
        mode: 'train',
        updateMovingStats: false,
      });
      try {
        expect(inspection.loss).toBeCloseTo(live.loss.dataSync()[0] ?? Number.NaN, 6);
        expect(inspection.accuracy).toBeCloseTo(live.accuracy.dataSync()[0] ?? Number.NaN, 6);
        expect(inspection.gradients).toHaveLength(live.gradients.length);
        for (const entry of live.gradients) {
          const summary = inspection.gradients.find(
            (candidate) => candidate.layerId === entry.layerId && candidate.paramName === entry.name,
          );
          expect(summary, `${entry.layerId}/${entry.name}`).toBeDefined();
          const values = toFloat32(entry.grad);
          let squareSum = 0;
          let maxAbs = 0;
          for (const value of values) {
            squareSum += value * value;
            maxAbs = Math.max(maxAbs, Math.abs(value));
          }
          expect(summary?.norm).toBeCloseTo(Math.sqrt(squareSum), 4);
          expect(summary?.maxAbs).toBeCloseTo(maxAbs, 5);
          expect(summary?.shape).toEqual(entry.grad.shape);
        }
      } finally {
        live.dispose();
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});

describe('Repeated execution, disposal and memory stability', () => {
  it('keeps the tensor count stable across repeated forward passes with snapshots', () => {
    const runtime = new ModelRuntime(smallCnn());
    const input = tf.tensor4d(randomValues(6 * 6, 41), [1, 6, 6, 1]);
    try {
      // Warm up backend/engine caches.
      const warm = runtime.forward(input, { mode: 'eval', capture: 'all' });
      warm.dispose();
      const baseline = tf.memory().numTensors;

      for (let i = 0; i < 20; i++) {
        const result = runtime.forward(input, { mode: 'eval', capture: 'all' });
        expect(result.snapshots.size).toBe(7);
        result.dispose();
        expect(tf.memory().numTensors).toBe(baseline);
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('keeps the tensor count stable across repeated loss/gradient steps', () => {
    const runtime = new ModelRuntime(smallCnn());
    const input = tf.tensor4d(randomValues(3 * 6 * 6, 43), [3, 6, 6, 1]);
    const labels = [0, 1, 2];
    try {
      const warm = runtime.lossAndGradients(input, labels, { mode: 'eval' });
      warm.dispose();
      const baseline = tf.memory().numTensors;

      for (let i = 0; i < 15; i++) {
        const result = runtime.lossAndGradients(input, labels, { mode: 'eval' });
        expect(Number.isFinite(result.loss.dataSync()[0])).toBe(true);
        result.dispose();
        expect(tf.memory().numTensors).toBe(baseline);
      }

      const inspectBaseline = tf.memory().numTensors;
      for (let i = 0; i < 10; i++) {
        runtime.inspectGradients(input, labels, { mode: 'eval' });
        expect(tf.memory().numTensors).toBe(inspectBaseline);
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('returns every tensor on dispose and survives repeated create/dispose cycles', () => {
    const start = tf.memory().numTensors;
    for (let cycle = 0; cycle < 5; cycle++) {
      const runtime = new ModelRuntime(smallCnn());
      const params = runtime.weights.list().length;
      const withRuntime = tf.memory().numTensors;
      expect(withRuntime).toBeGreaterThanOrEqual(start + params);
      const input = tf.tensor4d(randomValues(6 * 6, 47), [1, 6, 6, 1]);
      const result = runtime.forward(input, { mode: 'eval', capture: 'all' });
      result.dispose();
      input.dispose();
      runtime.dispose();
      expect(tf.memory().numTensors).toBe(start);
    }
  });

  it('disposes BN batch-stat update temporaries in train mode', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([
        inputNode(3, 3, 3),
        bnNode('bn', { momentum: 0.9, epsilon: 1e-3 }),
        flattenNode(),
        denseNode('fc', 2),
      ]),
    );
    const input = tf.tensor4d(randomValues(2 * 3 * 3 * 3, 53, -2, 2), [2, 3, 3, 3]);
    try {
      const warm = runtime.forward(input, { mode: 'train' });
      warm.dispose();
      const baseline = tf.memory().numTensors;
      for (let i = 0; i < 10; i++) {
        const result = runtime.forward(input, { mode: 'train' });
        result.dispose();
        expect(tf.memory().numTensors).toBe(baseline);
      }
      expect(runtime.weights.getOrigin('bn', 'movingMean')).toBe('trained');
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});

describe('Shape inference and runtime agreement', () => {
  it('runtime output shape matches the inferred output shape for a multi-layer stack', () => {
    const architecture = makeArchitecture([
      inputNode(8, 8, 3),
      convNode('c1', 4, 3, 2, 'same'),
      activationNode('leakyRelu', 'lrelu', 0.2),
      avgPoolNode('pool', 2, 2, 'same'),
      convNode('c2', 6, 3, 1, 'same'),
      bnNode('bn'),
      flattenNode(),
      denseNode('fc1', 7),
      activationNode('tanh', 'tanh'),
      denseNode('fc2', 3),
      softmaxNode('sm'),
    ]);
    const report = inferArchitecture(architecture);
    expect(report.ok).toBe(true);
    const runtime = new ModelRuntime(architecture);
    const input = tf.tensor4d(randomValues(2 * 8 * 8 * 3, 59), [2, 8, 8, 3]);
    try {
      const result = runtime.forward(input, { mode: 'eval', capture: 'all' });
      try {
        expect(report.layers.map((layer) => layer.outputShape)).toEqual([
          [8, 8, 3],
          [4, 4, 4],
          [4, 4, 4],
          [2, 2, 4],
          [2, 2, 6],
          [2, 2, 6],
          [24],
          [7],
          [7],
          [3],
          [3],
        ]);
        for (const inference of report.layers) {
          const snapshot = result.snapshots.get(inference.layerId);
          expect(snapshot?.shape, inference.layerId).toEqual(inference.outputShape);
        }
        expect(result.output.shape).toEqual([2, 3]);
      } finally {
        result.dispose();
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});
