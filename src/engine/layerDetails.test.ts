import * as tf from '@tensorflow/tfjs';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { BatchNormDetail, DropoutMaskDetail } from '../types';
import { ModelRuntime } from './runtime';
import {
  bnNode,
  dropoutNode,
  ensureCpuBackend,
  flattenNode,
  inputNode,
  makeArchitecture,
} from './testUtils';

let baselineTensors = 0;

beforeAll(async () => {
  await ensureCpuBackend();
  baselineTensors = tf.memory().numTensors;
});

afterAll(() => {
  expect(tf.memory().numTensors).toBe(baselineTensors);
});

describe('layer detail capture', () => {
  it('collects no details unless captureDetails is requested', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(2, 2, 1), dropoutNode('drop', 0.5)]),
    );
    const input = tf.ones([1, 2, 2, 1], 'float32');
    try {
      const result = runtime.forward(input, { mode: 'train', rngSeed: 7, capture: 'all' });
      expect(result.layerDetails.size).toBe(0);
      result.dispose();
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('reports the exact inverted dropout mask applied in train mode', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(2, 2, 1), dropoutNode('drop', 0.5)]),
    );
    const values = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
    const input = tf.tensor4d(values, [2, 2, 2, 1]);
    let firstMask: Float32Array;
    try {
      const result = runtime.forward(input, {
        mode: 'train',
        rngSeed: 42,
        capture: 'all',
        captureDetails: true,
      });
      try {
        const detail = result.layerDetails.get('drop') as DropoutMaskDetail | undefined;
        expect(detail).toBeDefined();
        expect(detail).toMatchObject({
          kind: 'dropout',
          mode: 'train',
          rate: 0.5,
          keepProb: 0.5,
          applied: true,
          shape: [2, 2, 2, 1],
        });
        expect(detail?.scale).toBeCloseTo(2, 6);
        expect(detail?.mask).toBeInstanceOf(Float32Array);
        const mask = detail?.mask ?? new Float32Array();
        expect(mask).toHaveLength(8);
        firstMask = new Float32Array(mask);
        const scale = 2;
        let dropped = 0;
        for (let i = 0; i < mask.length; i++) {
          const value = mask[i] ?? -1;
          const ok = value === 0 || Math.abs(value - scale) < 1e-6;
          expect(ok, `mask[${i}] = ${value}`).toBe(true);
          if (value === 0) {
            dropped++;
          }
        }
        expect(dropped).toBeGreaterThan(0);

        const outputSnapshot = result.snapshots.get('drop');
        const inputSnapshot = result.snapshots.get('input');
        expect(outputSnapshot?.data).toHaveLength(4);
        expect(Array.from(inputSnapshot?.data ?? [])).toEqual(Array.from(values.slice(0, 4)));
        for (let i = 0; i < 4; i++) {
          expect(outputSnapshot?.data[i]).toBeCloseTo((values[i] ?? 0) * (mask[i] ?? 0), 6);
        }
      } finally {
        result.dispose();
      }

      const again = runtime.forward(input, {
        mode: 'train',
        rngSeed: 42,
        captureDetails: true,
      });
      try {
        const repeat = again.layerDetails.get('drop') as DropoutMaskDetail | undefined;
        expect(Array.from(repeat?.mask ?? [])).toEqual(Array.from(firstMask));
      } finally {
        again.dispose();
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('reports an explicit identity for eval-mode and rate-0 dropout', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(2, 2, 1), dropoutNode('drop', 0.5)]),
    );
    const input = tf.tensor4d(Float32Array.from([1, 2, 3, 4]), [1, 2, 2, 1]);
    try {
      const evalResult = runtime.forward(input, {
        mode: 'eval',
        capture: 'all',
        captureDetails: true,
      });
      try {
        const detail = evalResult.layerDetails.get('drop') as DropoutMaskDetail | undefined;
        expect(detail).toMatchObject({
          kind: 'dropout',
          mode: 'eval',
          rate: 0.5,
          keepProb: 0.5,
          scale: 1,
          applied: false,
          mask: null,
          shape: [1, 2, 2, 1],
        });
        expect(Array.from(evalResult.snapshots.get('drop')?.data ?? [])).toEqual([1, 2, 3, 4]);
      } finally {
        evalResult.dispose();
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }

    const zeroRuntime = new ModelRuntime(
      makeArchitecture([inputNode(2, 2, 1), dropoutNode('drop', 0)]),
    );
    const zeroInput = tf.ones([1, 2, 2, 1], 'float32');
    try {
      const trainResult = zeroRuntime.forward(zeroInput, {
        mode: 'train',
        rngSeed: 99,
        captureDetails: true,
      });
      try {
        expect(trainResult.layerDetails.get('drop')).toMatchObject({
          kind: 'dropout',
          mode: 'train',
          rate: 0,
          keepProb: 1,
          scale: 1,
          applied: false,
          mask: null,
        });
      } finally {
        trainResult.dispose();
      }
    } finally {
      zeroInput.dispose();
      zeroRuntime.dispose();
    }
  });

  it('reports batch moments and stats source for spatial batch norm', () => {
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
    try {
      const evalResult = runtime.forward(input, {
        mode: 'eval',
        capture: 'all',
        captureDetails: true,
      });
      try {
        const detail = evalResult.layerDetails.get('bn') as BatchNormDetail | undefined;
        expect(detail).toMatchObject({
          kind: 'batchNorm',
          mode: 'eval',
          source: 'moving',
          axes: [0, 1, 2],
          epsilon: 0.01,
        });
        expect(Array.from(detail?.mean ?? [])).toEqual([0.25, -0.5, 1]);
        expect(Array.from(detail?.variance ?? [])).toEqual([2, 3, 4]);
        expect(evalResult.snapshots.get('bn')?.shape).toEqual([2, 2, 3]);
      } finally {
        evalResult.dispose();
      }

      const trainResult = runtime.forward(input, {
        mode: 'train',
        rngSeed: 3,
        updateMovingStats: false,
        capture: 'all',
        captureDetails: true,
      });
      try {
        const detail = trainResult.layerDetails.get('bn') as BatchNormDetail | undefined;
        expect(detail).toMatchObject({
          kind: 'batchNorm',
          mode: 'train',
          source: 'batch',
          axes: [0, 1, 2],
          epsilon: 0.01,
        });
        // Channels of the row-major [1, 2, 2, 3] ramp: each channel is a
        // 4-value arithmetic progression with step 3 (variance 11.25).
        expect(Array.from(detail?.mean ?? []).map((v) => Number(v.toFixed(5)))).toEqual([
          5.5, 6.5, 7.5,
        ]);
        for (const variance of Array.from(detail?.variance ?? [])) {
          expect(variance).toBeCloseTo(11.25, 4);
        }
        // Frozen moving stats must stay untouched.
        expect(Array.from(runtime.weights.getValues('bn', 'movingMean'))).toEqual([0.25, -0.5, 1]);
        expect(Array.from(runtime.weights.getValues('bn', 'movingVariance'))).toEqual([2, 3, 4]);

        const output = trainResult.snapshots.get('bn');
        expect(output?.data).toHaveLength(12);
        const gamma = [1.5, -0.5, 2];
        const beta = [0.1, 0.2, -0.3];
        for (let i = 0; i < 12; i++) {
          const c = i % 3;
          const x = i + 1;
          const mean = detail?.mean[c] ?? 0;
          const variance = detail?.variance[c] ?? 0;
          const expected =
            (gamma[c] ?? 0) * ((x - mean) / Math.sqrt(variance + 0.01)) + (beta[c] ?? 0);
          expect(output?.data[i]).toBeCloseTo(expected, 5);
        }
      } finally {
        trainResult.dispose();
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });

  it('reports per-feature moments for flat batch norm (zero train variance at batch 1)', () => {
    const runtime = new ModelRuntime(
      makeArchitecture([inputNode(2, 2, 1), flattenNode(), bnNode('bn')]),
    );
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
        expect(detail).toMatchObject({
          kind: 'batchNorm',
          mode: 'train',
          source: 'batch',
          axes: [0],
        });
        expect(Array.from(detail?.mean ?? [])).toEqual([1, 4, 2, 3]);
        expect(Array.from(detail?.variance ?? [])).toEqual([0, 0, 0, 0]);
        // gamma=1, beta=0 initial → normalized mean is exactly 0.
        expect(Array.from(result.snapshots.get('bn')?.data ?? [])).toEqual([0, 0, 0, 0]);
        expect(result.snapshots.get('bn')?.shape).toEqual([4]);
      } finally {
        result.dispose();
      }
    } finally {
      input.dispose();
      runtime.dispose();
    }
  });
});
