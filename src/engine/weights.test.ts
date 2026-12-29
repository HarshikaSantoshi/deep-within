import * as tf from '@tensorflow/tfjs';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { Architecture, ParameterSnapshot } from '../types';
import { weightsFileSchema } from '../types';
import { EngineError } from './errors';
import { fingerprintArchitecture } from './fingerprint';
import { inferArchitecture } from './shapeInference';
import { ensureCpuBackend, makeArchitecture } from './testUtils';
import {
  activationNode,
  bnNode,
  convNode,
  denseNode,
  flattenNode,
  inputNode,
  softmaxNode,
} from './testUtils';
import { ModelRuntime } from './runtime';
import { WeightStore } from './weights';

let baselineTensors = 0;

beforeAll(async () => {
  await ensureCpuBackend();
  baselineTensors = tf.memory().numTensors;
});

afterAll(() => {
  expect(tf.memory().numTensors).toBe(baselineTensors);
});

function makeNet(): Architecture {
  return makeArchitecture([
    inputNode(6, 6, 1),
    convNode('c1', 3, 3, 1, 'same'),
    bnNode('bn'),
    flattenNode(),
    denseNode('fc', 4),
    softmaxNode(),
  ]);
}

function makeStore(architecture: Architecture = makeNet()): WeightStore {
  const report = inferArchitecture(architecture);
  expect(report.ok).toBe(true);
  return new WeightStore(architecture, report);
}

describe('WeightStore initialization', () => {
  it('creates parameters in layer/spec order with correct shapes and trainable flags', () => {
    const store = makeStore();
    try {
      expect(
        store.list().map((record) => ({
          key: record.key,
          shape: record.shape,
          trainable: record.trainable,
          origin: record.origin,
        })),
      ).toEqual([
        { key: 'c1/kernel', shape: [3, 3, 1, 3], trainable: true, origin: 'initialized' },
        { key: 'c1/bias', shape: [3], trainable: true, origin: 'initialized' },
        { key: 'bn/gamma', shape: [3], trainable: true, origin: 'initialized' },
        { key: 'bn/beta', shape: [3], trainable: true, origin: 'initialized' },
        { key: 'bn/movingMean', shape: [3], trainable: false, origin: 'initialized' },
        { key: 'bn/movingVariance', shape: [3], trainable: false, origin: 'initialized' },
        { key: 'fc/kernel', shape: [108, 4], trainable: true, origin: 'initialized' },
        { key: 'fc/bias', shape: [4], trainable: true, origin: 'initialized' },
      ]);
      expect(store.trainableVariables()).toHaveLength(6);
      expect(store.listForLayer('bn')).toHaveLength(4);
    } finally {
      store.dispose();
    }
  });

  it('initializes batch-norm scale/shift and moving statistics correctly', () => {
    const store = makeStore();
    try {
      expect(Array.from(store.getValues('bn', 'gamma'))).toEqual([1, 1, 1]);
      expect(Array.from(store.getValues('bn', 'beta'))).toEqual([0, 0, 0]);
      expect(Array.from(store.getValues('bn', 'movingMean'))).toEqual([0, 0, 0]);
      expect(Array.from(store.getValues('bn', 'movingVariance'))).toEqual([1, 1, 1]);
      expect(() => store.getValues('c1', 'gamma')).toThrow(EngineError);
    } finally {
      store.dispose();
    }
  });

  it('is deterministic for the same seed and differs for another seed', () => {
    const a = makeStore(makeNet());
    const b = makeStore(makeNet());
    const c = makeStore({ ...makeNet(), seed: 4321 });
    try {
      for (const record of a.list()) {
        const va = a.getValues(record.layerId, record.name);
        const vb = b.getValues(record.layerId, record.name);
        const vc = c.getValues(record.layerId, record.name);
        expect(Array.from(va), record.key).toEqual(Array.from(vb));
        if (record.kind === 'kernel') {
          expect(Array.from(va), record.key).not.toEqual(Array.from(vc));
        } else {
          // Constant-initialized parameters (bias zeros, BN gamma/beta/moving stats)
          // do not depend on the seed.
          expect(Array.from(va), record.key).toEqual(Array.from(vc));
        }
      }
    } finally {
      a.dispose();
      b.dispose();
      c.dispose();
    }
  });

  it('keeps a layer’s weights unchanged when other layers are added or removed', () => {
    const base = makeStore(
      makeArchitecture([inputNode(6, 6, 1), convNode('c1', 3, 3, 1, 'same'), flattenNode(), denseNode('fc', 4)]),
    );
    const extended = makeStore(
      makeArchitecture([
        inputNode(6, 6, 1),
        convNode('c1', 3, 3, 1, 'same'),
        activationNode('relu', 'relu1'),
        bnNode('bn1'),
        flattenNode(),
        denseNode('fc', 4),
        denseNode('fc2', 2),
      ]),
    );
    try {
      expect(Array.from(base.getValues('c1', 'kernel'))).toEqual(
        Array.from(extended.getValues('c1', 'kernel')),
      );
      expect(Array.from(base.getValues('c1', 'bias'))).toEqual(
        Array.from(extended.getValues('c1', 'bias')),
      );
      // The final dense layer of the base net is not the same layer as fc in
      // the extended net (different input width), so only shared layers are compared.
    } finally {
      base.dispose();
      extended.dispose();
    }
  });

  it('uses the configured kernel and bias initializers', () => {
    const architecture = makeArchitecture([
      inputNode(4, 4, 1),
      flattenNode(),
      denseNode('fc', 5, true, 'heNormal'),
    ]);
    const node = architecture.layers[2];
    if (node?.type === 'dense') {
      node.config.biasInitializer = 'randomNormal';
    }
    const store = makeStore(architecture);
    try {
      const kernel = store.getValues('fc', 'kernel');
      expect(kernel.some((value) => value !== 0)).toBe(true);
      const bias = store.getValues('fc', 'bias');
      expect(bias.some((value) => value !== 0)).toBe(true);
      // Deterministic across instances.
      const other = makeStore(architecture);
      expect(Array.from(other.getValues('fc', 'kernel'))).toEqual(Array.from(kernel));
      other.dispose();
    } finally {
      store.dispose();
    }
  });
});

describe('WeightStore edits and provenance', () => {
  it('marks manually edited parameters as manual and validates input', () => {
    const store = makeStore();
    try {
      const original = store.getValues('c1', 'kernel');
      const edited = new Float32Array(original.length);
      edited.fill(0.25);
      store.setValues('c1', 'kernel', edited);
      expect(store.getOrigin('c1', 'kernel')).toBe('manual');
      expect(Array.from(store.getValues('c1', 'kernel'))).toEqual(Array.from(edited));
      // Returned values are copies.
      const copy = store.getValues('c1', 'kernel');
      copy[0] = 99;
      expect(store.getValues('c1', 'kernel')[0]).toBeCloseTo(0.25, 6);

      expect(() => store.setValues('c1', 'kernel', new Float32Array(3))).toThrow(EngineError);
      const bad = new Float32Array(original.length);
      bad[5] = Number.NaN;
      expect(() => store.setValues('c1', 'kernel', bad)).toThrow(EngineError);
      const badInf = new Float32Array(original.length);
      badInf[1] = Number.POSITIVE_INFINITY;
      expect(() => store.setValues('c1', 'kernel', badInf)).toThrow(EngineError);
      expect(() => store.setValues('nope', 'kernel', [1])).toThrow(EngineError);
      // Failed edits must not change values or provenance.
      expect(store.getOrigin('c1', 'kernel')).toBe('manual');
      expect(store.getValues('c1', 'kernel')[0]).toBeCloseTo(0.25, 6);
    } finally {
      store.dispose();
    }
  });

  it('tracks trained provenance and supports reinitialization back to seeded values', () => {
    const store = makeStore();
    try {
      const seeded = store.getValues('fc', 'kernel');
      store.setValues('fc', 'kernel', new Float32Array(seeded.length).fill(0.1));
      expect(store.getOrigin('fc', 'kernel')).toBe('manual');
      store.markTrained('fc', 'kernel');
      expect(store.getOrigin('fc', 'kernel')).toBe('trained');

      store.reinitializeParam('fc', 'kernel');
      expect(store.getOrigin('fc', 'kernel')).toBe('initialized');
      expect(Array.from(store.getValues('fc', 'kernel'))).toEqual(Array.from(seeded));

      store.markTrained('fc', 'bias');
      store.setValues('c1', 'bias', [1, 2, 3]);
      store.reinitializeAll();
      expect(store.list().every((record) => record.origin === 'initialized')).toBe(true);
      expect(Array.from(store.getValues('c1', 'bias'))).toEqual([0, 0, 0]);
      expect(Array.from(store.getValues('fc', 'kernel'))).toEqual(Array.from(seeded));
    } finally {
      store.dispose();
    }
  });

  it('snapshots and restores values and provenance atomically', () => {
    const store = makeStore();
    try {
      store.setValues('c1', 'bias', [0.5, -0.5, 0.25]);
      store.markTrained('fc', 'kernel');
      const snapshot = store.snapshot();
      expect(snapshot).toHaveLength(8);
      expect(snapshot.find((entry) => entry.layerId === 'c1' && entry.name === 'bias')?.origin).toBe(
        'manual',
      );
      expect(snapshot.find((entry) => entry.layerId === 'fc' && entry.name === 'kernel')?.origin).toBe(
        'trained',
      );

      store.setValues('c1', 'bias', [0, 0, 0]);
      store.reinitializeAll();
      store.applySnapshot(snapshot);
      expect(Array.from(store.getValues('c1', 'bias'))).toEqual(
        Array.from(new Float32Array([0.5, -0.5, 0.25])),
      );
      expect(store.getOrigin('c1', 'bias')).toBe('manual');
      expect(store.getOrigin('fc', 'kernel')).toBe('trained');
      expect(store.getOrigin('c1', 'kernel')).toBe('initialized');
    } finally {
      store.dispose();
    }
  });

  it('rejects malformed snapshots without partially applying them', () => {
    const store = makeStore();
    try {
      const before = store.snapshot();
      const missing = before.slice(1);
      expect(() => store.applySnapshot(missing)).toThrow(EngineError);

      const duplicated = [...before, before[0] as ParameterSnapshot];
      expect(() => store.applySnapshot(duplicated)).toThrow(EngineError);

      const unknown: ParameterSnapshot[] = [
        ...before,
        {
          layerId: 'ghost',
          name: 'kernel',
          kind: 'kernel',
          shape: [1],
          trainable: true,
          origin: 'initialized',
          values: [0],
        },
      ];
      expect(() => store.applySnapshot(unknown)).toThrow(EngineError);

      const changedFirst: ParameterSnapshot[] = before.map((entry, index) =>
        index === 0
          ? { ...entry, values: entry.values.map(() => 7), origin: 'manual' as const }
          : entry,
      );
      const badShape = changedFirst.map((entry, index) =>
        index === 1 ? { ...entry, shape: [1, 1, 1, 1], values: [0, 0, 0] } : entry,
      );
      expect(() => store.applySnapshot(badShape)).toThrow(EngineError);
      const wrongRole = changedFirst.map(entry => ({ ...entry, trainable: !entry.trainable }));
      expect(() => store.applySnapshot(wrongRole)).toThrow(/metadata mismatch/);
      const negativeVariance = changedFirst.map(entry => entry.kind === 'movingVariance'
        ? { ...entry, values: entry.values.map(() => -1) } : entry);
      expect(() => store.applySnapshot(negativeVariance)).toThrow(/negative variance/);
      // Atomicity: first parameter must be unchanged after the failed load.
      expect(Array.from(store.getValues('c1', 'kernel'))).toEqual(before[0]?.values);

      const nonFinite = before.map((entry, index) =>
        index === 0 ? { ...entry, values: entry.values.map((_, i) => (i === 0 ? Number.NaN : 0)) } : entry,
      );
      expect(() => store.applySnapshot(nonFinite)).toThrow(EngineError);
      expect(store.getOrigin('c1', 'kernel')).toBe('initialized');
    } finally {
      store.dispose();
    }
  });

  it('throws DISPOSED after dispose and dispose is idempotent', () => {
    const store = makeStore();
    store.dispose();
    store.dispose();
    try {
      store.list();
      throw new Error('expected list() to throw');
    } catch (error) {
      expect(error).toBeInstanceOf(EngineError);
      expect((error as EngineError).code).toBe('DISPOSED');
    }
  });
});

describe('fingerprint and weights export', () => {
  it('fingerprints structure, configs, ids and seed but not presentation metadata', () => {
    const base = makeNet();
    const renamed: Architecture = {
      ...base,
      name: 'Renamed',
      description: 'Different description',
      createdAt: '2026-01-01T00:00:00.000Z',
      updatedAt: '2026-01-02T00:00:00.000Z',
    };
    expect(fingerprintArchitecture(renamed)).toBe(fingerprintArchitecture(base));

    expect(fingerprintArchitecture({ ...base, seed: base.seed + 1 })).not.toBe(
      fingerprintArchitecture(base),
    );

    const reordered = structuredClone(base);
    const conv = reordered.layers[1];
    if (conv?.type === 'conv2d') conv.config.filters = 5;
    expect(fingerprintArchitecture(reordered)).not.toBe(fingerprintArchitecture(base));

    const renamedLayer = structuredClone(base);
    const node = renamedLayer.layers[1];
    if (node) node.id = 'c1_renamed';
    expect(fingerprintArchitecture(renamedLayer)).not.toBe(fingerprintArchitecture(base));
  });

  it('exports a schema-valid weights file with provenance and flat values', () => {
    const architecture = makeNet();
    const runtime = new ModelRuntime(architecture);
    try {
      runtime.weights.setValues('c1', 'bias', [0.1, 0.2, 0.3]);
      runtime.weights.markTrained('fc', 'kernel');
      const file = runtime.exportWeights('2026-12-25T13:00:00.000Z');
      expect(() => weightsFileSchema.parse(file)).not.toThrow();
      expect(file.architectureFingerprint).toBe(fingerprintArchitecture(architecture));
      expect(file.architectureSeed).toBe(architecture.seed);
      expect(file.parameters).toHaveLength(8);
      const bias = file.parameters.find((entry) => entry.layerId === 'c1' && entry.name === 'bias');
      expect(bias?.values[0]).toBeCloseTo(0.1, 6);
      expect(bias?.values[1]).toBeCloseTo(0.2, 6);
      expect(bias?.values[2]).toBeCloseTo(0.3, 6);
      expect(bias?.origin).toBe('manual');
      expect(
        file.parameters.find((entry) => entry.layerId === 'fc' && entry.name === 'kernel')?.origin,
      ).toBe('trained');

      // Round-trip into a fresh runtime with the same architecture.
      const target = new ModelRuntime(architecture);
      try {
        target.weights.applySnapshot(file.parameters);
        const restored = target.weights.getValues('c1', 'bias');
        expect(restored[0]).toBeCloseTo(0.1, 6);
        expect(restored[1]).toBeCloseTo(0.2, 6);
        expect(restored[2]).toBeCloseTo(0.3, 6);
        expect(target.weights.getOrigin('fc', 'kernel')).toBe('trained');
      } finally {
        target.dispose();
      }
    } finally {
      runtime.dispose();
    }
  });
});

describe('variable lifecycle', () => {
  it('allocates one tensor per parameter and releases all of them on dispose', () => {
    const baseline = tf.memory().numTensors;
    const runtime = new ModelRuntime(makeNet());
    expect(tf.memory().numTensors).toBe(baseline + 8);
    runtime.dispose();
    expect(tf.memory().numTensors).toBe(baseline);
  });
});
