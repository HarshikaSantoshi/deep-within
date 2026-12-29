import * as tf from '@tensorflow/tfjs';
import type {
  Architecture,
  ParamKind,
  ParameterSnapshot,
  ShapeReport,
  WeightsFile,
  WeightOrigin,
} from '../types';
import { WEIGHTS_FILE_KIND, WEIGHTS_SCHEMA_VERSION } from '../types';
import { EngineError } from './errors';
import { fingerprintArchitecture } from './fingerprint';
import { biasInitializerValues, kernelInitializerValues, paramSeed } from './initializers';
import { createRandom } from './prng';
import { paramSpecsForNode, type ParamSpec } from './registry';

/** Map key for a parameter: `${layerId}/${name}` (layer ids cannot contain "/"). */
export function paramKey(layerId: string, name: string): string {
  return `${layerId}/${name}`;
}

export interface ParameterRecord {
  readonly key: string;
  readonly layerId: string;
  readonly name: string;
  readonly kind: ParamKind;
  readonly shape: number[];
  readonly trainable: boolean;
  /** Unique TF.js variable name (also the key used by `tf.variableGrads`). */
  readonly variableName: string;
  readonly variable: tf.Variable;
  /** Provenance of the current values. Mutated only through store methods. */
  origin: WeightOrigin;
}

function sanitizeName(text: string): string {
  return text.replace(/[^A-Za-z0-9_]/g, '_');
}

// TF.js registers variable names globally while they are alive; a per-store id
// keeps multiple live runtimes (e.g. A/B comparison) from colliding.
let nextStoreId = 1;

function shapeSize(shape: readonly number[]): number {
  return shape.reduce((total, dim) => total * dim, 1);
}

function generateValues(spec: ParamSpec, architectureSeed: number, layerId: string): Float32Array {
  const size = shapeSize(spec.shape);
  const random = createRandom(paramSeed(architectureSeed, layerId, spec.name));
  switch (spec.init.type) {
    case 'kernel':
      return kernelInitializerValues(
        spec.init.initializer,
        size,
        spec.init.fanIn,
        spec.init.fanOut,
        random,
      );
    case 'bias':
      return biasInitializerValues(spec.init.initializer, size, random);
    case 'constant': {
      const values = new Float32Array(size);
      values.fill(spec.init.value);
      return values;
    }
  }
}

/**
 * Owns every `tf.Variable` of a model together with its provenance.
 *
 * - Initialization is deterministic: each parameter is seeded from
 *   `(architecture.seed, layerId, parameterName)` on the CPU, so values are
 *   identical across backends and unaffected by adding/reordering other layers.
 * - `setValues` marks a parameter `manual`; `markTrained` marks it `trained`;
 *   `reinitialize*` restores seeded values and marks it `initialized`.
 */
export class WeightStore {
  private readonly architecture: Architecture;
  private readonly records = new Map<string, ParameterRecord>();
  private readonly byVariableName = new Map<string, ParameterRecord>();
  private readonly specs = new Map<string, ParamSpec>();
  private readonly storeId = nextStoreId++;
  private disposed = false;

  constructor(architecture: Architecture, report: ShapeReport) {
    if (!report.ok) {
      throw new EngineError(
        'INVALID_ARCHITECTURE',
        'Cannot initialize weights for an architecture with shape errors.',
        { issues: report.issues },
      );
    }
    this.architecture = structuredClone(architecture);
    const inferenceByLayer = new Map(report.layers.map((layer) => [layer.layerId, layer]));

    let ordinal = 0;
    for (const node of this.architecture.layers) {
      if (node.type === 'input') {
        continue;
      }
      const inference = inferenceByLayer.get(node.id);
      if (!inference) {
        throw new EngineError(
          'INVALID_ARCHITECTURE',
          `Missing shape inference for layer "${node.id}".`,
          { layerId: node.id },
        );
      }
      const specs = paramSpecsForNode(node, inference.inputShape);
      for (const spec of specs) {
        const values = generateValues(spec, this.architecture.seed, node.id);
        const variableName = `s${this.storeId}_p${ordinal}_${sanitizeName(node.id)}_${spec.name}`;
        const initial = tf.tensor(values, spec.shape, 'float32');
        let variable: tf.Variable;
        try {
          variable = tf.variable(initial, spec.trainable, variableName);
        } finally {
          // tf.variable copies/owns the initial value; the source tensor is disposable.
          initial.dispose();
        }
        const record: ParameterRecord = {
          key: paramKey(node.id, spec.name),
          layerId: node.id,
          name: spec.name,
          kind: spec.kind,
          shape: spec.shape.slice(),
          trainable: spec.trainable,
          variableName,
          variable,
          origin: 'initialized',
        };
        this.records.set(record.key, record);
        this.byVariableName.set(variableName, record);
        this.specs.set(record.key, spec);
        ordinal++;
      }
    }
  }

  private assertAlive(): void {
    if (this.disposed) {
      throw new EngineError('DISPOSED', 'This weight store has been disposed.');
    }
  }

  get(layerId: string, name: string): ParameterRecord {
    this.assertAlive();
    const record = this.records.get(paramKey(layerId, name));
    if (!record) {
      throw new EngineError('MISSING_PARAM', `Layer "${layerId}" has no parameter "${name}".`, {
        layerId,
      });
    }
    return record;
  }

  find(layerId: string, name: string): ParameterRecord | undefined {
    this.assertAlive();
    return this.records.get(paramKey(layerId, name));
  }

  findByVariableName(variableName: string): ParameterRecord | undefined {
    return this.byVariableName.get(variableName);
  }

  /** All parameters in architecture / layer / spec order. */
  list(): ParameterRecord[] {
    this.assertAlive();
    return Array.from(this.records.values());
  }

  listForLayer(layerId: string): ParameterRecord[] {
    this.assertAlive();
    return this.list().filter((record) => record.layerId === layerId);
  }

  trainableVariables(): tf.Variable[] {
    this.assertAlive();
    return this.list()
      .filter((record) => record.trainable)
      .map((record) => record.variable);
  }

  getOrigin(layerId: string, name: string): WeightOrigin {
    return this.get(layerId, name).origin;
  }

  /** Copy of a parameter's current values (row-major, float32). */
  getValues(layerId: string, name: string): Float32Array {
    const record = this.get(layerId, name);
    const data = record.variable.dataSync();
    return data instanceof Float32Array ? new Float32Array(data) : Float32Array.from(data);
  }

  /**
   * Replace a parameter's values (kernel editor / manual configuration).
   * Validates size and finiteness, assigns, and marks the parameter `manual`.
   */
  setValues(layerId: string, name: string, values: ArrayLike<number>): void {
    const record = this.get(layerId, name);
    const data = values instanceof Float32Array ? values : Float32Array.from(values);
    const expected = shapeSize(record.shape);
    if (data.length !== expected) {
      throw new EngineError(
        'INVALID_PARAM_VALUES',
        `Parameter "${record.key}" expects ${expected} values, received ${data.length}.`,
        { layerId },
      );
    }
    for (let i = 0; i < data.length; i++) {
      if (!Number.isFinite(data[i])) {
        throw new EngineError(
          'INVALID_PARAM_VALUES',
          `Parameter "${record.key}" contains a non-finite value at index ${i}.`,
          { layerId },
        );
      }
    }
    this.assign(record, data);
    record.origin = 'manual';
  }

  /** Mark a parameter as updated by a real optimizer step (or batch-stat update). */
  markTrained(layerId: string, name: string): void {
    this.get(layerId, name).origin = 'trained';
  }

  /** Restore seeded values for one parameter and mark it `initialized`. */
  reinitializeParam(layerId: string, name: string): void {
    const record = this.get(layerId, name);
    const spec = this.specs.get(record.key);
    if (!spec) {
      throw new EngineError('MISSING_PARAM', `No initialization rule recorded for "${record.key}".`, {
        layerId,
      });
    }
    this.assign(record, generateValues(spec, this.architecture.seed, record.layerId));
    record.origin = 'initialized';
  }

  /** Restore seeded values for every parameter and mark all `initialized`. */
  reinitializeAll(): void {
    this.assertAlive();
    for (const record of this.records.values()) {
      const spec = this.specs.get(record.key);
      if (!spec) {
        continue;
      }
      this.assign(record, generateValues(spec, this.architecture.seed, record.layerId));
      record.origin = 'initialized';
    }
  }

  /** Export current values with provenance (JSON-friendly). */
  snapshot(): ParameterSnapshot[] {
    this.assertAlive();
    return this.list().map((record) => ({
      layerId: record.layerId,
      name: record.name,
      kind: record.kind,
      shape: record.shape.slice(),
      trainable: record.trainable,
      origin: record.origin,
      values: Array.from(this.getValues(record.layerId, record.name)),
    }));
  }

  /**
   * Load an exported snapshot. Every parameter in the store must be present
   * exactly once with a matching shape; values and origins are restored.
   */
  applySnapshot(parameters: readonly ParameterSnapshot[]): void {
    this.assertAlive();
    const pending: Array<{ record: ParameterRecord; snapshot: ParameterSnapshot; data: Float32Array }> =
      [];
    const seen = new Set<string>();

    for (const snapshot of parameters) {
      const key = paramKey(snapshot.layerId, snapshot.name);
      const record = this.records.get(key);
      if (!record) {
        throw new EngineError(
          'INVALID_SNAPSHOT',
          `Snapshot parameter "${key}" does not exist in this architecture.`,
          { layerId: snapshot.layerId },
        );
      }
      if (seen.has(key)) {
        throw new EngineError('INVALID_SNAPSHOT', `Snapshot contains duplicate parameter "${key}".`, {
          layerId: snapshot.layerId,
        });
      }
      seen.add(key);
      if (snapshot.kind !== record.kind || snapshot.trainable !== record.trainable) {
        throw new EngineError('INVALID_SNAPSHOT', `Parameter metadata mismatch for "${key}".`);
      }
      if (
        snapshot.shape.length !== record.shape.length ||
        snapshot.shape.some((dim, index) => dim !== record.shape[index])
      ) {
        throw new EngineError(
          'INVALID_SNAPSHOT',
          `Snapshot shape [${snapshot.shape.join(', ')}] for "${key}" does not match [${record.shape.join(', ')}].`,
          { layerId: snapshot.layerId },
        );
      }
      const expected = shapeSize(record.shape);
      if (snapshot.values.length !== expected) {
        throw new EngineError(
          'INVALID_SNAPSHOT',
          `Snapshot parameter "${key}" has ${snapshot.values.length} values; expected ${expected}.`,
          { layerId: snapshot.layerId },
        );
      }
      const data = Float32Array.from(snapshot.values);
      for (let i = 0; i < data.length; i++) {
        if (!Number.isFinite(data[i]) || (record.kind === 'movingVariance' && data[i]! < 0)) {
          throw new EngineError(
            'INVALID_SNAPSHOT',
            `Snapshot parameter "${key}" contains a non-finite value or negative variance at index ${i}.`,
            { layerId: snapshot.layerId },
          );
        }
      }
      pending.push({ record, snapshot, data });
    }

    if (pending.length !== this.records.size) {
      const missing = this.list()
        .filter((record) => !seen.has(record.key))
        .map((record) => record.key);
      throw new EngineError(
        'INVALID_SNAPSHOT',
        `Snapshot is missing parameters: ${missing.join(', ')}.`,
      );
    }

    for (const { record, snapshot, data } of pending) {
      this.assign(record, data);
      record.origin = snapshot.origin;
    }
  }

  /** Dispose every variable. Idempotent. */
  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    for (const record of this.records.values()) {
      record.variable.dispose();
    }
    this.records.clear();
    this.byVariableName.clear();
    this.specs.clear();
  }

  private assign(record: ParameterRecord, data: Float32Array): void {
    const tensor = tf.tensor(data, record.shape, 'float32');
    try {
      record.variable.assign(tensor);
    } finally {
      tensor.dispose();
    }
  }
}

export function buildWeightsFile(
  architecture: Architecture,
  parameters: readonly ParameterSnapshot[],
  exportedAt: string = new Date().toISOString(),
): WeightsFile {
  return {
    kind: WEIGHTS_FILE_KIND,
    schemaVersion: WEIGHTS_SCHEMA_VERSION,
    exportedAt,
    architectureId: architecture.id,
    architectureSeed: architecture.seed,
    architectureFingerprint: fingerprintArchitecture(architecture),
    parameters: parameters.map((parameter) => ({
      ...parameter,
      shape: parameter.shape.slice(),
      values: parameter.values.slice(),
    })),
  };
}
