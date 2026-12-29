import * as tf from '@tensorflow/tfjs';
import type {
  Architecture,
  ForwardPassSummary,
  GradientInspection,
  GradientSummary,
  LayerDetail,
  LayerExecutionInfo,
  LayerNode,
  ShapeReport,
  TensorSnapshot,
  WeightsFile,
} from '../types';
import { EngineError, errorMessage } from './errors';
import { fingerprintArchitecture } from './fingerprint';
import { createRandom, hashSeed } from './prng';
import { forwardLayerNode, type ForwardContext, type ForwardMode } from './registry';
import { checkResourceLimits } from './resources';
import { inferArchitecture } from './shapeInference';
import { buildWeightsFile, WeightStore } from './weights';

/**
 * Which layers to snapshot during a forward pass:
 *  - `'none'` (default): no snapshots
 *  - `'all'`: the input layer plus every executed layer
 *  - a list of layer ids: only those layers (unknown ids throw)
 */
export type CaptureSpec = 'none' | 'all' | readonly string[];

export interface ForwardOptions {
  /** Evaluate the classification loss input, omitting a final softmax. */
  logits?: boolean;
  /** `'eval'` (default) uses moving stats and disables dropout. */
  mode?: ForwardMode;
  /**
   * Base seed for stochastic layers in train mode. Defaults to a seed derived
   * from the architecture seed and an internal train-pass counter. Pass an
   * explicit value (e.g. hash of run seed + step) for reproducible training.
   */
  rngSeed?: number;
  capture?: CaptureSpec;
  /** Batch element to snapshot (default 0). Does not affect the output tensor. */
  sampleIndex?: number;
  /** Batch-norm moving-stat update in train mode (default: true in train mode). */
  updateMovingStats?: boolean;
  /**
   * Collect per-layer diagnostics (dropout masks, batch-norm statistics) from
   * the exact tensors used by this pass. Off by default so normal forwards do
   * not pay for data readbacks.
   */
  captureDetails?: boolean;
}

export interface ForwardResult {
  /** Output tensor for the whole batch. Caller must call `dispose()`. */
  readonly output: tf.Tensor;
  /** Per-sample snapshots keyed by layer id (empty unless `capture` was set). */
  readonly snapshots: ReadonlyMap<string, TensorSnapshot>;
  /** Layer diagnostics keyed by layer id (empty unless `captureDetails` was set). */
  readonly layerDetails: ReadonlyMap<string, LayerDetail>;
  readonly summary: ForwardPassSummary;
  dispose(): void;
}

type GradientObserver = (layerId: string, gradient: tf.Tensor) => void;

// Insert a differentiable identity at a layer boundary. The observer borrows
// dy only during backpropagation. No re-execution of dropout or BatchNorm.
function observeOutput(x: tf.Tensor, id: string, observe: GradientObserver) {
  return tf.customGrad(input => ({
    value: (input as tf.Tensor).clone(),
    gradFunc: (dy: tf.Tensor) => {
      observe(id, dy);
      return dy.clone();
    },
  }))(x);
}

export interface LossAndGradientsOptions extends ForwardOptions {
  onActivationGradient?: GradientObserver;
  /** Defaults to `'train'`. */
  mode?: ForwardMode;
}

export interface ParameterGradient {
  layerId: string;
  name: string;
  variableName: string;
  grad: tf.Tensor;
}

export interface LossAndGradientsResult {
  /** Real mean softmax cross-entropy on logits (trailing Softmax fused). */
  readonly loss: tf.Scalar;
  /** Real mean accuracy of the batch. */
  readonly accuracy: tf.Scalar;
  readonly gradients: ParameterGradient[];
  /** Gradients keyed by variable name, ready for `optimizer.applyGradients`. */
  readonly gradsByName: Record<string, tf.Tensor>;
  readonly summary: ForwardPassSummary;
  dispose(): void;
}

interface ResolvedForward {
  mode: ForwardMode;
  rngSeed?: number;
  updateMovingStats: boolean;
}

function now(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

/**
 * Copy one sample of a real tensor into an immutable JS snapshot.
 * Snapshot shape excludes the batch dimension; values are row-major float32.
 */
export function snapshotTensor(
  layerId: string,
  tensor: tf.Tensor,
  sampleIndex = 0,
): TensorSnapshot {
  const shape = tensor.shape.slice(1);
  const perSample = shape.reduce((total, dim) => total * dim, 1);
  const flat = tensor.dataSync();
  const offset = sampleIndex * perSample;
  const data = new Float32Array(perSample);
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  let hasNaN = false;
  for (let i = 0; i < perSample; i++) {
    const value = flat[offset + i] ?? 0;
    data[i] = value;
    if (Number.isNaN(value)) {
      hasNaN = true;
    } else {
      if (value < min) min = value;
      if (value > max) max = value;
    }
  }
  return {
    layerId,
    shape,
    data,
    min: perSample === 0 || hasNaN ? Number.NaN : min,
    max: perSample === 0 || hasNaN ? Number.NaN : max,
  };
}

/**
 * Live model runtime: owns the weights of one architecture, executes real
 * TF.js forward passes, captures intermediate tensors and computes real
 * loss/gradients. Dispose it when the architecture changes or the workspace
 * unmounts.
 */
export class ModelRuntime {
  readonly architecture: Architecture;
  readonly report: ShapeReport;
  readonly weights: WeightStore;
  readonly inputShape: [number, number, number];
  readonly fingerprint: string;

  private disposed = false;
  private trainForwardCounter = 0;

  constructor(architecture: Architecture) {
    this.architecture = structuredClone(architecture);
    this.report = inferArchitecture(this.architecture);
    if (!this.report.ok) {
      const first = this.report.issues.find((entry) => entry.severity === 'error');
      throw new EngineError(
        'INVALID_ARCHITECTURE',
        first ? `Invalid architecture: ${first.message}` : 'Invalid architecture.',
        { issues: this.report.issues },
      );
    }
    const guard = checkResourceLimits(this.architecture, this.report, {
      batchSize: 1,
      training: false,
    });
    if (!guard.ok) {
      const first = guard.issues.find((entry) => entry.severity === 'error');
      throw new EngineError(
        'RESOURCE_LIMIT',
        first ? `Resource limit exceeded: ${first.message}` : 'Resource limit exceeded.',
        { issues: guard.issues },
      );
    }
    const inputNode = this.architecture.layers[0];
    if (!inputNode || inputNode.type !== 'input') {
      throw new EngineError('INVALID_ARCHITECTURE', 'The architecture is missing its input layer.');
    }
    this.inputShape = [inputNode.config.height, inputNode.config.width, inputNode.config.channels];
    this.fingerprint = fingerprintArchitecture(this.architecture);
    this.weights = new WeightStore(this.architecture, this.report);
  }

  private assertAlive(): void {
    if (this.disposed) {
      throw new EngineError('DISPOSED', 'This model runtime has been disposed.');
    }
  }

  private validateInput(input: tf.Tensor, sampleIndex: number): void {
    if (input.dtype !== 'float32') {
      throw new EngineError(
        'INPUT_DTYPE',
        `Input tensor must be float32, received ${input.dtype}.`,
      );
    }
    if (input.rank !== 4) {
      throw new EngineError(
        'INPUT_RANK',
        `Input tensor must have rank 4 [batch, height, width, channels], received rank ${input.rank}.`,
      );
    }
    const [batch, height, width, channels] = input.shape as [number, number, number, number];
    const [expectedHeight, expectedWidth, expectedChannels] = this.inputShape;
    if (height !== expectedHeight || width !== expectedWidth || channels !== expectedChannels) {
      throw new EngineError(
        'INPUT_SHAPE_MISMATCH',
        `Input tensor shape [${batch}, ${height}, ${width}, ${channels}] does not match the architecture input [batch, ${expectedHeight}, ${expectedWidth}, ${expectedChannels}].`,
      );
    }
    if (batch < 1) {
      throw new EngineError('INPUT_SHAPE_MISMATCH', 'Input batch must contain at least one sample.');
    }
    if (!Number.isInteger(sampleIndex) || sampleIndex < 0 || sampleIndex >= batch) {
      throw new EngineError(
        'SAMPLE_INDEX',
        `sampleIndex ${sampleIndex} is out of range for batch size ${batch}.`,
      );
    }
  }

  private resolveCapture(capture: CaptureSpec | undefined): Set<string> | null {
    if (capture === undefined || capture === 'none') {
      return null;
    }
    if (capture === 'all') {
      return new Set(this.architecture.layers.map((layer) => layer.id));
    }
    const known = new Set(this.architecture.layers.map((layer) => layer.id));
    const ids = new Set<string>();
    for (const id of capture) {
      if (!known.has(id)) {
        throw new EngineError(
          'UNKNOWN_CAPTURE_LAYER',
          `Cannot capture layer "${id}": it does not exist in this architecture.`,
        );
      }
      ids.add(id);
    }
    return ids;
  }

  /**
   * Execute the layer stack on an already-validated input inside the caller's
   * tensor scope. Intermediates stay alive until the caller's scope ends —
   * this is what makes `tf.variableGrads` work — and the output is NOT kept.
   */
  private runLayers(
    input: tf.Tensor,
    resolved: ResolvedForward,
    layerNodes: readonly LayerNode[],
    onLayer?: (
      layer: LayerNode,
      output: tf.Tensor,
      forwardMs: number,
      detail?: LayerDetail,
    ) => void,
    captureDetails = false,
    observe?: GradientObserver,
  ): { output: tf.Tensor; summary: ForwardPassSummary } {
    const startedAt = now();
    let x = input;
    const layersInfo: LayerExecutionInfo[] = [];
    const baseSeed =
      resolved.mode === 'train'
        ? (resolved.rngSeed ?? hashSeed(this.architecture.seed, 'forward', this.trainForwardCounter++))
        : (resolved.rngSeed ?? 0);

    for (const layer of layerNodes) {
      if (layer.type === 'input') {
        continue;
      }
      const layerRandom = createRandom(hashSeed(baseSeed, layer.id, 'layer'));
      let layerDetail: LayerDetail | undefined;
      const ctx: ForwardContext = {
        mode: resolved.mode,
        layerId: layer.id,
        updateMovingStats: resolved.updateMovingStats,
        random: layerRandom.next,
        getParam: (name) => this.weights.get(layer.id, name).variable,
        reportDetail: captureDetails
          ? (detail) => {
              layerDetail = detail;
            }
          : undefined,
      };
      const layerStartedAt = now();
      let y: tf.Tensor;
      try {
        y = forwardLayerNode(layer, x, ctx);
      } catch (error) {
        if (error instanceof EngineError) {
          throw error;
        }
        throw new EngineError(
          'FORWARD_FAILED',
          `Forward pass failed at layer "${layer.name}" (${layer.type}): ${errorMessage(error)}`,
          { layerId: layer.id, cause: error },
        );
      }
      const forwardMs = now() - layerStartedAt;
      if (resolved.mode === 'train' && resolved.updateMovingStats && layer.type === 'batchNorm') {
        this.weights.markTrained(layer.id, 'movingMean');
        this.weights.markTrained(layer.id, 'movingVariance');
      }
      layersInfo.push({
        layerId: layer.id,
        layerType: layer.type,
        outputShape: y.shape.slice(),
        forwardMs,
      });
      onLayer?.(layer, y, forwardMs, layerDetail);
      x = observe ? observeOutput(y, layer.id, observe) : y;
    }

    return {
      output: x,
      summary: {
        architectureId: this.architecture.id,
        mode: resolved.mode,
        backend: tf.getBackend(),
        inputShape: input.shape.slice(),
        outputShape: x.shape.slice(),
        layers: layersInfo,
        totalMs: now() - startedAt,
      },
    };
  }

  /**
   * Real forward pass. Intermediates are disposed before returning; only the
   * output tensor (caller-disposed) and JS snapshots (if requested) survive.
   */
  forward(input: tf.Tensor, options: ForwardOptions = {}): ForwardResult {
    this.assertAlive();
    const mode = options.mode ?? 'eval';
    const sampleIndex = options.sampleIndex ?? 0;
    this.validateInput(input, sampleIndex);
    const captureIds = this.resolveCapture(options.capture);
    const resolved: ResolvedForward = {
      mode,
      rngSeed: options.rngSeed,
      updateMovingStats: options.updateMovingStats ?? mode === 'train',
    };
    const snapshots = new Map<string, TensorSnapshot>();
    const layerDetails = new Map<string, LayerDetail>();

    tf.engine().startScope();
    try {
      const inputLayer = this.architecture.layers[0];
      if (inputLayer && captureIds?.has(inputLayer.id)) {
        snapshots.set(inputLayer.id, snapshotTensor(inputLayer.id, input, sampleIndex));
      }
      const executed = this.runLayers(
        input,
        resolved,
        options.logits ? this.resolveLossHead().headLayers : this.architecture.layers,
        (layer, y, _forwardMs, detail) => {
          if (captureIds?.has(layer.id)) {
            snapshots.set(layer.id, snapshotTensor(layer.id, y, sampleIndex));
          }
          if (detail) {
            layerDetails.set(layer.id, detail);
          }
        },
        options.captureDetails === true,
      );
      // If every executed layer was a pass-through (e.g. dropout in eval mode),
      // the result aliases the caller's input. Clone it so `dispose()` only
      // ever releases tensors owned by this result.
      const output = executed.output === input ? tf.clone(input) : executed.output;
      const summary = executed.summary;
      tf.keep(output);
      let released = false;
      return {
        output,
        snapshots,
        layerDetails,
        summary,
        dispose: () => {
          if (!released) {
            released = true;
            output.dispose();
          }
        },
      };
    } finally {
      tf.engine().endScope();
    }
  }

  private resolveLossHead(): { headLayers: LayerNode[]; classes: number } {
    const allLayers = this.architecture.layers;
    const last = allLayers[allLayers.length - 1];
    const trailingSoftmax = last?.type === 'softmax';
    const headLayers = trailingSoftmax ? allLayers.slice(0, -1) : allLayers.slice();
    const headInference = trailingSoftmax
      ? this.report.layers[this.report.layers.length - 2]
      : this.report.layers[this.report.layers.length - 1];
    const headShape = headInference ? headInference.outputShape : this.inputShape;
    if (headShape.length !== 1) {
      throw new EngineError(
        'LOSS_REQUIRES_FLAT_OUTPUT',
        `Training requires a flat output vector [classes], but the architecture produces [${headShape.join(', ')}]. Add Flatten / Dense layers so the network ends in a class vector.`,
      );
    }
    const classes = headShape[0] ?? 0;
    if (classes < 2) {
      throw new EngineError(
        'LOSS_REQUIRES_FLAT_OUTPUT',
        `Training requires at least two output classes, but the output has ${classes} value.`,
      );
    }
    return { headLayers, classes };
  }

  /**
   * Real loss + gradients for one batch.
   *
   * Loss is mean softmax cross-entropy computed from logits. If the final layer
   * is Softmax it is fused into the loss (its separate forward is skipped);
   * otherwise the final output is treated as logits. Accuracy is the mean
   * argmax match. Intermediates are disposed; the returned loss, accuracy and
   * gradient tensors stay alive until `dispose()`.
   */
  lossAndGradients(
    input: tf.Tensor,
    labels: ArrayLike<number>,
    options: LossAndGradientsOptions = {},
  ): LossAndGradientsResult {
    this.assertAlive();
    const mode = options.mode ?? 'train';
    this.validateInput(input, 0);
    const batchSize = input.shape[0] ?? 0;
    const { headLayers, classes } = this.resolveLossHead();

    if (labels.length !== batchSize) {
      throw new EngineError(
        'INVALID_LABELS',
        `Expected ${batchSize} labels for a batch of ${batchSize}, received ${labels.length}.`,
      );
    }
    const labelData = new Int32Array(batchSize);
    for (let i = 0; i < batchSize; i++) {
      const label = labels[i];
      if (label === undefined || !Number.isInteger(label) || label < 0 || label >= classes) {
        throw new EngineError(
          'INVALID_LABELS',
          `Label ${String(label)} at index ${i} is not an integer class id in [0, ${classes - 1}].`,
        );
      }
      labelData[i] = label;
    }

    const trainableVars = this.weights.trainableVariables();
    if (trainableVars.length === 0) {
      throw new EngineError(
        'NO_TRAINABLE_PARAMS',
        'This architecture has no trainable parameters. Add a Conv2D or Dense layer before training.',
      );
    }

    const resolved: ResolvedForward = {
      mode,
      rngSeed: options.rngSeed,
      updateMovingStats: options.updateMovingStats ?? mode === 'train',
    };

    tf.engine().startScope();
    try {
      const labelsTensor = tf.tensor1d(labelData, 'int32');
      const oneHot = tf.oneHot(labelsTensor, classes, 1, 0, 'float32');
      // TF.js records a gradient tape while the loss callback runs, so the
      // forward pass itself must execute inside the callback. `tf.variableGrads`
      // tidies the callback, so the accuracy tensor is explicitly kept.
      const holder: { accuracy: tf.Scalar | null; summary: ForwardPassSummary | null } = {
        accuracy: null,
        summary: null,
      };
      const observe = options.onActivationGradient;
      const objective = () => {
        const executed = this.runLayers(input, resolved, headLayers, undefined, false, observe);
        if (executed.output.rank !== 2 || (executed.output.shape[1] ?? 0) !== classes) {
          throw new EngineError(
            'LOSS_REQUIRES_FLAT_OUTPUT',
            `Expected logits of shape [batch, ${classes}], received [${executed.output.shape.join(', ')}].`,
          );
        }
        const logits = executed.output as tf.Tensor2D;
        holder.summary = executed.summary;
        const predictions = tf.argMax(logits, -1);
        const accuracy = tf.mean(tf.cast(tf.equal(predictions, labelsTensor), 'float32')) as tf.Scalar;
        tf.keep(accuracy);
        holder.accuracy = accuracy;
        return tf.losses.softmaxCrossEntropy(oneHot, logits) as tf.Scalar;
      };
      // Include x as a differentiation source so TF.js retains layers before
      // the first parameter. Only trainable variables reach the optimizer.
      const differentiate = () => {
        if (!observe) return tf.variableGrads(objective, trainableVars);
        const result = tf.valueAndGrads(objective)([input, ...trainableVars]);
        observe(headLayers[0]!.id, result.grads[0]!);
        const grads: Record<string,tf.Tensor> = {};
        trainableVars.forEach((v,i) => { grads[v.name] = result.grads[i+1]!; });
        return { value: result.value as tf.Scalar, grads };
      };
      const { value: loss, grads } = differentiate();

      if (!holder.accuracy || !holder.summary) {
        throw new EngineError('FORWARD_FAILED', 'The training forward pass produced no accuracy.');
      }
      const accuracy = holder.accuracy;
      const summary = holder.summary;

      const gradients: ParameterGradient[] = [];
      const gradsByName: Record<string, tf.Tensor> = {};
      for (const record of this.weights.list()) {
        if (!record.trainable) {
          continue;
        }
        const grad = grads[record.variableName];
        if (grad) {
          gradients.push({
            layerId: record.layerId,
            name: record.name,
            variableName: record.variableName,
            grad,
          });
          gradsByName[record.variableName] = grad;
        }
      }

      const kept: tf.Tensor[] = [loss, accuracy, ...gradients.map((entry) => entry.grad)];
      for (const tensor of kept) {
        tf.keep(tensor);
      }
      let released = false;
      return {
        loss,
        accuracy,
        gradients,
        gradsByName,
        summary,
        dispose: () => {
          if (released) {
            return;
          }
          released = true;
          for (const tensor of kept) {
            tensor.dispose();
          }
        },
      };
    } finally {
      tf.engine().endScope();
    }
  }

  /**
   * Compute real gradient statistics for one batch without mutating weights or
   * batch-norm moving statistics (unless explicitly requested). Everything is
   * read into JS and disposed before returning.
   */
  inspectGradients(
    input: tf.Tensor,
    labels: ArrayLike<number>,
    options: LossAndGradientsOptions = {},
  ): GradientInspection {
    const result = this.lossAndGradients(input, labels, {
      updateMovingStats: false,
      ...options,
    });
    try {
      const loss = result.loss.dataSync()[0] ?? Number.NaN;
      const accuracy = result.accuracy.dataSync()[0] ?? Number.NaN;
      const gradients: GradientSummary[] = result.gradients.map(({ layerId, name, grad }) => {
        const values = grad.dataSync();
        let sum = 0;
        let absSum = 0;
        let squareSum = 0;
        let maxAbs = 0;
        for (let i = 0; i < values.length; i++) {
          const value = values[i] ?? 0;
          const magnitude = Math.abs(value);
          sum += value;
          absSum += magnitude;
          squareSum += value * value;
          if (magnitude > maxAbs) {
            maxAbs = magnitude;
          }
        }
        const count = values.length;
        return {
          layerId,
          paramName: name,
          shape: grad.shape.slice(),
          norm: Math.sqrt(squareSum),
          mean: count > 0 ? sum / count : 0,
          meanAbs: count > 0 ? absSum / count : 0,
          maxAbs,
        };
      });
      return { loss, accuracy, gradients };
    } finally {
      result.dispose();
    }
  }

  /** Export architecture + current weights (with provenance) as a WeightsFile. */
  exportWeights(exportedAt?: string): WeightsFile {
    this.assertAlive();
    return buildWeightsFile(this.architecture, this.weights.snapshot(), exportedAt);
  }

  /** Dispose all weights. Idempotent; further calls throw `DISPOSED`. */
  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.weights.dispose();
  }
}
