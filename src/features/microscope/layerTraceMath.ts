import type { DropoutMaskDetail, PaddingMode, TensorSnapshot } from '../../types';
import { computeSpatialPadding, type SpatialPadding2D } from '../../engine/padding';
import { channelValues, patchOrigin } from './traceMath';

/**
 * Pure trace arithmetic for the Phase 3B Microscope layers.
 *
 * Every result is derived from real tensor snapshots captured during a forward
 * pass, plus real weights read from the runtime. Each trace re-computes the
 * selected element and compares it with the engine's own output; a mismatch is
 * reported as a non-zero delta instead of being hidden.
 */

function clampInt(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.min(max, Math.max(min, Math.round(value)));
}

export function traceMatches(computed: number, engine: number): boolean {
  return (
    Number.isFinite(computed) &&
    Number.isFinite(engine) &&
    Math.abs(computed - engine) <= 1e-3 + 1e-3 * Math.abs(engine)
  );
}

function spatialShape(snapshot: TensorSnapshot, label: string): [number, number, number] {
  if (snapshot.shape.length !== 3) {
    throw new Error(
      `${label} must be a spatial [H, W, C] tensor, received [${snapshot.shape.join(', ')}].`,
    );
  }
  const height = snapshot.shape[0] ?? 0;
  const width = snapshot.shape[1] ?? 0;
  const channels = snapshot.shape[2] ?? 0;
  if (height < 1 || width < 1 || channels < 1) {
    throw new Error(`${label} has an empty shape [${snapshot.shape.join(', ')}].`);
  }
  if (snapshot.data.length < height * width * channels) {
    throw new Error(
      `${label} holds ${snapshot.data.length} values but its shape needs ${height * width * channels}.`,
    );
  }
  return [height, width, channels];
}

function vectorShape(snapshot: TensorSnapshot, label: string): [number] {
  if (snapshot.shape.length !== 1) {
    throw new Error(`${label} must be a flat [features] tensor, received [${snapshot.shape.join(', ')}].`);
  }
  const length = snapshot.shape[0] ?? 0;
  if (length < 1) {
    throw new Error(`${label} has an empty shape [${snapshot.shape.join(', ')}].`);
  }
  if (snapshot.data.length < length) {
    throw new Error(`${label} holds ${snapshot.data.length} values but its shape needs ${length}.`);
  }
  return [length];
}

function sameShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((dim, index) => dim === b[index]);
}

/* -------------------------------------------------------------------------- */
/* Activations                                                                */
/* -------------------------------------------------------------------------- */

export type ActivationType = 'relu' | 'leakyRelu' | 'sigmoid' | 'tanh';

export function applyActivation(type: ActivationType, x: number, alpha = 0.2): number {
  switch (type) {
    case 'relu':
      return x > 0 ? x : 0;
    case 'leakyRelu':
      return x >= 0 ? x : alpha * x;
    case 'sigmoid':
      return 1 / (1 + Math.exp(-x));
    case 'tanh':
      return Math.tanh(x);
  }
}

export function activationFormula(type: ActivationType, alpha = 0.2): string {
  switch (type) {
    case 'relu':
      return 'f(x) = max(0, x)';
    case 'leakyRelu':
      return `f(x) = x if x ≥ 0, else ${alpha}·x`;
    case 'sigmoid':
      return 'f(x) = 1 / (1 + e⁻ˣ)';
    case 'tanh':
      return 'f(x) = tanh(x) = (eˣ − e⁻ˣ) / (eˣ + e⁻ˣ)';
  }
}

export interface ActivationTrace {
  type: ActivationType;
  alpha: number;
  shape: number[];
  /** Flat row-major element index within the tensor. */
  index: number;
  /** Input activation (before). */
  x: number;
  /** The same activation evaluated from the layer's formula. */
  computed: number;
  /** The engine's own output at this element. */
  engine: number;
  delta: number;
  matchesEngine: boolean;
  /** Real min/max of the whole input tensor (used to choose a curve window). */
  inputMin: number;
  inputMax: number;
}

export function buildActivationTrace(
  input: TensorSnapshot,
  output: TensorSnapshot,
  type: ActivationType,
  alpha: number,
  flatIndex: number,
): ActivationTrace {
  if (!sameShape(input.shape, output.shape)) {
    throw new Error(
      `Activation input shape [${input.shape.join(', ')}] does not match output shape [${output.shape.join(', ')}].`,
    );
  }
  const length = input.data.length;
  if (length < 1 || output.data.length < length) {
    throw new Error('Activation snapshots are empty or mismatched.');
  }
  const index = clampInt(flatIndex, 0, length - 1);
  const x = input.data[index] ?? 0;
  const engine = output.data[index] ?? Number.NaN;
  const computed = applyActivation(type, x, alpha);
  const delta = computed - engine;
  let inputMin = Number.POSITIVE_INFINITY;
  let inputMax = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < length; i++) {
    const value = input.data[i] ?? 0;
    if (value < inputMin) inputMin = value;
    if (value > inputMax) inputMax = value;
  }
  return {
    type,
    alpha,
    shape: input.shape.slice(),
    index,
    x,
    computed,
    engine,
    delta,
    matchesEngine: traceMatches(computed, engine),
    inputMin,
    inputMax,
  };
}

/** Evaluate the activation over a real plotting domain for the SVG curve. */
export function sampleActivationCurve(
  type: ActivationType,
  alpha: number,
  domainMin: number,
  domainMax: number,
  samples = 96,
): Array<{ x: number; y: number }> {
  const count = Math.max(2, Math.round(samples));
  const span = domainMax - domainMin;
  const points: Array<{ x: number; y: number }> = [];
  for (let i = 0; i < count; i++) {
    const x = domainMin + (span * i) / (count - 1);
    points.push({ x, y: applyActivation(type, x, alpha) });
  }
  return points;
}

/* -------------------------------------------------------------------------- */
/* Pooling                                                                    */
/* -------------------------------------------------------------------------- */

export type PoolKind = 'max' | 'avg';

export interface Pool2DConfig {
  kind: PoolKind;
  poolSize: readonly [number, number];
  strides: readonly [number, number];
  padding: PaddingMode;
}

export interface Pool2DSelection {
  outY: number;
  outX: number;
  channel: number;
}

export interface PoolWindowCell {
  ky: number;
  kx: number;
  /** Real input value, or 0 for a padding cell. */
  value: number;
  isPadding: boolean;
  inputY: number | null;
  inputX: number | null;
  /** True for the winning cell of a max pool (first maximum on ties). */
  isWinner: boolean;
}

export interface Pool2DTrace {
  kind: PoolKind;
  poolHeight: number;
  poolWidth: number;
  padding: SpatialPadding2D;
  outHeight: number;
  outWidth: number;
  channels: number;
  selection: Pool2DSelection;
  /** Window origin in unpadded input coordinates (negative at borders). */
  windowOrigin: { y: number; x: number };
  /** `poolHeight × poolWidth` cells, row-major. */
  cells: PoolWindowCell[];
  validCount: number;
  paddingCount: number;
  /** Sum of valid cells in the window. */
  sum: number;
  /** Divisor used by average pooling (valid cells; padding excluded). */
  divisor: number;
  /** Recomputed output value: max or valid-cell mean. */
  computed: number;
  engine: number;
  delta: number;
  matchesEngine: boolean;
  argmax: { ky: number; kx: number; inputY: number; inputX: number; value: number } | null;
}

export function buildPool2DTrace(
  input: TensorSnapshot,
  output: TensorSnapshot,
  config: Pool2DConfig,
  selection: Pool2DSelection,
): Pool2DTrace {
  const [inHeight, inWidth, inChannels] = spatialShape(input, 'Pool input');
  const [outHeight, outWidth, outChannels] = spatialShape(output, 'Pool output');
  const [ph, pw] = config.poolSize;
  const [sh, sw] = config.strides;
  if (ph < 1 || pw < 1 || sh < 1 || sw < 1) {
    throw new Error('Pool trace received an empty window or stride.');
  }
  if (outChannels !== inChannels) {
    throw new Error(
      `Pool output has ${outChannels} channels but the input has ${inChannels}; pooling preserves channels.`,
    );
  }
  const padding = computeSpatialPadding([inHeight, inWidth], [ph, pw], [sh, sw], config.padding);
  if (padding.outHeight !== outHeight || padding.outWidth !== outWidth) {
    throw new Error(
      `Pool output shape ${outHeight}×${outWidth} does not match the padding math (${padding.outHeight}×${padding.outWidth}).`,
    );
  }
  const clamped: Pool2DSelection = {
    outY: clampInt(selection.outY, 0, outHeight - 1),
    outX: clampInt(selection.outX, 0, outWidth - 1),
    channel: clampInt(selection.channel, 0, inChannels - 1),
  };
  const { outY, outX, channel } = clamped;
  const { windowY, windowX } = patchOrigin(outY, outX, padding, [sh, sw]);

  const cells: PoolWindowCell[] = [];
  let paddingCount = 0;
  let validCount = 0;
  let sum = 0;
  for (let ky = 0; ky < ph; ky++) {
    for (let kx = 0; kx < pw; kx++) {
      const inputY = windowY + ky;
      const inputX = windowX + kx;
      const isPadding = inputY < 0 || inputY >= inHeight || inputX < 0 || inputX >= inWidth;
      const value = isPadding
        ? 0
        : (input.data[(inputY * inWidth + inputX) * inChannels + channel] ?? 0);
      if (isPadding) {
        paddingCount++;
      } else {
        validCount++;
        sum += value;
      }
      cells.push({
        ky,
        kx,
        value,
        isPadding,
        inputY: isPadding ? null : inputY,
        inputX: isPadding ? null : inputX,
        isWinner: false,
      });
    }
  }

  let computed: number;
  let argmax: Pool2DTrace['argmax'] = null;
  if (config.kind === 'max') {
    let best = Number.NEGATIVE_INFINITY;
    let bestCell: PoolWindowCell | null = null;
    for (const cell of cells) {
      if (!cell.isPadding && cell.value > best) {
        best = cell.value;
        bestCell = cell;
      }
    }
    computed = validCount > 0 ? best : Number.NaN;
    if (bestCell) {
      bestCell.isWinner = true;
      argmax = {
        ky: bestCell.ky,
        kx: bestCell.kx,
        inputY: bestCell.inputY ?? 0,
        inputX: bestCell.inputX ?? 0,
        value: bestCell.value,
      };
    }
  } else {
    computed = validCount > 0 ? sum / validCount : Number.NaN;
  }

  const engine = output.data[(outY * outWidth + outX) * outChannels + channel] ?? Number.NaN;
  const delta = computed - engine;
  return {
    kind: config.kind,
    poolHeight: ph,
    poolWidth: pw,
    padding,
    outHeight,
    outWidth,
    channels: inChannels,
    selection: clamped,
    windowOrigin: { y: windowY, x: windowX },
    cells,
    validCount,
    paddingCount,
    sum,
    divisor: validCount,
    computed,
    engine,
    delta,
    matchesEngine: traceMatches(computed, engine),
    argmax,
  };
}

/* -------------------------------------------------------------------------- */
/* Batch normalization                                                        */
/* -------------------------------------------------------------------------- */

export interface BatchNormTraceOptions {
  mode: 'eval' | 'train';
  source: 'moving' | 'batch';
  mean: ArrayLike<number>;
  variance: ArrayLike<number>;
  epsilon: number;
  gamma?: ArrayLike<number> | null;
  beta?: ArrayLike<number> | null;
  scale: boolean;
  center: boolean;
  flatIndex: number;
}

export interface ChannelDistribution {
  values: Float32Array;
  count: number;
  min: number;
  max: number;
  mean: number;
  std: number;
}

export interface BatchNormTrace {
  shape: number[];
  spatial: boolean;
  channels: number;
  /** Selected flat element (spatial: (y·W + x)·C + c; flat: feature index). */
  flatIndex: number;
  channel: number;
  y: number | null;
  x: number | null;
  mode: 'eval' | 'train';
  source: 'moving' | 'batch';
  /** Input value before normalization. */
  input: number;
  /** Statistics actually used for the selected channel. */
  statMean: number;
  statVariance: number;
  epsilon: number;
  invStd: number;
  normalized: number;
  gamma: number;
  beta: number;
  computed: number;
  engine: number;
  delta: number;
  matchesEngine: boolean;
  distribution: ChannelDistribution;
}

/** Population moments per channel for the current single-sample snapshot. */
export function computeBatchMoments(input: TensorSnapshot): {
  mean: Float32Array;
  variance: Float32Array;
  channels: number;
  axes: number[];
  countPerChannel: number;
} {
  let channels: number;
  let countPerChannel: number;
  let axes: number[];
  if (input.shape.length === 3) {
    const [height, width, c] = spatialShape(input, 'Batch norm input');
    channels = c;
    countPerChannel = height * width;
    axes = [0, 1, 2];
  } else {
    const [length] = vectorShape(input, 'Batch norm input');
    channels = length;
    countPerChannel = 1;
    axes = [0];
  }
  const mean = new Float32Array(channels);
  const variance = new Float32Array(channels);
  for (let c = 0; c < channels; c++) {
    let sum = 0;
    for (let pos = 0; pos < countPerChannel; pos++) {
      sum += input.data[pos * channels + c] ?? 0;
    }
    const m = sum / countPerChannel;
    let sq = 0;
    for (let pos = 0; pos < countPerChannel; pos++) {
      const diff = (input.data[pos * channels + c] ?? 0) - m;
      sq += diff * diff;
    }
    mean[c] = m;
    variance[c] = sq / countPerChannel;
  }
  return { mean, variance, channels, axes, countPerChannel };
}

function distributionStats(values: Float32Array): ChannelDistribution {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    const value = values[i] ?? 0;
    if (value < min) min = value;
    if (value > max) max = value;
    sum += value;
  }
  const count = values.length;
  const mean = count > 0 ? sum / count : Number.NaN;
  let sq = 0;
  for (let i = 0; i < count; i++) {
    const diff = (values[i] ?? 0) - mean;
    sq += diff * diff;
  }
  return {
    values,
    count,
    min: count > 0 ? min : Number.NaN,
    max: count > 0 ? max : Number.NaN,
    mean,
    std: count > 0 ? Math.sqrt(sq / count) : Number.NaN,
  };
}

export function buildBatchNormTrace(
  input: TensorSnapshot,
  output: TensorSnapshot,
  options: BatchNormTraceOptions,
): BatchNormTrace {
  if (!sameShape(input.shape, output.shape)) {
    throw new Error(
      `Batch norm input shape [${input.shape.join(', ')}] does not match output shape [${output.shape.join(', ')}].`,
    );
  }
  const spatial = input.shape.length === 3;
  if (!spatial && input.shape.length !== 1) {
    throw new Error(`Batch norm trace needs a [H, W, C] or [features] tensor, received [${input.shape.join(', ')}].`);
  }
  let width = 1;
  let channels: number;
  if (spatial) {
    const dims = spatialShape(input, 'Batch norm input');
    width = dims[1];
    channels = dims[2];
  } else {
    [channels] = vectorShape(input, 'Batch norm input');
  }
  const total = input.data.length;
  if (output.data.length < total) {
    throw new Error('Batch norm output snapshot is shorter than its input.');
  }
  if (options.mean.length < channels || options.variance.length < channels) {
    throw new Error(
      `Batch norm statistics need ${channels} channel values, received mean ${options.mean.length}, variance ${options.variance.length}.`,
    );
  }
  if (options.scale && (!options.gamma || options.gamma.length < channels)) {
    throw new Error(`Batch norm scale=true needs ${channels} gamma values.`);
  }
  if (options.center && (!options.beta || options.beta.length < channels)) {
    throw new Error(`Batch norm center=true needs ${channels} beta values.`);
  }

  const flatIndex = clampInt(options.flatIndex, 0, total - 1);
  const channel = flatIndex % channels;
  let y: number | null = null;
  let x: number | null = null;
  if (spatial) {
    const position = Math.floor(flatIndex / channels);
    y = Math.floor(position / width);
    x = position % width;
  }

  const value = input.data[flatIndex] ?? 0;
  const statMean = options.mean[channel] ?? 0;
  const statVariance = options.variance[channel] ?? 0;
  const invStd = 1 / Math.sqrt(statVariance + options.epsilon);
  const normalized = (value - statMean) * invStd;
  const gamma = options.scale ? (options.gamma?.[channel] ?? Number.NaN) : 1;
  const beta = options.center ? (options.beta?.[channel] ?? Number.NaN) : 0;
  const computed = gamma * normalized + beta;
  const engine = output.data[flatIndex] ?? Number.NaN;
  const delta = computed - engine;

  let values: Float32Array;
  if (spatial) {
    values = channelValues(input, channel);
  } else {
    values = Float32Array.from([value]);
  }

  return {
    shape: input.shape.slice(),
    spatial,
    channels,
    flatIndex,
    channel,
    y,
    x,
    mode: options.mode,
    source: options.source,
    input: value,
    statMean,
    statVariance,
    epsilon: options.epsilon,
    invStd,
    normalized,
    gamma,
    beta,
    computed,
    engine,
    delta,
    matchesEngine: traceMatches(computed, engine),
    distribution: distributionStats(values),
  };
}

export interface Histogram {
  min: number;
  max: number;
  /** Count per bin, left to right. */
  counts: number[];
  total: number;
}

export function buildHistogram(values: ArrayLike<number>, bins = 12): Histogram {
  const binCount = Math.max(1, Math.round(bins));
  const counts = new Array<number>(binCount).fill(0);
  if (values.length === 0) {
    return { min: Number.NaN, max: Number.NaN, counts, total: 0 };
  }
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < values.length; i++) {
    const value = values[i] ?? 0;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  const span = max - min;
  for (let i = 0; i < values.length; i++) {
    const value = values[i] ?? 0;
    const index = span > 0 ? Math.min(binCount - 1, Math.floor(((value - min) / span) * binCount)) : 0;
    counts[index] = (counts[index] ?? 0) + 1;
  }
  return { min, max, counts, total: values.length };
}

/* -------------------------------------------------------------------------- */
/* Dropout                                                                    */
/* -------------------------------------------------------------------------- */

/** Slice sample 0 out of a full-batch mask captured by the engine. */
export function sampleDropoutMask(detail: DropoutMaskDetail, perSample: number): Float32Array | null {
  if (!detail.mask) {
    return null;
  }
  const length = Math.min(perSample, detail.mask.length);
  return detail.mask.slice(0, length);
}

export interface DropoutTrace {
  shape: number[];
  total: number;
  index: number;
  mode: 'train' | 'eval';
  rate: number;
  keepProb: number;
  scale: number;
  /** True when the mask actually acted on this pass (train and rate > 0). */
  applied: boolean;
  /** Multiplier at the selected element (1 when there is no mask). */
  maskValue: number;
  hasMask: boolean;
  keptCount: number;
  droppedCount: number;
  input: number;
  computed: number;
  engine: number;
  delta: number;
  matchesEngine: boolean;
}

export function buildDropoutTrace(
  input: TensorSnapshot,
  output: TensorSnapshot,
  options: {
    mode: 'train' | 'eval';
    rate: number;
    keepProb: number;
    scale: number;
    applied: boolean;
    /** Per-sample mask multipliers, or null for the identity. */
    mask: Float32Array | null;
    flatIndex: number;
  },
): DropoutTrace {
  if (!sameShape(input.shape, output.shape)) {
    throw new Error(
      `Dropout input shape [${input.shape.join(', ')}] does not match output shape [${output.shape.join(', ')}].`,
    );
  }
  const total = input.data.length;
  if (total < 1 || output.data.length < total) {
    throw new Error('Dropout snapshots are empty or mismatched.');
  }
  if (options.mask && options.mask.length < total) {
    throw new Error(`Dropout mask holds ${options.mask.length} values but the tensor needs ${total}.`);
  }
  const index = clampInt(options.flatIndex, 0, total - 1);
  const inputValue = input.data[index] ?? 0;
  const maskValue = options.mask ? (options.mask[index] ?? 0) : 1;
  const computed = inputValue * maskValue;
  const engine = output.data[index] ?? Number.NaN;
  const delta = computed - engine;
  let droppedCount = 0;
  if (options.mask) {
    for (let i = 0; i < total; i++) {
      if ((options.mask[i] ?? 0) === 0) {
        droppedCount++;
      }
    }
  }
  return {
    shape: input.shape.slice(),
    total,
    index,
    mode: options.mode,
    rate: options.rate,
    keepProb: options.keepProb,
    scale: options.scale,
    applied: options.applied,
    maskValue,
    hasMask: options.mask !== null,
    keptCount: total - droppedCount,
    droppedCount,
    input: inputValue,
    computed,
    engine,
    delta,
    matchesEngine: traceMatches(computed, engine),
  };
}

/* -------------------------------------------------------------------------- */
/* Flatten                                                                    */
/* -------------------------------------------------------------------------- */

export function flattenIndex(y: number, x: number, c: number, width: number, channels: number): number {
  return (y * width + x) * channels + c;
}

export function unflattenIndex(
  flatIndex: number,
  width: number,
  channels: number,
): { y: number; x: number; c: number } {
  const safeChannels = Math.max(1, channels);
  const safeWidth = Math.max(1, width);
  const index = Math.max(0, Math.round(flatIndex));
  const c = index % safeChannels;
  const pixel = Math.floor(index / safeChannels);
  return { y: Math.floor(pixel / safeWidth), x: pixel % safeWidth, c };
}

export interface FlattenTrace {
  height: number;
  width: number;
  channels: number;
  total: number;
  inputShape: number[];
  outputShape: number[];
  flatIndex: number;
  y: number;
  x: number;
  c: number;
  /** Input value at (y, x, c). */
  input: number;
  /** Output value at flat index. */
  engine: number;
  delta: number;
  matchesEngine: boolean;
}

export function buildFlattenTrace(
  input: TensorSnapshot,
  output: TensorSnapshot,
  flatIndex: number,
): FlattenTrace {
  const [height, width, channels] = spatialShape(input, 'Flatten input');
  const total = height * width * channels;
  const [outLength] = vectorShape(output, 'Flatten output');
  if (outLength !== total) {
    throw new Error(`Flatten output length ${outLength} does not match input ${height}×${width}×${channels} = ${total}.`);
  }
  const index = clampInt(flatIndex, 0, total - 1);
  const { y, x, c } = unflattenIndex(index, width, channels);
  const inputValue = input.data[flattenIndex(y, x, c, width, channels)] ?? 0;
  const engine = output.data[index] ?? Number.NaN;
  const delta = inputValue - engine;
  return {
    height,
    width,
    channels,
    total,
    inputShape: input.shape.slice(),
    outputShape: output.shape.slice(),
    flatIndex: index,
    y,
    x,
    c,
    input: inputValue,
    engine,
    delta,
    matchesEngine: traceMatches(inputValue, engine),
  };
}

/* -------------------------------------------------------------------------- */
/* Dense                                                                      */
/* -------------------------------------------------------------------------- */

export interface DenseTraceConfig {
  inFeatures: number;
  units: number;
  useBias: boolean;
}

export function denseWeightAt(
  kernel: ArrayLike<number>,
  units: number,
  term: number,
  unit: number,
): number {
  return kernel[term * units + unit] ?? Number.NaN;
}

export interface DenseTrace {
  inFeatures: number;
  units: number;
  unit: number;
  term: number;
  /** Input value x[term]. */
  x: number;
  /** Weight w[term, unit]. */
  weight: number;
  /** x[term] · w[term, unit]. */
  product: number;
  /** Σ_{i=0..term} x[i]·w[i, unit] (running partial sum through this term). */
  partialSum: number;
  /** Σ_{i=0..inFeatures-1} x[i]·w[i, unit]. */
  totalSum: number;
  bias: number;
  computed: number;
  engine: number;
  delta: number;
  matchesEngine: boolean;
}

export function buildDenseTrace(
  input: TensorSnapshot,
  output: TensorSnapshot,
  kernel: Float32Array | ArrayLike<number>,
  bias: Float32Array | ArrayLike<number> | null,
  config: DenseTraceConfig,
  selection: { unit: number; term: number },
): DenseTrace {
  const [inFeatures] = vectorShape(input, 'Dense input');
  const [units] = vectorShape(output, 'Dense output');
  if (inFeatures !== config.inFeatures || units !== config.units) {
    throw new Error(
      `Dense snapshots are [${inFeatures}] → [${units}] but config expects [${config.inFeatures}] → [${config.units}].`,
    );
  }
  if (kernel.length !== inFeatures * units) {
    throw new Error(
      `Dense kernel holds ${kernel.length} values but [${inFeatures}, ${units}] needs ${inFeatures * units}.`,
    );
  }
  if (config.useBias && (!bias || bias.length < units)) {
    throw new Error(`Dense bias must hold ${units} values, received ${bias ? bias.length : 0}.`);
  }
  const unit = clampInt(selection.unit, 0, units - 1);
  const term = clampInt(selection.term, 0, inFeatures - 1);

  let totalSum = 0;
  let partialSum = 0;
  for (let i = 0; i < inFeatures; i++) {
    const product = (input.data[i] ?? 0) * denseWeightAt(kernel, units, i, unit);
    totalSum += product;
    if (i <= term) {
      partialSum += product;
    }
  }
  const x = input.data[term] ?? 0;
  const weight = denseWeightAt(kernel, units, term, unit);
  const biasValue = config.useBias ? (bias?.[unit] ?? Number.NaN) : 0;
  const computed = totalSum + biasValue;
  const engine = output.data[unit] ?? Number.NaN;
  const delta = computed - engine;
  return {
    inFeatures,
    units,
    unit,
    term,
    x,
    weight,
    product: x * weight,
    partialSum,
    totalSum,
    bias: biasValue,
    computed,
    engine,
    delta,
    matchesEngine: traceMatches(computed, engine),
  };
}

/* -------------------------------------------------------------------------- */
/* Softmax                                                                    */
/* -------------------------------------------------------------------------- */

export interface SoftmaxTrace {
  shape: number[];
  lastDim: number;
  groupCount: number;
  flatIndex: number;
  groupIndex: number;
  classIndex: number;
  /** Logits of the selected softmax vector. */
  logits: Float32Array;
  maxLogit: number;
  /** Stabilized exponentials exp(z − max(z)). */
  exps: Float32Array;
  /** Sum of the stabilized exponentials (the normalization constant). */
  normalizer: number;
  probabilities: Float32Array;
  /** Recomputed probability for the selected class. */
  computed: number;
  engine: number;
  /** Sum of the engine probabilities in this vector (sanity check ≈ 1). */
  engineSum: number;
  delta: number;
  matchesEngine: boolean;
}

export function buildSoftmaxTrace(
  input: TensorSnapshot,
  output: TensorSnapshot,
  flatIndex: number,
): SoftmaxTrace {
  if (!sameShape(input.shape, output.shape)) {
    throw new Error(
      `Softmax input shape [${input.shape.join(', ')}] does not match output shape [${output.shape.join(', ')}].`,
    );
  }
  if (input.shape.length < 1) {
    throw new Error('Softmax trace needs at least one dimension.');
  }
  const total = input.data.length;
  const lastDim = input.shape[input.shape.length - 1] ?? 0;
  if (total < 1 || lastDim < 1 || total % lastDim !== 0 || output.data.length < total) {
    throw new Error('Softmax snapshots are empty or mismatched.');
  }
  const groupCount = total / lastDim;
  const index = clampInt(flatIndex, 0, total - 1);
  const groupIndex = Math.floor(index / lastDim);
  const classIndex = index % lastDim;
  const start = groupIndex * lastDim;

  const logits = new Float32Array(lastDim);
  let maxLogit = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < lastDim; i++) {
    const value = input.data[start + i] ?? 0;
    logits[i] = value;
    if (value > maxLogit) maxLogit = value;
  }
  const exps = new Float32Array(lastDim);
  let normalizer = 0;
  for (let i = 0; i < lastDim; i++) {
    const value = Math.exp((logits[i] ?? 0) - maxLogit);
    exps[i] = value;
    normalizer += value;
  }
  const probabilities = new Float32Array(lastDim);
  let engineSum = 0;
  for (let i = 0; i < lastDim; i++) {
    probabilities[i] = normalizer > 0 ? (exps[i] ?? 0) / normalizer : Number.NaN;
    engineSum += output.data[start + i] ?? 0;
  }
  const computed = probabilities[classIndex] ?? Number.NaN;
  const engine = output.data[index] ?? Number.NaN;
  const delta = computed - engine;
  return {
    shape: input.shape.slice(),
    lastDim,
    groupCount,
    flatIndex: index,
    groupIndex,
    classIndex,
    logits,
    maxLogit,
    exps,
    normalizer,
    probabilities,
    computed,
    engine,
    engineSum,
    delta,
    matchesEngine: traceMatches(computed, engine),
  };
}

export function softmaxGroupLabel(shape: readonly number[], groupIndex: number): string {
  if (shape.length <= 1) {
    return 'vector';
  }
  const lastDim = shape[shape.length - 1] ?? 1;
  const classIndex = groupIndex % lastDim;
  if (shape.length === 3) {
    const width = shape[1] ?? 1;
    const channels = shape[2] ?? 1;
    const pixel = Math.floor(groupIndex / channels);
    const y = Math.floor(pixel / width);
    const x = pixel % width;
    return `position (${y}, ${x}), softmax over ${channels} channels (c ${classIndex})`;
  }
  return `vector ${groupIndex}`;
}
