import type { PaddingMode, TensorSnapshot } from '../../types';
import { computeSpatialPadding, type SpatialPadding2D } from '../../engine/padding';

/**
 * Pure Conv2D trace arithmetic for the Microscope workspace.
 *
 * Every number produced here is derived from real tensor data captured during
 * a forward pass (input activations, output activations, kernel and bias
 * values). The module never invents values: `buildConv2DTrace` re-derives the
 * selected output pixel from the patch, the kernel and the bias, and reports
 * the delta against the engine's own output so the UI can show both.
 *
 * Conventions (see HANDOFF.md §5.1):
 *  - input  `[H, W, C]`, output `[outH, outW, F]`, kernel `[kh, kw, C, F]`,
 *    bias `[F]` — all row-major, NHWC.
 *  - padding follows `padding.ts` (TensorFlow `same` semantics).
 */

export interface Conv2DTraceConfig {
  readonly kernelSize: readonly [number, number];
  readonly strides: readonly [number, number];
  readonly padding: PaddingMode;
  readonly filters: number;
  readonly useBias: boolean;
}

export interface Conv2DSelection {
  /** Selected output row. */
  outY: number;
  /** Selected output column. */
  outX: number;
  /** Input channel of the conv's input shown in the patch/kernel/products grids. */
  channel: number;
  /** Output filter shown in the output map and summation. */
  filter: number;
}

export interface ConvTraceDims {
  outHeight: number;
  outWidth: number;
  inChannels: number;
  filters: number;
}

export interface ConvPatchCell {
  ky: number;
  kx: number;
  /** Patch value for the selected input channel (always 0 in padding cells). */
  value: number;
  /** True when the window hangs off the input tensor (zero padding). */
  isPadding: boolean;
  /** Coordinates in the unpadded input tensor, `null` for padding cells. */
  inputY: number | null;
  inputX: number | null;
  /** Coordinates in the zero-padded input tensor (always ≥ 0). */
  paddedY: number;
  paddedX: number;
  /** Kernel weight `w[ky, kx, channel, filter]`. */
  weight: number;
  /** `value × weight`. */
  product: number;
}

export interface Conv2DTrace {
  padding: SpatialPadding2D;
  outHeight: number;
  outWidth: number;
  inChannels: number;
  filters: number;
  kernelHeight: number;
  kernelWidth: number;
  /** Selection after clamping to the real tensor dimensions. */
  selection: Conv2DSelection;
  /** `kh × kw` patch cells, row-major, for the selected channel/filter. */
  patch: ConvPatchCell[];
  /** Σ(patch × kernel) per input channel for the selected output pixel. */
  channelSums: number[];
  /** Σ over every input channel (all `kh × kw × C` products). */
  totalSum: number;
  /** Bias of the selected filter, or 0 when the layer has no bias. */
  bias: number;
  /** `totalSum + bias` — the value the trace computes. */
  computed: number;
  /** The engine's own output activation at this position. */
  engine: number;
  /** `computed − engine`. */
  delta: number;
  /** True when `computed` agrees with the engine within tolerance. */
  matchesEngine: boolean;
  /** Window origin in the unpadded input tensor (may be negative at borders). */
  windowOrigin: { y: number; x: number };
  /** Number of products that make up `totalSum`. */
  termCount: number;
}

function spatialShape(snapshot: TensorSnapshot, label: string): [number, number, number] {
  if (snapshot.shape.length !== 3) {
    throw new Error(`${label} must be a spatial [H, W, C] tensor, received [${snapshot.shape.join(', ')}].`);
  }
  const height = snapshot.shape[0] ?? 0;
  const width = snapshot.shape[1] ?? 0;
  const channels = snapshot.shape[2] ?? 0;
  if (height < 1 || width < 1 || channels < 1) {
    throw new Error(`${label} has an empty shape [${snapshot.shape.join(', ')}].`);
  }
  if (snapshot.data.length < height * width * channels) {
    throw new Error(`${label} holds ${snapshot.data.length} values but its shape needs ${height * width * channels}.`);
  }
  return [height, width, channels];
}

function clampInt(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.min(max, Math.max(min, Math.round(value)));
}

/** Clamp a selection into the real bounds of the trace tensors. */
export function clampSelection(selection: Conv2DSelection, dims: ConvTraceDims): Conv2DSelection {
  return {
    outY: clampInt(selection.outY, 0, Math.max(0, dims.outHeight - 1)),
    outX: clampInt(selection.outX, 0, Math.max(0, dims.outWidth - 1)),
    channel: clampInt(selection.channel, 0, Math.max(0, dims.inChannels - 1)),
    filter: clampInt(selection.filter, 0, Math.max(0, dims.filters - 1)),
  };
}

/** Extract one channel of a spatial snapshot as a row-major `H × W` array. */
export function channelValues(snapshot: TensorSnapshot, channel: number): Float32Array {
  const [height, width, channels] = spatialShape(snapshot, 'Channel source');
  const c = clampInt(channel, 0, channels - 1);
  const out = new Float32Array(height * width);
  for (let i = 0; i < height * width; i++) {
    out[i] = snapshot.data[i * channels + c] ?? 0;
  }
  return out;
}

/** Real min/max of a value array (for honest colour legends). */
export function valueRange(values: ArrayLike<number>): { min: number; max: number } {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < values.length; i++) {
    const value = values[i] ?? 0;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  if (values.length === 0) {
    return { min: 0, max: 0 };
  }
  return { min, max };
}

/**
 * Window origin for an output position, in **input-tensor coordinates**
 * (negative when the window starts inside the padding).
 */
export function patchOrigin(
  outY: number,
  outX: number,
  padding: SpatialPadding2D,
  strides: readonly [number, number],
): { windowY: number; windowX: number } {
  return {
    windowY: outY * strides[0] - padding.padTop,
    windowX: outX * strides[1] - padding.padLeft,
  };
}

/** Row-major step index of an output position (playback ordering). */
export function positionToStep(outY: number, outX: number, outWidth: number): number {
  return outY * outWidth + outX;
}

/** Inverse of {@link positionToStep}. */
export function stepToPosition(step: number, outWidth: number): { outY: number; outX: number } {
  const width = Math.max(1, outWidth);
  const total = Math.max(0, Math.round(step));
  return { outY: Math.floor(total / width), outX: total % width };
}

/**
 * Map a click on the conv's input tensor back to the output position whose
 * window covers that pixel. When several windows cover it (stride < kernel)
 * the one whose centre is closest wins; when none covers it (stride > kernel
 * gaps, borders) the nearest window centre is used.
 */
export function resolveOutputPosition(
  inputY: number,
  inputX: number,
  padding: SpatialPadding2D,
  kernelSize: readonly [number, number],
  strides: readonly [number, number],
  outHeight: number,
  outWidth: number,
): { outY: number; outX: number } {
  const [kh, kw] = kernelSize;
  const [sh, sw] = strides;

  const resolveAxis = (inputPos: number, padBefore: number, kernel: number, stride: number, outSize: number): number => {
    const maxStart = Math.floor((inputPos + padBefore) / stride);
    const minStart = Math.floor((inputPos + padBefore - kernel) / stride) + 1;
    const lo = Math.max(0, minStart);
    const hi = Math.min(outSize - 1, maxStart);
    if (lo <= hi) {
      let best = lo;
      let bestDistance = Number.POSITIVE_INFINITY;
      for (let candidate = lo; candidate <= hi; candidate++) {
        const centre = candidate * stride - padBefore + (kernel - 1) / 2;
        const distance = Math.abs(centre - inputPos);
        if (distance < bestDistance) {
          bestDistance = distance;
          best = candidate;
        }
      }
      return best;
    }
    // No window covers this pixel (valid-padding tail or stride > kernel).
    const centre = (inputPos + padBefore - (kernel - 1) / 2) / stride;
    return clampInt(Math.round(centre), 0, Math.max(0, outSize - 1));
  };

  return {
    outY: resolveAxis(inputY, padding.padTop, kh, sh, outHeight),
    outX: resolveAxis(inputX, padding.padLeft, kw, sw, outWidth),
  };
}

/**
 * Build the full arithmetic trace for one output pixel of a Conv2D layer.
 * Throws when the snapshots, kernel and bias do not match the layer config —
 * callers should treat that as "no trace" rather than guessing.
 */
export function buildConv2DTrace(
  input: TensorSnapshot,
  output: TensorSnapshot,
  kernel: Float32Array,
  bias: Float32Array | null,
  config: Conv2DTraceConfig,
  selection: Conv2DSelection,
): Conv2DTrace {
  const [inHeight, inWidth, inChannels] = spatialShape(input, 'Conv input');
  const [outHeight, outWidth, filters] = spatialShape(output, 'Conv output');
  const [kh, kw] = config.kernelSize;
  const [sh, sw] = config.strides;

  if (filters !== config.filters) {
    throw new Error(`Conv output has ${filters} channels but the layer config declares ${config.filters} filters.`);
  }
  if (inChannels < 1 || kh < 1 || kw < 1 || sh < 1 || sw < 1) {
    throw new Error('Conv trace received an empty kernel, stride or channel dimension.');
  }

  const padding = computeSpatialPadding([inHeight, inWidth], [kh, kw], [sh, sw], config.padding);
  if (padding.outHeight !== outHeight || padding.outWidth !== outWidth) {
    throw new Error(
      `Conv output shape ${outHeight}×${outWidth} does not match the padding math (${padding.outHeight}×${padding.outWidth}).`,
    );
  }

  const kernelLength = kh * kw * inChannels * filters;
  if (kernel.length !== kernelLength) {
    throw new Error(`Conv kernel holds ${kernel.length} values but [${kh}, ${kw}, ${inChannels}, ${filters}] needs ${kernelLength}.`);
  }
  if (config.useBias) {
    if (!bias || bias.length !== filters) {
      throw new Error(`Conv bias must hold ${filters} values, received ${bias ? bias.length : 0}.`);
    }
  }

  const clamped = clampSelection(selection, { outHeight, outWidth, inChannels, filters });
  const { outY, outX, channel, filter } = clamped;
  const { windowY, windowX } = patchOrigin(outY, outX, padding, [sh, sw]);

  const patch: ConvPatchCell[] = [];
  for (let ky = 0; ky < kh; ky++) {
    for (let kx = 0; kx < kw; kx++) {
      const inputRow = windowY + ky;
      const inputCol = windowX + kx;
      const isPadding =
        inputRow < 0 || inputRow >= inHeight || inputCol < 0 || inputCol >= inWidth;
      const value = isPadding
        ? 0
        : (input.data[(inputRow * inWidth + inputCol) * inChannels + channel] ?? 0);
      const weight =
        kernel[((ky * kw + kx) * inChannels + channel) * filters + filter] ?? 0;
      patch.push({
        ky,
        kx,
        value,
        isPadding,
        inputY: isPadding ? null : inputRow,
        inputX: isPadding ? null : inputCol,
        paddedY: inputRow + padding.padTop,
        paddedX: inputCol + padding.padLeft,
        weight,
        product: value * weight,
      });
    }
  }

  const channelSums = new Array<number>(inChannels).fill(0);
  for (let c = 0; c < inChannels; c++) {
    let sum = 0;
    for (let ky = 0; ky < kh; ky++) {
      for (let kx = 0; kx < kw; kx++) {
        const inputRow = windowY + ky;
        const inputCol = windowX + kx;
        const inBounds =
          inputRow >= 0 && inputRow < inHeight && inputCol >= 0 && inputCol < inWidth;
        const value = inBounds
          ? (input.data[(inputRow * inWidth + inputCol) * inChannels + c] ?? 0)
          : 0;
        const weight = kernel[((ky * kw + kx) * inChannels + c) * filters + filter] ?? 0;
        sum += value * weight;
      }
    }
    channelSums[c] = sum;
  }

  let totalSum = 0;
  for (const sum of channelSums) {
    totalSum += sum;
  }
  const biasValue = config.useBias ? (bias?.[filter] ?? 0) : 0;
  const computed = totalSum + biasValue;
  const engine = output.data[(outY * outWidth + outX) * filters + filter] ?? Number.NaN;
  const delta = computed - engine;
  // Tolerance covers float32 accumulation inside tf.conv2d vs a float64 sum in
  // JS (see HANDOFF tolerances: CPU reference ≤ 1e-3).
  const tolerance = 1e-3 + 1e-3 * Math.abs(engine);
  const matchesEngine = Number.isFinite(engine) && Math.abs(delta) <= tolerance;

  return {
    padding,
    outHeight,
    outWidth,
    inChannels,
    filters,
    kernelHeight: kh,
    kernelWidth: kw,
    selection: clamped,
    patch,
    channelSums,
    totalSum,
    bias: biasValue,
    computed,
    engine,
    delta,
    matchesEngine,
    windowOrigin: { y: windowY, x: windowX },
    termCount: kh * kw * inChannels,
  };
}
