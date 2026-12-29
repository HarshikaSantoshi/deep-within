import type { PaddingMode } from '../../types';

/**
 * Pure JavaScript reference implementations used ONLY by tests to verify the
 * TF.js engine against independent calculations. They intentionally do not
 * import engine math so that padding, ordering and arithmetic are re-derived
 * here. Semantics follow TensorFlow/Keras:
 *  - `same` padding: out = ceil(in / stride), extra padding bottom/right
 *  - average pooling excludes padded cells from the divisor
 *  - flatten is row-major over NHWC
 *  - batch norm uses biased variance
 */

function refAxis(inSize: number, kernel: number, stride: number, padding: PaddingMode) {
  if (padding === 'valid') {
    return { out: Math.floor((inSize - kernel) / stride) + 1, before: 0 };
  }
  const out = Math.ceil(inSize / stride);
  const total = Math.max((out - 1) * stride + kernel - inSize, 0);
  return { out, before: Math.floor(total / 2) };
}

export function conv2dRef(
  input: ArrayLike<number>,
  inShape: readonly [number, number, number, number],
  kernel: ArrayLike4D,
  kernelShape: readonly [number, number, number, number],
  strides: readonly [number, number],
  padding: PaddingMode,
  bias?: ArrayLike<number>,
): { data: Float32Array; shape: [number, number, number, number] } {
  const [n, h, w, c] = inShape;
  const [kh, kw, inC, outC] = kernelShape;
  if (inC !== c) throw new Error('conv2dRef: channel mismatch');
  const ph = refAxis(h, kh, strides[0], padding);
  const pw = refAxis(w, kw, strides[1], padding);
  const out = new Float32Array(n * ph.out * pw.out * outC);
  let o = 0;
  for (let ni = 0; ni < n; ni++) {
    for (let oy = 0; oy < ph.out; oy++) {
      for (let ox = 0; ox < pw.out; ox++) {
        for (let f = 0; f < outC; f++) {
          let sum = bias ? (bias[f] ?? 0) : 0;
          for (let ky = 0; ky < kh; ky++) {
            const iy = oy * strides[0] - ph.before + ky;
            if (iy < 0 || iy >= h) continue;
            for (let kx = 0; kx < kw; kx++) {
              const ix = ox * strides[1] - pw.before + kx;
              if (ix < 0 || ix >= w) continue;
              for (let ci = 0; ci < c; ci++) {
                const xv = input[((ni * h + iy) * w + ix) * c + ci] ?? 0;
                const kv = kernel[((ky * kw + kx) * inC + ci) * outC + f] ?? 0;
                sum += xv * kv;
              }
            }
          }
          out[o++] = sum;
        }
      }
    }
  }
  return { data: out, shape: [n, ph.out, pw.out, outC] };
}

type ArrayLike4D = ArrayLike<number>;

function poolRef(
  input: ArrayLike<number>,
  inShape: readonly [number, number, number, number],
  window: readonly [number, number],
  strides: readonly [number, number],
  padding: PaddingMode,
  kind: 'max' | 'avg',
): { data: Float32Array; shape: [number, number, number, number] } {
  const [n, h, w, c] = inShape;
  const ph = refAxis(h, window[0], strides[0], padding);
  const pw = refAxis(w, window[1], strides[1], padding);
  const out = new Float32Array(n * ph.out * pw.out * c);
  let o = 0;
  for (let ni = 0; ni < n; ni++) {
    for (let oy = 0; oy < ph.out; oy++) {
      for (let ox = 0; ox < pw.out; ox++) {
        for (let ci = 0; ci < c; ci++) {
          let best = Number.NEGATIVE_INFINITY;
          let sum = 0;
          let count = 0;
          for (let ky = 0; ky < window[0]; ky++) {
            const iy = oy * strides[0] - ph.before + ky;
            if (iy < 0 || iy >= h) continue;
            for (let kx = 0; kx < window[1]; kx++) {
              const ix = ox * strides[1] - pw.before + kx;
              if (ix < 0 || ix >= w) continue;
              const value = input[((ni * h + iy) * w + ix) * c + ci] ?? 0;
              if (value > best) best = value;
              sum += value;
              count += 1;
            }
          }
          out[o++] = kind === 'max' ? best : sum / count;
        }
      }
    }
  }
  return { data: out, shape: [n, ph.out, pw.out, c] };
}

export function maxPoolRef(
  input: ArrayLike<number>,
  inShape: readonly [number, number, number, number],
  window: readonly [number, number],
  strides: readonly [number, number],
  padding: PaddingMode,
) {
  return poolRef(input, inShape, window, strides, padding, 'max');
}

export function avgPoolRef(
  input: ArrayLike<number>,
  inShape: readonly [number, number, number, number],
  window: readonly [number, number],
  strides: readonly [number, number],
  padding: PaddingMode,
) {
  return poolRef(input, inShape, window, strides, padding, 'avg');
}

export function flattenRef(
  input: ArrayLike<number>,
  shape: readonly [number, number, number, number],
): { data: Float32Array; shape: [number, number] } {
  const [n, h, w, c] = shape;
  const features = h * w * c;
  return { data: Float32Array.from(input), shape: [n, features] };
}

export function denseRef(
  input: ArrayLike<number>,
  batch: number,
  inFeatures: number,
  kernel: ArrayLike<number>,
  units: number,
  bias?: ArrayLike<number>,
): { data: Float32Array; shape: [number, number] } {
  const out = new Float32Array(batch * units);
  for (let b = 0; b < batch; b++) {
    for (let u = 0; u < units; u++) {
      let sum = bias ? (bias[u] ?? 0) : 0;
      for (let i = 0; i < inFeatures; i++) {
        sum += (input[b * inFeatures + i] ?? 0) * (kernel[i * units + u] ?? 0);
      }
      out[b * units + u] = sum;
    }
  }
  return { data: out, shape: [batch, units] };
}

export function softmaxRef(
  input: ArrayLike<number>,
  batch: number,
  classes: number,
): Float32Array {
  const out = new Float32Array(batch * classes);
  for (let b = 0; b < batch; b++) {
    let max = Number.NEGATIVE_INFINITY;
    for (let c = 0; c < classes; c++) {
      max = Math.max(max, input[b * classes + c] ?? 0);
    }
    let sum = 0;
    for (let c = 0; c < classes; c++) {
      const value = Math.exp((input[b * classes + c] ?? 0) - max);
      out[b * classes + c] = value;
      sum += value;
    }
    for (let c = 0; c < classes; c++) {
      out[b * classes + c] = (out[b * classes + c] ?? 0) / sum;
    }
  }
  return out;
}

export function batchNormTrainRef(
  input: ArrayLike<number>,
  /** Spatial extent [height, width] for 4D inputs, or null for flat [batch, channels] inputs. */
  spatial: readonly [number, number] | null,
  batch: number,
  channels: number,
  epsilon: number,
  gamma?: ArrayLike<number>,
  beta?: ArrayLike<number>,
) {
  const perChannel = spatial ? spatial[0] * spatial[1] : 1;
  const count = batch * perChannel;
  const mean = new Float32Array(channels);
  const variance = new Float32Array(channels);
  for (let c = 0; c < channels; c++) {
    let sum = 0;
    for (let i = 0; i < count; i++) {
      const index = spatial
        ? (Math.floor(i / perChannel) * spatial[0] * spatial[1] + (i % perChannel)) * channels + c
        : i * channels + c;
      sum += input[index] ?? 0;
    }
    const mu = sum / count;
    let sq = 0;
    for (let i = 0; i < count; i++) {
      const index = spatial
        ? (Math.floor(i / perChannel) * spatial[0] * spatial[1] + (i % perChannel)) * channels + c
        : i * channels + c;
      const diff = (input[index] ?? 0) - mu;
      sq += diff * diff;
    }
    mean[c] = mu;
    variance[c] = sq / count;
  }
  const out = new Float32Array(input.length);
  for (let i = 0; i < count; i++) {
    for (let c = 0; c < channels; c++) {
      const index = spatial
        ? (Math.floor(i / perChannel) * spatial[0] * spatial[1] + (i % perChannel)) * channels + c
        : i * channels + c;
      let value = ((input[index] ?? 0) - (mean[c] ?? 0)) / Math.sqrt((variance[c] ?? 0) + epsilon);
      if (gamma) value *= gamma[c] ?? 1;
      if (beta) value += beta[c] ?? 0;
      out[index] = value;
    }
  }
  return { data: out, mean, variance };
}

export function batchNormEvalRef(
  input: ArrayLike<number>,
  channels: number,
  epsilon: number,
  movingMean: ArrayLike<number>,
  movingVariance: ArrayLike<number>,
  gamma?: ArrayLike<number>,
  beta?: ArrayLike<number>,
): Float32Array {
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i++) {
    const c = i % channels;
    let value =
      ((input[i] ?? 0) - (movingMean[c] ?? 0)) / Math.sqrt((movingVariance[c] ?? 0) + epsilon);
    if (gamma) value *= gamma[c] ?? 1;
    if (beta) value += beta[c] ?? 0;
    out[i] = value;
  }
  return out;
}

/** Mean softmax cross-entropy (from logits) and argmax accuracy. */
export function softmaxCrossEntropyRef(
  logits: ArrayLike<number>,
  batch: number,
  classes: number,
  labels: ArrayLike<number>,
): { loss: number; accuracy: number } {
  const probs = softmaxRef(logits, batch, classes);
  let loss = 0;
  let correct = 0;
  for (let b = 0; b < batch; b++) {
    const label = labels[b] ?? 0;
    const p = Math.max(probs[b * classes + label] ?? 0, 1e-12);
    loss += -Math.log(p);
    let best = 0;
    for (let c = 1; c < classes; c++) {
      if ((probs[b * classes + c] ?? 0) > (probs[b * classes + best] ?? 0)) best = c;
    }
    if (best === label) correct += 1;
  }
  return { loss: loss / batch, accuracy: correct / batch };
}
