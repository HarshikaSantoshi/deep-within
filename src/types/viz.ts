/**
 * Shared types between the tensor engine and the visualization layer.
 * Visualizations consume immutable snapshots of real tensor data; they never
 * compute or invent scientific values themselves.
 */

/** Row-major copy of a real tensor, extracted from TF.js for display. */
export interface TensorSnapshot {
  layerId: string;
  /** Canonical shape: `[H, W, C]` for spatial tensors, `[features]` for flat. */
  shape: number[];
  /** Row-major values, length = product(shape). */
  data: Float32Array;
  /** Real min/max of `data` (used for honest normalization legends). */
  min: number;
  max: number;
}

/** Real multiplicative mask captured from a train-mode dropout pass. */
export interface DropoutMaskDetail {
  kind: 'dropout';
  mode: 'train' | 'eval';
  /** Configured drop probability. */
  rate: number;
  /** Probability a unit is kept (1 − rate). */
  keepProb: number;
  /** Multiplier applied to kept units: 1 / (1 − rate). */
  scale: number;
  /** False in eval mode or when rate is 0 (identity pass-through). */
  applied: boolean;
  /** Shape of the masked tensor including the batch dimension. */
  shape: number[];
  /** Row-major multipliers (0 or scale), or null when dropout was identity. */
  mask: Float32Array | null;
}

/** Real statistics used by a batch-norm layer during a forward pass. */
export interface BatchNormDetail {
  kind: 'batchNorm';
  mode: 'train' | 'eval';
  source: 'batch' | 'moving';
  /** Axes reduced for batch moments, e.g. [0, 1, 2] for spatial inputs. */
  axes: number[];
  /** Mean per channel used by the normalization. */
  mean: Float32Array;
  /** Variance per channel used by the normalization. */
  variance: Float32Array;
  epsilon: number;
}

/** Diagnostics reported by layer definitions when detail capture is requested. */
export type LayerDetail = DropoutMaskDetail | BatchNormDetail;

/**
 * A display-ready single-channel preview derived from a real feature map.
 * When `sampled` is true, the preview resolution is lower than the source map
 * and the UI must label it as sampled.
 */
export interface FeatureMapPreview {
  layerId: string;
  channel: number;
  width: number;
  height: number;
  /** Row-major display values in [0, 1] (sampled from the real map). */
  values: Float32Array;
  /** Real min/max of the source channel used for normalization. */
  sourceMin: number;
  sourceMax: number;
  sampled: boolean;
}
