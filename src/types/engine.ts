import type { LayerType } from './layers';

/**
 * Shape inference, receptive-field and execution-report types.
 *
 * Canonical conventions (must hold across engine, visualizations and codegen):
 *  - Internal tensor layout is NHWC (channels last), matching TF.js and Keras.
 *  - Spatial shapes are `[height, width, channels]`; flat shapes are `[features]`.
 *  - `same` padding follows TensorFlow/Keras semantics: total padding is split
 *    with the extra row/column at the bottom/right.
 *  - Flatten is row-major over NHWC.
 */

export type TensorShape = number[];
export type SpatialShape = [number, number, number];

export interface ParamCounts {
  trainable: number;
  nonTrainable: number;
}

/**
 * Receptive field of one output position, expressed in input-image pixels.
 *  - `spatial`: `center` is the receptive-field center of output pixel (0, 0);
 *    output pixel (y, x) is centered at `center + (y * jumpY, x * jumpX)`.
 *    `center` may be fractional and can fall outside the image at borders.
 *  - `global`: the value depends on the entire input image (after flatten/dense).
 */
export type ReceptiveFieldInfo =
  | {
      scope: 'spatial';
      size: [number, number];
      jump: [number, number];
      center: [number, number];
    }
  | {
      scope: 'global';
      size: [number, number];
    };

export interface LayerInference {
  layerId: string;
  layerType: LayerType;
  inputShape: TensorShape;
  outputShape: TensorShape;
  params: ParamCounts;
  /** `null` when receptive field could not be computed (earlier error). */
  receptiveField: ReceptiveFieldInfo | null;
}

export type IssueSeverity = 'error' | 'warning';

export interface ShapeIssue {
  /** Stable machine-readable code, e.g. `CONV_CHANNEL_MISMATCH`. */
  code: string;
  severity: IssueSeverity;
  layerId: string | null;
  message: string;
}

export interface ShapeReport {
  ok: boolean;
  /** One entry per successfully inferred layer, in execution order. */
  layers: LayerInference[];
  issues: ShapeIssue[];
  totals: ParamCounts;
  outputShape: TensorShape | null;
}

/** Real measured timing for one layer in a forward pass. */
export interface LayerExecutionInfo {
  layerId: string;
  layerType: LayerType;
  outputShape: TensorShape;
  forwardMs: number;
}

export interface ForwardPassSummary {
  architectureId: string;
  mode: 'train' | 'eval';
  backend: string;
  inputShape: TensorShape;
  outputShape: TensorShape;
  layers: LayerExecutionInfo[];
  totalMs: number;
}

/**
 * Guard rails for browser memory and UI responsiveness. Values are enforced
 * by the runtime (Phase 1) and surfaced in the UI before heavy work starts.
 */
export interface ResourceLimits {
  maxLayers: number;
  maxTotalParams: number;
  maxElementsPerSample: number;
  /** Budget for the largest live activation tensor (elements × batch × 4 bytes). */
  maxActivationBytesPerBatch: number;
  maxBatchSize: number;
  maxInputSide: number;
  maxChannels: number;
  maxFilters: number;
}

export const DEFAULT_RESOURCE_LIMITS: ResourceLimits = {
  maxLayers: 32,
  maxTotalParams: 2_000_000,
  maxElementsPerSample: 4_000_000,
  maxActivationBytesPerBatch: 256 * 1024 * 1024,
  maxBatchSize: 128,
  maxInputSide: 256,
  maxChannels: 256,
  maxFilters: 256,
};
