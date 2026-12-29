import type { Architecture, ShapeIssue, ShapeReport } from '../types';
import { DEFAULT_RESOURCE_LIMITS, type ResourceLimits } from '../types';

export const BYTES_PER_FLOAT32 = 4;
/** Above this estimated im2col working set, WebGL convolution is flagged as heavy. */
export const IM2COL_WARNING_BYTES = 192 * 1024 * 1024;

export interface ResourceEstimate {
  layerCount: number;
  totalParams: number;
  trainableParams: number;
  nonTrainableParams: number;
  inputSide: number;
  /** Largest per-sample activation element count across all layers. */
  maxElementsPerSample: number;
  maxSpatialChannels: number;
  maxConvFilters: number;
  batchSize: number;
  /** `maxElementsPerSample * batchSize * 4` bytes (one live activation). */
  activationBytesPerBatch: number;
  /** Conservative WebGL im2col working-set estimate for the heaviest Conv2D. */
  im2colBytesPerBatch: number;
  parameterBytes: number;
  /** Worst-case optimizer slot tensors (two extra param-sized tensors, e.g. Adam). */
  optimizerBytes: number;
  /** Heuristic sum of the above working sets (labelled an estimate in the UI). */
  estimatedWorkingBytes: number;
}

export interface ResourceCheckOptions {
  batchSize?: number;
  training?: boolean;
  limits?: ResourceLimits;
}

export interface ResourceCheckResult {
  ok: boolean;
  issues: ShapeIssue[];
  estimate: ResourceEstimate;
}

function formatMiB(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
}

export function estimateResources(
  architecture: Architecture,
  report: ShapeReport,
  options: { batchSize?: number; training?: boolean } = {},
): ResourceEstimate {
  const batchSize = options.batchSize ?? 1;
  if (!Number.isInteger(batchSize) || batchSize < 1) {
    throw new RangeError(`batchSize must be a positive integer, received ${batchSize}.`);
  }

  const inferenceByLayer = new Map(report.layers.map((layer) => [layer.layerId, layer]));
  const inputNode = architecture.layers[0];
  const inputSide =
    inputNode && inputNode.type === 'input'
      ? Math.max(inputNode.config.height, inputNode.config.width)
      : 0;

  let maxElementsPerSample = 0;
  let maxSpatialChannels = 0;
  for (const layer of report.layers) {
    const elements = layer.outputShape.reduce((total, dim) => total * dim, 1);
    if (elements > maxElementsPerSample) {
      maxElementsPerSample = elements;
    }
    if (layer.outputShape.length === 3) {
      const channels = layer.outputShape[2] ?? 0;
      if (channels > maxSpatialChannels) {
        maxSpatialChannels = channels;
      }
    }
  }

  let maxConvFilters = 0;
  let im2colBytesPerBatch = 0;
  for (const node of architecture.layers) {
    if (node.type !== 'conv2d') {
      continue;
    }
    const [kh, kw] = node.config.kernelSize;
    if (node.config.filters > maxConvFilters) {
      maxConvFilters = node.config.filters;
    }
    const inference = inferenceByLayer.get(node.id);
    if (!inference || inference.inputShape.length !== 3 || inference.outputShape.length !== 3) {
      continue;
    }
    const inChannels = inference.inputShape[2] ?? 0;
    const outHeight = inference.outputShape[0] ?? 0;
    const outWidth = inference.outputShape[1] ?? 0;
    const elements = batchSize * outHeight * outWidth * kh * kw * inChannels;
    const bytes = elements * BYTES_PER_FLOAT32;
    if (bytes > im2colBytesPerBatch) {
      im2colBytesPerBatch = bytes;
    }
  }

  const totalParams = report.totals.trainable + report.totals.nonTrainable;
  const activationBytesPerBatch = maxElementsPerSample * batchSize * BYTES_PER_FLOAT32;
  const parameterBytes = totalParams * BYTES_PER_FLOAT32;
  const optimizerBytes = options.training ? totalParams * BYTES_PER_FLOAT32 * 2 : 0;

  return {
    layerCount: architecture.layers.length,
    totalParams,
    trainableParams: report.totals.trainable,
    nonTrainableParams: report.totals.nonTrainable,
    inputSide,
    maxElementsPerSample,
    maxSpatialChannels,
    maxConvFilters,
    batchSize,
    activationBytesPerBatch,
    im2colBytesPerBatch,
    parameterBytes,
    optimizerBytes,
    estimatedWorkingBytes:
      activationBytesPerBatch + im2colBytesPerBatch + parameterBytes + optimizerBytes,
  };
}

/**
 * Check an architecture and batch size against browser resource guard rails.
 * Errors block execution; warnings (e.g. a heavy estimated im2col working set)
 * are advisory. The estimate is heuristic and clearly labelled as such in the
 * UI — only real tensor counts from `tf.memory()` are measurements.
 */
export function checkResourceLimits(
  architecture: Architecture,
  report: ShapeReport,
  options: ResourceCheckOptions = {},
): ResourceCheckResult {
  const limits = options.limits ?? DEFAULT_RESOURCE_LIMITS;
  const batchSize = options.batchSize ?? 1;
  const training = options.training ?? false;
  const estimate = estimateResources(architecture, report, { batchSize, training });
  const issues: ShapeIssue[] = [];

  const pushError = (code: string, message: string, layerId: string | null = null) => {
    issues.push({ code, severity: 'error', layerId, message });
  };

  if (!report.ok) {
    pushError('RESOURCE_INVALID_ARCHITECTURE', 'The architecture has shape errors; resolve them before running.');
  }
  if (estimate.layerCount > limits.maxLayers) {
    pushError(
      'RESOURCE_TOO_MANY_LAYERS',
      `Architecture has ${estimate.layerCount} layers; the limit is ${limits.maxLayers}.`,
    );
  }
  if (estimate.totalParams > limits.maxTotalParams) {
    pushError(
      'RESOURCE_TOO_MANY_PARAMS',
      `Architecture has ${estimate.totalParams.toLocaleString('en-US')} parameters; the limit is ${limits.maxTotalParams.toLocaleString('en-US')}.`,
    );
  }
  if (estimate.inputSide > limits.maxInputSide) {
    const first = architecture.layers[0];
    pushError(
      'RESOURCE_INPUT_TOO_LARGE',
      `Input side ${estimate.inputSide}px exceeds the ${limits.maxInputSide}px limit.`,
      first?.id ?? null,
    );
  }
  if (estimate.maxSpatialChannels > limits.maxChannels) {
    const offender = report.layers.find(
      (layer) => layer.outputShape.length === 3 && (layer.outputShape[2] ?? 0) > limits.maxChannels,
    );
    pushError(
      'RESOURCE_TOO_MANY_CHANNELS',
      `Feature-map channels (${estimate.maxSpatialChannels}) exceed the limit of ${limits.maxChannels}.`,
      offender?.layerId ?? null,
    );
  }
  if (estimate.maxConvFilters > limits.maxFilters) {
    const offender = architecture.layers.find(
      (node) => node.type === 'conv2d' && node.config.filters > limits.maxFilters,
    );
    pushError(
      'RESOURCE_TOO_MANY_FILTERS',
      `Conv2D filters (${estimate.maxConvFilters}) exceed the limit of ${limits.maxFilters}.`,
      offender?.id ?? null,
    );
  }
  if (estimate.maxElementsPerSample > limits.maxElementsPerSample) {
    const offender = report.layers.find(
      (layer) =>
        layer.outputShape.reduce((total, dim) => total * dim, 1) > limits.maxElementsPerSample,
    );
    pushError(
      'RESOURCE_ACTIVATION_TOO_LARGE',
      `A single activation has ${estimate.maxElementsPerSample.toLocaleString('en-US')} values per sample; the limit is ${limits.maxElementsPerSample.toLocaleString('en-US')}.`,
      offender?.layerId ?? null,
    );
  }
  if (batchSize > limits.maxBatchSize) {
    pushError(
      'RESOURCE_BATCH_TOO_LARGE',
      `Batch size ${batchSize} exceeds the limit of ${limits.maxBatchSize}.`,
    );
  }
  if (estimate.activationBytesPerBatch > limits.maxActivationBytesPerBatch) {
    pushError(
      'RESOURCE_ACTIVATION_BUDGET',
      `Estimated activation memory is ${formatMiB(estimate.activationBytesPerBatch)} for batch ${batchSize}, above the ${formatMiB(limits.maxActivationBytesPerBatch)} budget. Reduce the batch size or feature-map size.`,
    );
  }
  if (estimate.im2colBytesPerBatch > IM2COL_WARNING_BYTES) {
    issues.push({
      code: 'RESOURCE_IM2COL_HEAVY',
      severity: 'warning',
      layerId: null,
      message: `Estimated convolution im2col working set is ${formatMiB(estimate.im2colBytesPerBatch)} for batch ${batchSize}. WebGL may materialise this buffer; consider a smaller batch size, kernel, or early feature maps.`,
    });
  }

  return {
    ok: !issues.some((entry) => entry.severity === 'error'),
    issues,
    estimate,
  };
}
