import type { LayerNode, ReceptiveFieldInfo, TensorShape } from '../types';

export function percent(value: number): string {
  return (100 * value).toFixed(1) + '%';
}

export function formatInt(value: number): string {
  return Math.round(value).toLocaleString('en-US');
}

/** Compact float formatting for weights, probabilities and configuration values. */
export function formatParam(value: number): string {
  if (!Number.isFinite(value)) {
    return String(value);
  }
  const abs = Math.abs(value);
  if (abs !== 0 && abs < 0.0001) {
    return value.toExponential(1);
  }
  const rounded = Number(value.toFixed(4));
  return Object.is(rounded, -0) ? '0' : String(rounded);
}

export function formatShape(shape: readonly number[]): string {
  if (shape.length === 3) {
    return `${shape[0]} × ${shape[1]} × ${shape[2]}`;
  }
  if (shape.length === 1) {
    return formatInt(shape[0] ?? 0);
  }
  return shape.join(' × ');
}

export function formatShapeCompact(shape: readonly number[]): string {
  if (shape.length === 3) {
    return `${shape[0]}×${shape[1]}×${shape[2]}`;
  }
  if (shape.length === 1) {
    return formatInt(shape[0] ?? 0);
  }
  return shape.join('×');
}

function formatCoord(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

export function formatReceptiveField(rf: ReceptiveFieldInfo | null | undefined): string {
  if (!rf) {
    return '—';
  }
  if (rf.scope === 'global') {
    return `Global · full ${rf.size[0]} × ${rf.size[1]} px`;
  }
  const stride = rf.jump[0] === rf.jump[1] ? `${rf.jump[0]}` : `${rf.jump[0]} × ${rf.jump[1]}`;
  return `${rf.size[0]} × ${rf.size[1]} px · jump ${stride} · center (${formatCoord(rf.center[0])}, ${formatCoord(rf.center[1])})`;
}

export function formatReceptiveFieldShort(rf: ReceptiveFieldInfo | null | undefined): string {
  if (!rf) {
    return 'RF —';
  }
  if (rf.scope === 'global') {
    return 'RF global';
  }
  return rf.size[0] === rf.size[1]
    ? `RF ${rf.size[0]}×${rf.size[1]}`
    : `RF ${rf.size[0]}×${rf.size[1]}`;
}

export function formatMs(ms: number): string {
  if (!Number.isFinite(ms)) {
    return '—';
  }
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(2)} s`;
  }
  if (ms >= 100) {
    return `${Math.round(ms)} ms`;
  }
  if (ms >= 10) {
    return `${ms.toFixed(1)} ms`;
  }
  return `${ms.toFixed(2)} ms`;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) {
    return '—';
  }
  if (bytes < 1024) {
    return `${Math.round(bytes)} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(bytes < 10240 ? 1 : 0)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** One-line human summary of a layer's configuration for cards and presets. */
export function layerConfigSummary(node: LayerNode): string {
  switch (node.type) {
    case 'input':
      return `${node.config.height} × ${node.config.width} × ${node.config.channels} image input`;
    case 'conv2d': {
      const config = node.config;
      const stride =
        config.strides[0] === config.strides[1]
          ? `${config.strides[0]}`
          : `${config.strides[0]}×${config.strides[1]}`;
      return `${config.filters} filters · ${config.kernelSize[0]}×${config.kernelSize[1]} · ${config.padding} · stride ${stride}${config.useBias ? '' : ' · no bias'}`;
    }
    case 'relu':
      return 'max(0, x)';
    case 'leakyRelu':
      return `max(αx, x) · α = ${formatParam(node.config.alpha)}`;
    case 'sigmoid':
      return '1 / (1 + e⁻ˣ)';
    case 'tanh':
      return 'tanh(x)';
    case 'maxPool2d':
    case 'avgPool2d': {
      const config = node.config;
      const stride =
        config.strides[0] === config.strides[1]
          ? `${config.strides[0]}`
          : `${config.strides[0]}×${config.strides[1]}`;
      return `${config.poolSize[0]}×${config.poolSize[1]} window · ${config.padding} · stride ${stride}`;
    }
    case 'batchNorm':
      return `momentum ${formatParam(node.config.momentum)} · ε ${node.config.epsilon}`;
    case 'dropout':
      return `rate ${formatParam(node.config.rate)} · training only`;
    case 'flatten':
      return 'NHWC → feature vector';
    case 'dense':
      return `${node.config.units} units${node.config.useBias ? '' : ' · no bias'}`;
    case 'softmax':
      return 'softmax over last axis';
  }
}

export function slugify(name: string): string {
  const slug = name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return slug.length > 0 ? slug : 'architecture';
}

export function totalElements(shape: TensorShape): number {
  return shape.reduce((total, dim) => total * dim, 1);
}
