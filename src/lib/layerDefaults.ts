import type { InputConfig, LayerNode, LayerType } from '../types';
import { LAYER_META } from './layerMeta';

export type AddableLayerType = Exclude<LayerType, 'input'>;

export function createInputLayer(
  height = 32,
  width = 32,
  channels: InputConfig['channels'] = 3,
  id = 'input',
): LayerNode {
  return {
    id,
    type: 'input',
    name: LAYER_META.input.label,
    config: { height, width, channels },
  };
}

/** Unique layer id for a type, e.g. `conv2d-2`. */
export function createUniqueLayerId(type: LayerType, existing: readonly LayerNode[]): string {
  const ids = new Set(existing.map((layer) => layer.id));
  let n = existing.filter((layer) => layer.type === type).length + 1;
  let id = `${type}-${n}`;
  while (ids.has(id)) {
    n += 1;
    id = `${type}-${n}`;
  }
  return id;
}

/** Default configuration for a newly added layer. */
export function createLayerNode(type: AddableLayerType, existing: readonly LayerNode[]): LayerNode {
  const id = createUniqueLayerId(type, existing);
  const count = existing.filter((layer) => layer.type === type).length + 1;
  const name = `${LAYER_META[type].label} ${count}`;

  switch (type) {
    case 'conv2d': {
      const convCount = existing.filter((layer) => layer.type === 'conv2d').length;
      return {
        id,
        type,
        name,
        config: {
          filters: Math.min(8 * (convCount + 1), 64),
          kernelSize: [3, 3],
          strides: [1, 1],
          padding: 'same',
          useBias: true,
          kernelInitializer: 'heNormal',
          biasInitializer: 'zeros',
        },
      };
    }
    case 'relu':
      return { id, type, name, config: {} };
    case 'leakyRelu':
      return { id, type, name, config: { alpha: 0.1 } };
    case 'sigmoid':
      return { id, type, name, config: {} };
    case 'tanh':
      return { id, type, name, config: {} };
    case 'maxPool2d':
    case 'avgPool2d':
      return {
        id,
        type,
        name,
        config: { poolSize: [2, 2], strides: [2, 2], padding: 'valid' },
      };
    case 'batchNorm':
      return {
        id,
        type,
        name,
        config: { momentum: 0.99, epsilon: 0.001, center: true, scale: true },
      };
    case 'dropout':
      return { id, type, name, config: { rate: 0.25 } };
    case 'flatten':
      return { id, type, name, config: {} };
    case 'dense':
      return {
        id,
        type,
        name,
        config: {
          units: 10,
          useBias: true,
          kernelInitializer: 'glorotUniform',
          biasInitializer: 'zeros',
        },
      };
    case 'softmax':
      return { id, type, name, config: {} };
  }
}

/** Where a newly added layer should be inserted: right after the selection. */
export function insertionIndex(layers: readonly LayerNode[], selectedLayerId: string | null): number {
  if (!selectedLayerId) {
    return layers.length;
  }
  const index = layers.findIndex((layer) => layer.id === selectedLayerId);
  if (index < 0) {
    return layers.length;
  }
  return index === 0 ? 1 : index + 1;
}

/** Clone a layer with a fresh id and name (weights are re-seeded from the new id). */
export function duplicateLayerNode(node: LayerNode, existing: readonly LayerNode[]): LayerNode {
  const id = createUniqueLayerId(node.type, existing);
  const baseName = node.name.length > 70 ? node.name.slice(0, 70) : node.name;
  return {
    ...structuredClone(node),
    id,
    name: `${baseName} copy`,
  };
}

export const MAX_LAYERS = 64;
