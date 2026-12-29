import * as tf from '@tensorflow/tfjs';
import type {
  Architecture,
  BatchNormConfig,
  KernelInitializer,
  LayerNode,
  PaddingMode,
} from '../types';
import { ARCHITECTURE_SCHEMA_VERSION } from '../types';

const NOW = '2026-12-25T12:00:00.000Z';

export async function ensureCpuBackend(): Promise<void> {
  await tf.setBackend('cpu');
  await tf.ready();
}

export function pair(value: number | readonly [number, number]): [number, number] {
  return typeof value === 'number' ? [value, value] : [value[0], value[1]];
}

export function inputNode(
  height: number,
  width: number,
  channels: 1 | 3 = 1,
  id = 'input',
): LayerNode {
  return { id, type: 'input', name: 'Input', config: { height, width, channels } };
}

export function convNode(
  id: string,
  filters: number,
  kernelSize: number | readonly [number, number] = 3,
  strides: number | readonly [number, number] = 1,
  padding: PaddingMode = 'valid',
  useBias = true,
  kernelInitializer: KernelInitializer = 'glorotUniform',
): LayerNode {
  return {
    id,
    type: 'conv2d',
    name: `Conv ${id}`,
    config: {
      filters,
      kernelSize: pair(kernelSize),
      strides: pair(strides),
      padding,
      useBias,
      kernelInitializer,
      biasInitializer: 'zeros',
    },
  };
}

export function maxPoolNode(
  id: string,
  poolSize: number | readonly [number, number] = 2,
  strides: number | readonly [number, number] = 2,
  padding: PaddingMode = 'valid',
): LayerNode {
  return {
    id,
    type: 'maxPool2d',
    name: `Max Pool ${id}`,
    config: { poolSize: pair(poolSize), strides: pair(strides), padding },
  };
}

export function avgPoolNode(
  id: string,
  poolSize: number | readonly [number, number] = 2,
  strides: number | readonly [number, number] = 2,
  padding: PaddingMode = 'valid',
): LayerNode {
  return {
    id,
    type: 'avgPool2d',
    name: `Avg Pool ${id}`,
    config: { poolSize: pair(poolSize), strides: pair(strides), padding },
  };
}

export function bnNode(id: string, config: Partial<BatchNormConfig> = {}): LayerNode {
  return {
    id,
    type: 'batchNorm',
    name: `Batch Norm ${id}`,
    config: {
      momentum: config.momentum ?? 0.9,
      epsilon: config.epsilon ?? 1e-3,
      center: config.center ?? true,
      scale: config.scale ?? true,
    },
  };
}

export function dropoutNode(id: string, rate: number): LayerNode {
  return { id, type: 'dropout', name: `Dropout ${id}`, config: { rate } };
}

export function denseNode(
  id: string,
  units: number,
  useBias = true,
  kernelInitializer: KernelInitializer = 'glorotUniform',
): LayerNode {
  return {
    id,
    type: 'dense',
    name: `Dense ${id}`,
    config: { units, useBias, kernelInitializer, biasInitializer: 'zeros' },
  };
}

export function activationNode(
  type: 'relu' | 'leakyRelu' | 'sigmoid' | 'tanh',
  id: string = type,
  alpha = 0.2,
): LayerNode {
  return {
    id,
    type,
    name: type,
    config: type === 'leakyRelu' ? { alpha } : {},
  } as LayerNode;
}

export function flattenNode(id = 'flatten'): LayerNode {
  return { id, type: 'flatten', name: 'Flatten', config: {} };
}

export function softmaxNode(id = 'softmax'): LayerNode {
  return { id, type: 'softmax', name: 'Softmax', config: {} };
}

export function makeArchitecture(
  layers: LayerNode[],
  options: { seed?: number; id?: string; name?: string } = {},
): Architecture {
  return {
    schemaVersion: ARCHITECTURE_SCHEMA_VERSION,
    id: options.id ?? 'test-net',
    name: options.name ?? 'Test Net',
    seed: options.seed ?? 1234,
    layers,
    createdAt: NOW,
    updatedAt: NOW,
  };
}
