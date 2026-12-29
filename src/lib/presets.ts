import type { Architecture, LayerNode } from '../types';
import { fingerprintArchitecture } from '../engine/fingerprint';
import { createInputLayer, createLayerNode, type AddableLayerType } from './layerDefaults';
import { createStarterArchitecture } from './starterProject';

export interface ArchitecturePreset {
  id: string;
  name: string;
  description: string;
  build(now?: string): Architecture;
}

function add(
  layers: LayerNode[],
  type: AddableLayerType,
  patch: Record<string, unknown> = {},
): LayerNode {
  const base = createLayerNode(type, layers);
  const node = { ...base, config: { ...base.config, ...patch } } as LayerNode;
  layers.push(node);
  return node;
}

function buildLenet5(now: string): Architecture {
  const layers: LayerNode[] = [createInputLayer(32, 32, 1)];
  add(layers, 'conv2d', {
    filters: 6,
    kernelSize: [5, 5],
    strides: [1, 1],
    padding: 'valid',
    kernelInitializer: 'glorotUniform',
  });
  add(layers, 'tanh');
  add(layers, 'avgPool2d', { poolSize: [2, 2], strides: [2, 2], padding: 'valid' });
  add(layers, 'conv2d', {
    filters: 16,
    kernelSize: [5, 5],
    strides: [1, 1],
    padding: 'valid',
    kernelInitializer: 'glorotUniform',
  });
  add(layers, 'tanh');
  add(layers, 'avgPool2d', { poolSize: [2, 2], strides: [2, 2], padding: 'valid' });
  add(layers, 'flatten');
  add(layers, 'dense', { units: 120, kernelInitializer: 'glorotUniform' });
  add(layers, 'tanh');
  add(layers, 'dense', { units: 84, kernelInitializer: 'glorotUniform' });
  add(layers, 'tanh');
  add(layers, 'dense', { units: 10, kernelInitializer: 'glorotUniform' });
  add(layers, 'softmax');
  return {
    schemaVersion: 1,
    id: 'lenet-5',
    name: 'LeNet-5',
    description:
      'The classic 1998 convolutional architecture for 32 × 32 grayscale inputs: tanh activations, average pooling and fully connected layers (61,706 parameters).',
    seed: 42,
    layers,
    createdAt: now,
    updatedAt: now,
  };
}

function buildDigitMlp(now: string): Architecture {
  const layers: LayerNode[] = [createInputLayer(28, 28, 1)];
  add(layers, 'flatten');
  add(layers, 'dense', { units: 64, kernelInitializer: 'glorotUniform' });
  add(layers, 'relu');
  add(layers, 'dense', { units: 10, kernelInitializer: 'glorotUniform' });
  add(layers, 'softmax');
  return {
    schemaVersion: 1,
    id: 'digit-mlp',
    name: 'Digit MLP',
    description:
      'A two-layer fully connected classifier for 28 × 28 grayscale digits — no convolution, a useful baseline for comparing with CNNs.',
    seed: 42,
    layers,
    createdAt: now,
    updatedAt: now,
  };
}

function buildEdgeLab(now: string): Architecture {
  const layers: LayerNode[] = [createInputLayer(32, 32, 1)];
  add(layers, 'conv2d', { filters: 4, kernelSize: [3, 3], padding: 'same', kernelInitializer: 'heNormal' });
  add(layers, 'relu');
  add(layers, 'conv2d', { filters: 2, kernelSize: [3, 3], padding: 'same', kernelInitializer: 'heNormal' });
  return {
    schemaVersion: 1,
    id: 'edge-lab',
    name: 'Edge Lab',
    description:
      'Two convolutional stages with no classifier head — built for inspecting spatial feature maps and editing kernels by hand.',
    seed: 42,
    layers,
    createdAt: now,
    updatedAt: now,
  };
}

export const ARCHITECTURE_PRESETS: readonly ArchitecturePreset[] = [
  {
    id: 'starter-cnn',
    name: 'Starter CNN',
    description: '32 × 32 RGB input → two convolution blocks → dense classifier (11,642 parameters).',
    build: (now) => createStarterArchitecture(now),
  },
  {
    id: 'lenet-5',
    name: 'LeNet-5',
    description: 'Classic 1998 CNN with tanh and average pooling (61,706 parameters).',
    build: (now = new Date().toISOString()) => buildLenet5(now),
  },
  {
    id: 'digit-mlp',
    name: 'Digit MLP',
    description: '28 × 28 grayscale → flatten → dense 64 → dense 10 (50,890 parameters).',
    build: (now = new Date().toISOString()) => buildDigitMlp(now),
  },
  {
    id: 'edge-lab',
    name: 'Edge Lab',
    description: 'Two editable convolution stages on 32 × 32 grayscale for feature-map study.',
    build: (now = new Date().toISOString()) => buildEdgeLab(now),
  },
];

/** Returns the preset id whose structure matches this architecture, or null. */
export function matchPreset(architecture: Architecture): string | null {
  const fingerprint = fingerprintArchitecture(architecture);
  for (const preset of ARCHITECTURE_PRESETS) {
    if (fingerprintArchitecture(preset.build()) === fingerprint) {
      return preset.id;
    }
  }
  return null;
}
