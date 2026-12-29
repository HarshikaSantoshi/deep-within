import { describe, expect, it } from 'vitest';
import { architectureSchema, type LayerNode } from '../types';
import { inferArchitecture, LAYER_DEFINITIONS } from '../engine';
import {
  createInputLayer,
  createLayerNode,
  createUniqueLayerId,
  duplicateLayerNode,
  insertionIndex,
  type AddableLayerType,
} from './layerDefaults';
import { ARCHITECTURE_PRESETS, matchPreset } from './presets';
import { createStarterArchitecture } from './starterProject';
import { categoryClass, LAYER_META, PALETTE_GROUPS } from './layerMeta';

const ADDABLE: AddableLayerType[] = [
  'conv2d',
  'relu',
  'leakyRelu',
  'sigmoid',
  'tanh',
  'maxPool2d',
  'avgPool2d',
  'batchNorm',
  'dropout',
  'flatten',
  'dense',
  'softmax',
];

describe('layer metadata', () => {
  it('keeps UI labels in sync with the engine registry', () => {
    for (const type of Object.keys(LAYER_DEFINITIONS) as Array<keyof typeof LAYER_DEFINITIONS>) {
      expect(LAYER_META[type].label, type).toBe(LAYER_DEFINITIONS[type].label);
    }
  });

  it('lists every addable layer exactly once in the palette', () => {
    const listed = PALETTE_GROUPS.flatMap((group) => group.types);
    expect([...listed].sort()).toEqual([...ADDABLE].sort());
    expect(new Set(listed).size).toBe(listed.length);
  });

  it('maps every category to a CSS class', () => {
    for (const type of Object.keys(LAYER_META) as Array<keyof typeof LAYER_META>) {
      expect(categoryClass(type)).toMatch(/^cat-/);
    }
  });
});

describe('createLayerNode defaults', () => {
  it('creates valid default nodes for every addable layer type', () => {
    for (const type of ADDABLE) {
      const node = createLayerNode(type, []);
      expect(node.type).toBe(type);
      expect(node.id).toMatch(/^[a-z0-9-]+$/i);
      const parsed = architectureSchema.safeParse({
        schemaVersion: 1,
        id: 'test',
        name: 'Test',
        seed: 1,
        layers: [createInputLayer(8, 8, 1), node],
        createdAt: '2026-12-25T00:00:00.000Z',
        updatedAt: '2026-12-25T00:00:00.000Z',
      });
      expect(parsed.success, type).toBe(true);
    }
  });

  it('picks sensible convolutional defaults that scale with the network', () => {
    const first = createLayerNode('conv2d', [createInputLayer(32, 32, 3)]);
    expect(first.id).toBe('conv2d-1');
    expect(first.name).toBe('Conv2D 1');
    if (first.type === 'conv2d') {
      expect(first.config).toMatchObject({
        filters: 8,
        kernelSize: [3, 3],
        strides: [1, 1],
        padding: 'same',
        useBias: true,
        kernelInitializer: 'heNormal',
      });
    }
    const second = createLayerNode('conv2d', [createInputLayer(32, 32, 3), first]);
    expect(second.id).toBe('conv2d-2');
    expect(second.name).toBe('Conv2D 2');
    if (second.type === 'conv2d') {
      expect(second.config.filters).toBe(16);
    }
  });

  it('generates unique ids even when existing layers use custom ids', () => {
    const existing: LayerNode[] = [
      createInputLayer(8, 8, 1),
      { ...createLayerNode('relu', []), id: 'relu-1' },
      { ...createLayerNode('relu', []), id: 'relu-2' },
    ];
    expect(createUniqueLayerId('relu', existing)).toBe('relu-3');
    const next = createLayerNode('relu', existing);
    expect(next.id).toBe('relu-3');
    expect(next.name).toBe('ReLU 3');
  });
});

describe('insertionIndex', () => {
  const layers = [createInputLayer(8, 8, 1), createLayerNode('conv2d', []), createLayerNode('relu', [])];

  it('inserts after the selection, right after input, or at the end', () => {
    expect(insertionIndex(layers, layers[0]!.id)).toBe(1);
    expect(insertionIndex(layers, layers[1]!.id)).toBe(2);
    expect(insertionIndex(layers, layers[2]!.id)).toBe(3);
    expect(insertionIndex(layers, null)).toBe(3);
    expect(insertionIndex(layers, 'missing')).toBe(3);
  });
});

describe('duplicateLayerNode', () => {
  it('clones the config deeply with a fresh id and a copy name', () => {
    const conv = createLayerNode('conv2d', [createInputLayer(8, 8, 1)]);
    if (conv.type !== 'conv2d') throw new Error('expected conv');
    conv.config.filters = 12;
    const copy = duplicateLayerNode(conv, [createInputLayer(8, 8, 1), conv]);
    expect(copy.id).not.toBe(conv.id);
    expect(copy.id).toBe('conv2d-2');
    expect(copy.name).toBe('Conv2D 1 copy');
    expect(copy.config).toEqual(conv.config);
    expect(copy.config).not.toBe(conv.config);
    if (copy.type === 'conv2d' && conv.type === 'conv2d') {
      copy.config.filters = 99;
      expect(conv.config.filters).toBe(12);
    }
  });
});

describe('starter architecture and presets', () => {
  it('builds a schema-valid, runnable Starter CNN with 11,642 parameters', () => {
    const architecture = createStarterArchitecture();
    expect(architectureSchema.safeParse(architecture).success).toBe(true);
    const report = inferArchitecture(architecture);
    expect(report.ok).toBe(true);
    expect(report.issues).toEqual([]);
    expect(report.totals).toEqual({ trainable: 11_642, nonTrainable: 0 });
    expect(architecture.layers.map((layer) => layer.type)).toEqual([
      'input',
      'conv2d',
      'relu',
      'maxPool2d',
      'conv2d',
      'relu',
      'maxPool2d',
      'flatten',
      'dense',
      'softmax',
    ]);
    expect(architecture.layers[0]).toMatchObject({ id: 'input', config: { height: 32, width: 32, channels: 3 } });
  });

  it('keeps the starter fingerprint stable across timestamps', () => {
    const a = createStarterArchitecture('2026-01-01T00:00:00.000Z');
    const b = createStarterArchitecture('2026-12-25T00:00:00.000Z');
    expect(matchPreset(a)).toBe('starter-cnn');
    expect(matchPreset(b)).toBe('starter-cnn');
  });

  it('provides valid, runnable presets with the documented parameter counts', () => {
    const expected: Record<string, number> = {
      'starter-cnn': 11_642,
      'lenet-5': 61_706,
      'digit-mlp': 50_890,
      'edge-lab': 114,
    };
    for (const preset of ARCHITECTURE_PRESETS) {
      const architecture = preset.build();
      expect(architectureSchema.safeParse(architecture).success, preset.id).toBe(true);
      const report = inferArchitecture(architecture);
      expect(report.ok, `${preset.id} valid`).toBe(true);
      expect(report.totals.trainable, preset.id).toBe(expected[preset.id]);
      expect(matchPreset(architecture), preset.id).toBe(preset.id);
    }
  });

  it('reports custom architectures as not matching a preset', () => {
    const architecture = createStarterArchitecture();
    const edited = structuredClone(architecture);
    const conv = edited.layers[1];
    if (conv?.type === 'conv2d') {
      conv.config.filters = 6;
    }
    expect(matchPreset(edited)).toBeNull();
    expect(matchPreset({ ...architecture, seed: 7 })).toBeNull();
  });

  it('LeNet-5 preset uses the classic tanh + average pooling structure', () => {
    const lenet = ARCHITECTURE_PRESETS.find((preset) => preset.id === 'lenet-5')?.build();
    expect(lenet).toBeDefined();
    if (!lenet) return;
    const types = lenet.layers.map((layer) => layer.type);
    // Classic LeNet squashes after C1, C3, C5 and F6.
    expect(types.filter((type) => type === 'tanh')).toHaveLength(4);
    expect(types.filter((type) => type === 'avgPool2d')).toHaveLength(2);
    expect(types[types.length - 1]).toBe('softmax');
    expect(lenet.layers[0]).toMatchObject({ type: 'input', config: { height: 32, width: 32, channels: 1 } });
  });
});
