import { beforeEach, describe, expect, it } from 'vitest';
import type { Conv2DConfig, LayerNode } from '../types';
import { createStarterProject } from '../lib/starterProject';
import { useProjectStore } from './projectStore';

function resetStore() {
  const project = createStarterProject('2026-12-25T00:00:00.000Z');
  useProjectStore.setState({ project, selectedLayerId: 'conv2d-1' });
}

function layerIds(): string[] {
  return useProjectStore.getState().project.architecture.layers.map((layer) => layer.id);
}

function layerById(id: string): LayerNode | undefined {
  return useProjectStore.getState().project.architecture.layers.find((layer) => layer.id === id);
}

beforeEach(() => {
  resetStore();
});

describe('layer insertion, removal and duplication', () => {
  it('inserts a new layer right after the selected layer and selects it', () => {
    useProjectStore.getState().selectLayer('relu-1');
    useProjectStore.getState().addLayer('dropout');
    expect(layerIds()).toEqual([
      'input',
      'conv2d-1',
      'relu-1',
      'dropout-1',
      'maxPool2d-1',
      'conv2d-2',
      'relu-2',
      'maxPool2d-2',
      'flatten-1',
      'dense-1',
      'softmax-1',
    ]);
    expect(useProjectStore.getState().selectedLayerId).toBe('dropout-1');
    expect(layerById('dropout-1')?.name).toBe('Dropout 1');
  });

  it('inserts right after the input layer when input is selected and appends when nothing is selected', () => {
    useProjectStore.getState().selectLayer('input');
    useProjectStore.getState().addLayer('batchNorm');
    expect(layerIds()[1]).toBe('batchNorm-1');

    useProjectStore.getState().selectLayer(null);
    useProjectStore.getState().addLayer('softmax');
    const ids = layerIds();
    expect(ids[ids.length - 1]).toBe('softmax-2');
    expect(useProjectStore.getState().selectedLayerId).toBe('softmax-2');
  });

  it('refuses to remove the input layer but removes others and moves the selection', () => {
    useProjectStore.getState().removeLayer('input');
    expect(layerIds()[0]).toBe('input');

    useProjectStore.getState().selectLayer('relu-1');
    useProjectStore.getState().removeLayer('relu-1');
    expect(layerIds()).not.toContain('relu-1');
    expect(useProjectStore.getState().selectedLayerId).toBe('maxPool2d-1');

    // Removing the last layer selects the previous one.
    useProjectStore.getState().selectLayer('softmax-1');
    useProjectStore.getState().removeLayer('softmax-1');
    expect(useProjectStore.getState().selectedLayerId).toBe('dense-1');

    // Removing a non-selected layer keeps the selection.
    useProjectStore.getState().selectLayer('conv2d-1');
    useProjectStore.getState().removeLayer('flatten-1');
    expect(useProjectStore.getState().selectedLayerId).toBe('conv2d-1');
  });

  it('duplicates a layer after itself with a unique id, copy name and deep-cloned config', () => {
    useProjectStore.getState().duplicateLayer('conv2d-1');
    const ids = layerIds();
    // The starter already has conv2d-1 and conv2d-2, so the copy becomes conv2d-3.
    expect(ids.slice(0, 4)).toEqual(['input', 'conv2d-1', 'conv2d-3', 'relu-1']);
    expect(useProjectStore.getState().selectedLayerId).toBe('conv2d-3');
    const original = layerById('conv2d-1');
    const copy = layerById('conv2d-3');
    expect(copy?.name).toBe('Conv2D 1 copy');
    expect(copy?.config).toEqual(original?.config);
    expect(copy?.config).not.toBe(original?.config);

    useProjectStore.getState().duplicateLayer('input');
    expect(layerIds().filter((id) => id === 'input')).toHaveLength(1);
  });
});

describe('reordering', () => {
  it('moves layers up and down within bounds', () => {
    useProjectStore.getState().moveLayer('conv2d-1', 1);
    expect(layerIds().slice(0, 3)).toEqual(['input', 'relu-1', 'conv2d-1']);

    useProjectStore.getState().moveLayer('conv2d-1', -1);
    expect(layerIds().slice(0, 3)).toEqual(['input', 'conv2d-1', 'relu-1']);

    // Cannot move above the pinned input layer.
    useProjectStore.getState().moveLayer('conv2d-1', -1);
    expect(layerIds().slice(0, 2)).toEqual(['input', 'conv2d-1']);

    // Cannot move the last layer further down.
    useProjectStore.getState().moveLayer('softmax-1', 1);
    expect(layerIds()[layerIds().length - 1]).toBe('softmax-1');

    // Input layer never moves.
    useProjectStore.getState().moveLayer('input', 1);
    expect(layerIds()[0]).toBe('input');
  });

  it('reorders via drag semantics (active over target)', () => {
    const before = layerIds();
    useProjectStore.getState().reorderLayers('conv2d-2', 'relu-1');
    const after = layerIds();
    expect(after.indexOf('conv2d-2')).toBe(before.indexOf('relu-1'));
    expect(after).toHaveLength(before.length);
    expect(after[0]).toBe('input');

    // No-ops
    const snapshot = layerIds();
    useProjectStore.getState().reorderLayers('conv2d-2', 'conv2d-2');
    useProjectStore.getState().reorderLayers('input', 'relu-1');
    useProjectStore.getState().reorderLayers('relu-1', 'input');
    useProjectStore.getState().reorderLayers('missing', 'relu-1');
    expect(layerIds()).toEqual(snapshot);
  });
});

describe('configuration, names and seeds', () => {
  it('updates valid layer configuration and rejects invalid values', () => {
    const before = layerById('conv2d-1');
    if (before?.type !== 'conv2d') throw new Error('expected conv');
    const valid: Conv2DConfig = { ...before.config, filters: 12, kernelSize: [5, 5], padding: 'valid' };
    expect(useProjectStore.getState().updateLayerConfig('conv2d-1', valid)).toBe(true);
    const updated = layerById('conv2d-1');
    if (updated?.type !== 'conv2d') throw new Error('expected conv');
    expect(updated.config.filters).toBe(12);
    expect(updated.config.kernelSize).toEqual([5, 5]);
    expect(updated.config.padding).toBe('valid');

    const invalid = { ...updated.config, filters: 0 };
    expect(useProjectStore.getState().updateLayerConfig('conv2d-1', invalid)).toBe(false);
    expect(layerById('conv2d-1')?.config).toEqual(updated.config);
    expect(useProjectStore.getState().updateLayerConfig('missing', valid)).toBe(false);
  });

  it('renames layers and the architecture with trimming and length limits', () => {
    useProjectStore.getState().renameLayer('conv2d-1', '  Edge Detector  ');
    expect(layerById('conv2d-1')?.name).toBe('Edge Detector');
    useProjectStore.getState().renameLayer('conv2d-1', '   ');
    expect(layerById('conv2d-1')?.name).toBe('Edge Detector');
    const longName = 'x'.repeat(120);
    useProjectStore.getState().renameLayer('conv2d-1', longName);
    expect(layerById('conv2d-1')?.name).toHaveLength(80);

    useProjectStore.getState().renameArchitecture('  My Lab  ');
    const state = useProjectStore.getState();
    expect(state.project.architecture.name).toBe('My Lab');
    expect(state.project.name).toBe('My Lab');
    useProjectStore.getState().renameArchitecture('   ');
    expect(useProjectStore.getState().project.architecture.name).toBe('My Lab');
  });

  it('updates the seed only for valid integers in range', () => {
    useProjectStore.getState().setSeed(7);
    expect(useProjectStore.getState().project.architecture.seed).toBe(7);
    useProjectStore.getState().setSeed(-1);
    useProjectStore.getState().setSeed(1.5);
    useProjectStore.getState().setSeed(2_147_483_648);
    expect(useProjectStore.getState().project.architecture.seed).toBe(7);
  });

  it('replaces the architecture and selects its first non-input layer', () => {
    const architecture = useProjectStore.getState().project.architecture;
    const replaced = structuredClone(architecture);
    replaced.name = 'Imported Net';
    replaced.layers = replaced.layers.slice(0, 4);
    useProjectStore.getState().replaceArchitecture(replaced);
    const state = useProjectStore.getState();
    expect(state.project.architecture.name).toBe('Imported Net');
    expect(state.project.name).toBe('Imported Net');
    expect(state.selectedLayerId).toBe('conv2d-1');
  });

  it('resets to the starter project', () => {
    useProjectStore.getState().renameArchitecture('Something else');
    useProjectStore.getState().removeLayer('conv2d-1');
    useProjectStore.getState().resetProject();
    const state = useProjectStore.getState();
    expect(state.project.architecture.name).toBe('Starter CNN');
    expect(state.project.architecture.layers).toHaveLength(10);
    expect(state.selectedLayerId).toBe('conv2d-1');
  });
});

describe('immutability', () => {
  it('never mutates previous architecture objects when editing', () => {
    const before = useProjectStore.getState().project;
    const beforeLayers = before.architecture.layers;
    const beforeFirst = beforeLayers[1];
    useProjectStore.getState().updateLayerConfig('conv2d-1', {
      ...(beforeFirst?.type === 'conv2d' ? beforeFirst.config : {}),
      filters: 20,
    } as Conv2DConfig);
    const after = useProjectStore.getState().project;
    expect(after).not.toBe(before);
    expect(after.architecture.layers).not.toBe(beforeLayers);
    expect(beforeFirst?.type === 'conv2d' && beforeFirst.config.filters).toBe(8);
    expect(after.updatedAt >= before.updatedAt).toBe(true);
  });
});
