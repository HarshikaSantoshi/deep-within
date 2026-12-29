import { create } from 'zustand';
import {
  layerNodeSchema,
  type Architecture,
  type LayerConfig,
  type LayerNode,
  type LayerType,
  type Project,
} from '../types';
import {
  createLayerNode,
  duplicateLayerNode,
  insertionIndex,
  MAX_LAYERS,
  type AddableLayerType,
} from '../lib/layerDefaults';
import { createStarterProject } from '../lib/starterProject';

function pickInitialSelection(architecture: Architecture): string | null {
  const firstNonInput = architecture.layers.find((layer) => layer.type !== 'input');
  return firstNonInput?.id ?? architecture.layers[0]?.id ?? null;
}

function withArchitecture(project: Project, mutate: (architecture: Architecture) => Architecture): Project {
  const now = new Date().toISOString();
  const architecture = { ...mutate(project.architecture), updatedAt: now };
  return { ...project, name: architecture.name, architecture, updatedAt: now };
}

export interface ProjectState {
  temporary?: boolean;
  project: Project;
  selectedLayerId: string | null;

  selectLayer(id: string | null): void;
  addLayer(type: AddableLayerType): void;
  removeLayer(id: string): void;
  duplicateLayer(id: string): void;
  moveLayer(id: string, direction: -1 | 1): void;
  reorderLayers(activeId: string, overId: string): void;
  updateLayerConfig(id: string, config: LayerConfig<LayerType>): boolean;
  renameLayer(id: string, name: string): void;
  renameArchitecture(name: string): void;
  setSeed(seed: number): void;
  replaceArchitecture(architecture: Architecture): void;
  resetProject(): void;
}

const starter = createStarterProject();

export const useProjectStore = create<ProjectState>((set, get) => ({
  project: starter,
  selectedLayerId: pickInitialSelection(starter.architecture),

  selectLayer(id) {
    set({ selectedLayerId: id });
  },

  addLayer(type) {
    const { project, selectedLayerId } = get();
    const layers = project.architecture.layers;
    if (layers.length >= MAX_LAYERS) {
      return;
    }
    const node = createLayerNode(type, layers);
    const at = insertionIndex(layers, selectedLayerId);
    const next = [...layers.slice(0, at), node, ...layers.slice(at)];
    set({
      project: withArchitecture(project, (architecture) => ({ ...architecture, layers: next })),
      selectedLayerId: node.id,
    });
  },

  removeLayer(id) {
    const { project, selectedLayerId } = get();
    const layers = project.architecture.layers;
    const index = layers.findIndex((layer) => layer.id === id);
    if (index < 1) {
      return; // not found, or the pinned input layer
    }
    const next = layers.filter((layer) => layer.id !== id);
    let nextSelection = selectedLayerId;
    if (selectedLayerId === id) {
      const candidate = next[Math.min(index, next.length - 1)];
      nextSelection = candidate ? candidate.id : null;
    }
    set({
      project: withArchitecture(project, (architecture) => ({ ...architecture, layers: next })),
      selectedLayerId: nextSelection,
    });
  },

  duplicateLayer(id) {
    const { project } = get();
    const layers = project.architecture.layers;
    const index = layers.findIndex((layer) => layer.id === id);
    if (index < 1 || layers.length >= MAX_LAYERS) {
      return;
    }
    const source = layers[index];
    if (!source) {
      return;
    }
    const copy = duplicateLayerNode(source, layers);
    const next = [...layers.slice(0, index + 1), copy, ...layers.slice(index + 1)];
    set({
      project: withArchitecture(project, (architecture) => ({ ...architecture, layers: next })),
      selectedLayerId: copy.id,
    });
  },

  moveLayer(id, direction) {
    const { project } = get();
    const layers = project.architecture.layers;
    const index = layers.findIndex((layer) => layer.id === id);
    if (index < 1) {
      return;
    }
    const target = index + direction;
    if (target < 1 || target >= layers.length) {
      return;
    }
    const next = layers.slice();
    const a = next[index];
    const b = next[target];
    if (!a || !b) {
      return;
    }
    next[index] = b;
    next[target] = a;
    set({
      project: withArchitecture(project, (architecture) => ({ ...architecture, layers: next })),
    });
  },

  reorderLayers(activeId, overId) {
    if (activeId === overId) {
      return;
    }
    const { project } = get();
    const layers = project.architecture.layers;
    const from = layers.findIndex((layer) => layer.id === activeId);
    const to = layers.findIndex((layer) => layer.id === overId);
    if (from < 1 || to < 1) {
      return; // input layer stays pinned first
    }
    const next = layers.slice();
    const [moved] = next.splice(from, 1);
    if (!moved) {
      return;
    }
    next.splice(to, 0, moved);
    set({
      project: withArchitecture(project, (architecture) => ({ ...architecture, layers: next })),
    });
  },

  updateLayerConfig(id, config) {
    const { project } = get();
    const layers = project.architecture.layers;
    const index = layers.findIndex((layer) => layer.id === id);
    const node = layers[index];
    if (!node) {
      return false;
    }
    const candidate = { ...node, config } as LayerNode;
    if (!layerNodeSchema.safeParse(candidate).success) {
      return false;
    }
    const next = layers.slice();
    next[index] = candidate;
    set({
      project: withArchitecture(project, (architecture) => ({ ...architecture, layers: next })),
    });
    return true;
  },

  renameLayer(id, name) {
    const trimmed = name.trim().slice(0, 80);
    if (!trimmed) {
      return;
    }
    const { project } = get();
    const layers = project.architecture.layers;
    const index = layers.findIndex((layer) => layer.id === id);
    const node = layers[index];
    if (!node || node.name === trimmed) {
      return;
    }
    const next = layers.slice();
    next[index] = { ...node, name: trimmed };
    set({
      project: withArchitecture(project, (architecture) => ({ ...architecture, layers: next })),
    });
  },

  renameArchitecture(name) {
    const trimmed = name.trim().slice(0, 80);
    if (!trimmed) {
      return;
    }
    const { project } = get();
    if (project.architecture.name === trimmed) {
      return;
    }
    set({
      project: withArchitecture(project, (architecture) => ({ ...architecture, name: trimmed })),
    });
  },

  setSeed(seed) {
    if (!Number.isInteger(seed) || seed < 0 || seed > 2_147_483_647) {
      return;
    }
    const { project } = get();
    if (project.architecture.seed === seed) {
      return;
    }
    set({
      project: withArchitecture(project, (architecture) => ({ ...architecture, seed })),
    });
  },

  replaceArchitecture(architecture) {
    const now = new Date().toISOString();
    const nextArchitecture = { ...architecture, updatedAt: now };
    const { project } = get();
    set({
      project: { ...project, name: nextArchitecture.name, architecture: nextArchitecture, updatedAt: now },
      selectedLayerId: pickInitialSelection(nextArchitecture),
    });
  },

  resetProject() {
    const fresh = createStarterProject();
    set({ project: fresh, selectedLayerId: pickInitialSelection(fresh.architecture) });
  },
}));
