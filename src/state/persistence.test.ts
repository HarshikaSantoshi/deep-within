import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createStarterProject } from '../lib/starterProject';
import {
  initProjectPersistence,
  loadSavedProject,
  PROJECT_STORAGE_KEY,
  saveProject,
  SAVE_DELAY_MS,
} from './persistence';
import { useProjectStore } from './projectStore';

beforeEach(() => {
  localStorage.clear();
  useProjectStore.setState({
    project: createStarterProject('2026-12-25T00:00:00.000Z'),
    selectedLayerId: 'conv2d-1',
  });
});

afterEach(() => {
  vi.useRealTimers();
});

describe('project persistence helpers', () => {
  it('round-trips a valid project through localStorage', () => {
    const project = useProjectStore.getState().project;
    expect(loadSavedProject()).toBeNull();
    expect(saveProject(project)).toBe(true);
    const loaded = loadSavedProject();
    expect(loaded).toEqual(project);
    expect(localStorage.getItem(PROJECT_STORAGE_KEY)).toContain('Starter CNN');
  });

  it('returns null for corrupt or schema-invalid stored data', () => {
    localStorage.setItem(PROJECT_STORAGE_KEY, '{not json');
    expect(loadSavedProject()).toBeNull();
    localStorage.setItem(PROJECT_STORAGE_KEY, JSON.stringify({ schemaVersion: 99, name: 'x' }));
    expect(loadSavedProject()).toBeNull();
  });
});

describe('initProjectPersistence', () => {
  it('saves the pending personal project even when a guide opens during debounce', () => {
    vi.useFakeTimers();
    const cleanup = initProjectPersistence();
    const store = useProjectStore.getState();
    try {
      store.renameArchitecture('Personal edits');
      useProjectStore.setState({ temporary: true });
      store.renameArchitecture('Temporary lesson');
      vi.advanceTimersByTime(SAVE_DELAY_MS);
      expect(loadSavedProject()?.architecture.name).toBe('Personal edits');
      store.renameArchitecture('Another guide edit');
      cleanup();
      expect(loadSavedProject()?.architecture.name).toBe('Personal edits');
    } finally {
      cleanup();
      useProjectStore.setState({ temporary: false });
    }
  });

  it('restores a saved project into the store on start', () => {
    const saved = createStarterProject('2026-12-20T00:00:00.000Z');
    saved.name = 'Saved Lab';
    saved.architecture.name = 'Saved Lab';
    saved.architecture.layers = saved.architecture.layers.slice(0, 5);
    saveProject(saved);

    const cleanup = initProjectPersistence();
    try {
      const state = useProjectStore.getState();
      expect(state.project.architecture.name).toBe('Saved Lab');
      expect(state.project.architecture.layers).toHaveLength(5);
      expect(state.selectedLayerId).toBe('conv2d-1');
    } finally {
      cleanup();
    }
  });

  it('autosaves edits after the debounce and flushes on cleanup', () => {
    vi.useFakeTimers();
    const cleanup = initProjectPersistence();
    try {
      useProjectStore.getState().renameArchitecture('Autosaved Lab');
      // Not written yet — the debounce is pending.
      expect(loadSavedProject()).toBeNull();

      useProjectStore.getState().renameArchitecture('Autosaved Lab v2');
      vi.advanceTimersByTime(SAVE_DELAY_MS);
      const saved = loadSavedProject();
      expect(saved?.architecture.name).toBe('Autosaved Lab v2');

      useProjectStore.getState().renameArchitecture('Flushed Lab');
      cleanup(); // flushes pending save immediately
      expect(loadSavedProject()?.architecture.name).toBe('Flushed Lab');
    } finally {
      cleanup();
    }
  });
});
