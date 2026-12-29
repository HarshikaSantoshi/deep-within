import { projectSchema, type Project } from '../types';
import { useProjectStore } from './projectStore';

export const PROJECT_STORAGE_KEY = 'deep-within.project.v1';
export const SAVE_DELAY_MS = 250;

/** Load and validate the locally persisted project (returns null when absent/invalid). */
export function loadSavedProject(): Project | null {
  try {
    const raw = localStorage.getItem(PROJECT_STORAGE_KEY);
    if (!raw) {
      return null;
    }
    const parsed = projectSchema.safeParse(JSON.parse(raw) as unknown);
    return parsed.success ? parsed.data : null;
  } catch {
    return null;
  }
}

export function saveProject(project: Project): boolean {
  try {
    localStorage.setItem(PROJECT_STORAGE_KEY, JSON.stringify(project));
    return true;
  } catch {
    return false;
  }
}

function pickSelection(project: Project): string | null {
  const firstNonInput = project.architecture.layers.find((layer) => layer.type !== 'input');
  return firstNonInput?.id ?? project.architecture.layers[0]?.id ?? null;
}

/**
 * Restore a saved project into the store (if valid) and autosave subsequent
 * changes with a short debounce. Returns a cleanup function that flushes any
 * pending save.
 */
export function initProjectPersistence(): () => void {
  const saved = loadSavedProject();
  if (saved) {
    useProjectStore.setState({ project: saved, selectedLayerId: pickSelection(saved) });
  }

  let timer: ReturnType<typeof setTimeout> | null = null;
  let pending = useProjectStore.getState().project;
  const unsubscribe = useProjectStore.subscribe((state, previous) => {
    if (state.temporary || state.project === previous.project) {
      return;
    }
    if (timer !== null) {
      clearTimeout(timer);
    }
    pending = state.project;
    timer = setTimeout(() => {
      timer = null;
      saveProject(pending);
    }, SAVE_DELAY_MS);
  });

  return () => {
    unsubscribe();
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
      saveProject(pending);
    }
  };
}
