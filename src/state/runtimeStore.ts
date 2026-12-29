import { create } from 'zustand';
import {
  checkResourceLimits,
  EngineError,
  fingerprintArchitecture,
  inferArchitecture,
  initializeTensorBackend,
  ModelRuntime,
  type BackendInfo,
  type BackendPreference,
} from '../engine';
import type { Architecture, WeightsFile } from '../types';

interface RuntimeState {
  inspection: WeightsFile | null;
  /** Fingerprint of the architecture the runtime (or error) belongs to. */
  fingerprint: string | null;
  runtime: ModelRuntime | null;
  error: EngineError | null;
  backend: BackendInfo | null;
  backendPreference: BackendPreference | null;
  /** Incremented whenever weights are edited in place (manual edit / reinit). */
  weightsEpoch: number;

  initBackend(preference: BackendPreference): Promise<void>;
  sync(architecture: Architecture): void;
  dispose(): void;
  bumpWeights(): void;
}

function toEngineError(error: unknown): EngineError {
  if (error instanceof EngineError) {
    return error;
  }
  return new EngineError('FORWARD_FAILED', error instanceof Error ? error.message : String(error));
}

/**
 * Owns the live ModelRuntime for the Architect workspace. Kept outside React
 * components so every panel (stack, inspector, output) reads the same runtime
 * and the old runtime is disposed whenever the architecture structure changes.
 */
export const useRuntimeStore = create<RuntimeState>((set, get) => ({
  inspection: null,
  fingerprint: null,
  runtime: null,
  error: null,
  backend: null,
  backendPreference: null,
  weightsEpoch: 0,

  async initBackend(preference) {
    const current = get();
    if (current.backendPreference === preference) {
      return; // already initialised (or initialising) for this preference
    }
    if (current.runtime) {
      current.runtime.dispose();
    }
    set({ runtime: null, error: null, fingerprint: null, backendPreference: preference });
    try {
      const info = await initializeTensorBackend(preference);
      set({ backend: info });
    } catch (error) {
      set({
        backend: {
          backend: 'unavailable',
          requested: preference,
          fellBack: true,
          webglRegistered: false,
        },
        error: toEngineError(error),
      });
    }
  },

  sync(architecture) {
    const state = get();
    if (!state.backend) {
      return; // backend not initialised yet; initBackend triggers the next sync
    }
    const fingerprint = fingerprintArchitecture(architecture);
    if (state.inspection && state.inspection.architectureFingerprint !== fingerprint) {
      set({ inspection: null });
    }
    if (state.fingerprint === fingerprint && (state.runtime !== null || state.error !== null)) {
      return;
    }

    if (state.runtime) {
      state.runtime.dispose();
    }

    const report = inferArchitecture(architecture);
    if (!report.ok) {
      const first = report.issues.find((issue) => issue.severity === 'error');
      set({
        fingerprint,
        runtime: null,
        error: new EngineError(
          'INVALID_ARCHITECTURE',
          first ? `Invalid architecture: ${first.message}` : 'Invalid architecture.',
          { issues: report.issues },
        ),
      });
      return;
    }

    const guard = checkResourceLimits(architecture, report, { batchSize: 1, training: false });
    if (!guard.ok) {
      const first = guard.issues.find((issue) => issue.severity === 'error');
      set({
        fingerprint,
        runtime: null,
        error: new EngineError(
          'RESOURCE_LIMIT',
          first ? `Resource limit exceeded: ${first.message}` : 'Resource limit exceeded.',
          { issues: guard.issues },
        ),
      });
      return;
    }

    try {
      const runtime = new ModelRuntime(architecture);
      if (state.inspection?.architectureFingerprint === fingerprint) {
        try {
          runtime.weights.applySnapshot(state.inspection.parameters);
        } catch (error) {
          runtime.dispose();
          throw error;
        }
      }
      set({ fingerprint, runtime, error: null });
    } catch (error) {
      set({ fingerprint, runtime: null, error: toEngineError(error) });
    }
  },

  dispose() {
    const state = get();
    if (state.runtime) {
      if (state.inspection || state.runtime.weights.list().some(w => w.origin !== 'initialized')) {
        set({ inspection: state.runtime.exportWeights() });
      }
      state.runtime.dispose();
    }
    set({ runtime: null, fingerprint: null, error: null });
  },

  bumpWeights() {
    set((state) => ({ weightsEpoch: state.weightsEpoch + 1 }));
  },
}));
