import * as tf from '@tensorflow/tfjs';
import { useMemo } from 'react';
import type { ForwardPassSummary, TensorSnapshot } from '../types';
import type { ForwardResult, ModelRuntime } from '../engine';
import { useRuntimeStore } from '../state/runtimeStore';
import type { PreparedInput } from './usePreparedInput';

export interface ExecutionView {
  layerDetails?: ForwardResult['layerDetails'];
  key: string;
  /** Real per-sample snapshots for every layer (including the input). */
  snapshots: ReadonlyMap<string, TensorSnapshot>;
  output: { shape: number[]; data: Float32Array };
  summary: ForwardPassSummary;
}

export interface ExecutionState {
  execution: ExecutionView | null;
  error: string | null;
  pending: boolean;
}

interface Outcome {
  view: ExecutionView | null;
  error: string | null;
  key: string | null;
}

function runForward(
  runtime: ModelRuntime,
  prepared: PreparedInput,
  key: string,
  traceMode?: 'train' | 'eval',
): Outcome {
  let result: ForwardResult | null = null;
  try {
    const [height, width, channels] = runtime.inputShape;
    const input = tf.tensor4d(prepared.tensor, [1, height, width, channels], 'float32');
    try {
      result = runtime.forward(input, {
        mode: traceMode ?? 'eval', capture: 'all', sampleIndex: 0,
        captureDetails: traceMode !== undefined,
        updateMovingStats: false,
        rngSeed: runtime.architecture.seed,
      });
    } finally {
      input.dispose();
    }
    const raw = result.output.dataSync();
    const outputData = raw instanceof Float32Array ? new Float32Array(raw) : Float32Array.from(raw);
    const view: ExecutionView = {
      key,
      snapshots: result.snapshots,
      layerDetails: result.layerDetails,
      output: { shape: result.output.shape.slice(1), data: outputData },
      summary: result.summary,
    };
    return { view, error: null, key };
  } catch (error) {
    return { view: null, error: error instanceof Error ? error.message : String(error), key };
  } finally {
    result?.dispose();
  }
}

/**
 * Runs an eval pass by default or a seeded Microscope preview without updates
 * whenever the runtime, weights or input tensor changes. This is a pure
 * function of (runtime, weights revision, input tensor): TF.js tensors are
 * copied and disposed immediately inside the memo, so only JS snapshots are
 * retained. Re-running on a React re-render is therefore safe and cheap.
 */
export function useArchitectExecution(
  runtime: ModelRuntime | null,
  prepared: PreparedInput | null,
  traceMode?: 'train' | 'eval',
): ExecutionState {
  const weightsEpoch = useRuntimeStore((state) => state.weightsEpoch);
  const key = runtime && prepared ? `${runtime.fingerprint}:${weightsEpoch}:${prepared.key}` : null;

  const outcome = useMemo<Outcome>(() => {
    if (!runtime || !prepared || key === null) {
      return { view: null, error: null, key: null };
    }
    return runForward(runtime, prepared, key, traceMode);
  }, [runtime, prepared, key, traceMode]);

  const matches = key !== null && outcome.key === key;
  return {
    execution: matches ? outcome.view : null,
    error: matches ? outcome.error : null,
    pending: key !== null && !matches,
  };
}
