import * as tf from '@tensorflow/tfjs';

/**
 * TensorFlow.js backend selection with explicit CPU fallback.
 *
 *  - `auto` / `webgl`: try WebGL first; if it cannot initialise (no GPU, blocked
 *    context, headless without WebGL), fall back to the CPU backend and report
 *    `fellBack: true`.
 *  - `cpu`: force the CPU backend (useful for parity checks and slow machines).
 *
 * The UI surfaces the active backend and whether a fallback happened; nothing
 * here silently pretends WebGL is active.
 */

export type BackendPreference = 'auto' | 'webgl' | 'cpu';

export interface BackendInfo {
  /** Backend actually active after initialisation. */
  backend: string;
  requested: BackendPreference;
  /** True when WebGL was attempted but CPU is active instead. */
  fellBack: boolean;
  webglRegistered: boolean;
}

export async function initializeTensorBackend(
  preference: BackendPreference = 'auto',
): Promise<BackendInfo> {
  const webglRegistered = Boolean(tf.findBackend('webgl'));

  if (preference === 'cpu') {
    await tf.setBackend('cpu');
    await tf.ready();
    return { backend: tf.getBackend(), requested: preference, fellBack: false, webglRegistered };
  }

  try {
    const selected = await tf.setBackend('webgl');
    if (selected) {
      await tf.ready();
      if (tf.getBackend() === 'webgl') {
        return { backend: 'webgl', requested: preference, fellBack: false, webglRegistered };
      }
    }
  } catch {
    // WebGL failed to initialise — fall through to CPU.
  }

  await tf.setBackend('cpu');
  await tf.ready();
  return { backend: tf.getBackend(), requested: preference, fellBack: true, webglRegistered };
}

export function getActiveBackend(): string {
  return tf.getBackend();
}

/** Live tensor counts from TF.js (used by disposal checks and diagnostics). */
export function tensorMemory(): { numTensors: number; numBytes: number; numDataBuffers: number } {
  const memory = tf.memory();
  return {
    numTensors: memory.numTensors,
    numBytes: memory.numBytes,
    numDataBuffers: memory.numDataBuffers,
  };
}
