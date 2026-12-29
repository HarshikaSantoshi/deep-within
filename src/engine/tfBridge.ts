/**
 * Browser-eval entry point for TensorFlow.js.
 *
 * `page.evaluate` in the Phase 2 verification script runs as native ESM, so a
 * bare `import('@tensorflow/tfjs')` cannot resolve. Importing through a file
 * Vite transforms lets the same specifier resolve via the dep optimiser.
 */
export * as tf from '@tensorflow/tfjs';
