/**
 * Deep Within tensor engine — public API.
 *
 * Workspace usage:
 *  - Architect:    inferArchitecture(), checkResourceLimits(), ModelRuntime.forward()
 *                  with capture, WeightStore.setValues()/reinitialize*()
 *  - Microscope:   ModelRuntime.forward({ capture, mode, rngSeed }) snapshots
 *  - Experiment:   ModelRuntime.lossAndGradients() / inspectGradients(),
 *                  checkResourceLimits({ training, batchSize }), exportWeights()
 *  - Implement:    inferArchitecture(), ModelRuntime.exportWeights(),
 *                  fingerprintArchitecture(), registry metadata
 */

export * from './errors';
export * from './backend';
export * from './prng';
export * from './initializers';
export * from './padding';
export * from './receptiveField';
export * from './fingerprint';
export * from './shapeInference';
export * from './registry';
export * from './resources';
export * from './weights';
export * from './runtime';
