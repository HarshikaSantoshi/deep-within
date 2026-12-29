import { z } from 'zod';

/**
 * Weight provenance and trained-weight export.
 *
 * Every parameter carries an origin:
 *  - `initialized`: produced by seeded initialization
 *  - `manual`:      edited by the user (kernel editor, weight inspector)
 *  - `trained`:     updated by at least one real optimizer step
 *
 * Provenance is tracked per parameter tensor; editing any element marks the
 * whole parameter as `manual` (origin is never silently promoted to `trained`).
 */

export const weightOriginSchema = z.enum(['initialized', 'manual', 'trained']);
export type WeightOrigin = z.infer<typeof weightOriginSchema>;

export const paramKindSchema = z.enum([
  'kernel',
  'bias',
  'gamma',
  'beta',
  'movingMean',
  'movingVariance',
]);
export type ParamKind = z.infer<typeof paramKindSchema>;

export const WEIGHTS_FILE_KIND = 'deep-within.weights' as const;
export const WEIGHTS_SCHEMA_VERSION = 1 as const;

export const parameterSnapshotSchema = z.strictObject({
  layerId: z.string().min(1),
  /** Parameter slot name within the layer, e.g. `kernel`, `bias`, `gamma`. */
  name: z.string().min(1),
  kind: paramKindSchema,
  shape: z.array(z.number().int().positive()).min(1),
  trainable: z.boolean(),
  origin: weightOriginSchema,
  /** Flat, row-major values in the engine's canonical layout (see HANDOFF). */
  values: z.array(z.number()),
});
export type ParameterSnapshot = z.infer<typeof parameterSnapshotSchema>;

export const weightsFileSchema = z.strictObject({
  kind: z.literal(WEIGHTS_FILE_KIND),
  schemaVersion: z.literal(WEIGHTS_SCHEMA_VERSION),
  exportedAt: z.iso.datetime(),
  architectureId: z.string().min(1),
  architectureSeed: z.number().int(),
  /** Stable fingerprint of the layer stack + configs the weights belong to. */
  architectureFingerprint: z.string().min(1),
  parameters: z.array(parameterSnapshotSchema),
});
export type WeightsFile = z.infer<typeof weightsFileSchema>;
