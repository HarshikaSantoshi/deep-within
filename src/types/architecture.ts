import { z } from 'zod';
import { layerNodeSchema } from './layers';

/**
 * Architecture schema — the serializable definition of a network.
 * Weights are never stored in an architecture: architecture export and
 * trained-weight export are deliberately separate artifacts.
 */

export const ARCHITECTURE_SCHEMA_VERSION = 1 as const;
export const ARCHITECTURE_FILE_KIND = 'deep-within.architecture' as const;

export const seedSchema = z.number().int().min(0).max(2_147_483_647);

export const architectureSchema = z.strictObject({
  schemaVersion: z.literal(ARCHITECTURE_SCHEMA_VERSION),
  id: z
    .string()
    .min(1)
    .max(64)
    .regex(/^[A-Za-z0-9][A-Za-z0-9_-]*$/, 'Architecture ids may contain letters, digits, "_" and "-".'),
  name: z.string().trim().min(1).max(80),
  description: z.string().max(600).optional(),
  seed: seedSchema,
  /**
   * Sequential stack. The first layer must be the single `input` layer; this
   * and all other semantic constraints are validated by shape inference.
   */
  layers: z.array(layerNodeSchema).min(1).max(64),
  createdAt: z.iso.datetime(),
  updatedAt: z.iso.datetime(),
  tags: z.array(z.string().trim().min(1).max(32)).max(12).optional(),
});
export type Architecture = z.infer<typeof architectureSchema>;

export const architectureFileSchema = z.strictObject({
  kind: z.literal(ARCHITECTURE_FILE_KIND),
  schemaVersion: z.literal(ARCHITECTURE_SCHEMA_VERSION),
  exportedAt: z.iso.datetime(),
  architecture: architectureSchema,
});
export type ArchitectureFile = z.infer<typeof architectureFileSchema>;

/** Deep structural clone of an architecture (configs are plain JSON). */
export function cloneArchitecture(architecture: Architecture): Architecture {
  return structuredClone(architecture);
}
