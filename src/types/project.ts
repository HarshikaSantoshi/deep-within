import { z } from 'zod';
import { architectureSchema } from './architecture';

/**
 * Local project persistence. Projects are stored in browser localStorage
 * (JSON only, no weights). Trained weights are exported separately via the
 * weights file format in `weights.ts`.
 */

export const PROJECT_SCHEMA_VERSION = 1 as const;

export const PROJECT_STORE_KEY = 'deep-within.projects.v1';
export const ACTIVE_PROJECT_KEY = 'deep-within.active-project.v1';

export const projectSchema = z.strictObject({
  schemaVersion: z.literal(PROJECT_SCHEMA_VERSION),
  id: z.string().min(1).max(64),
  name: z.string().trim().min(1).max(80),
  architecture: architectureSchema,
  createdAt: z.iso.datetime(),
  updatedAt: z.iso.datetime(),
});
export type Project = z.infer<typeof projectSchema>;
