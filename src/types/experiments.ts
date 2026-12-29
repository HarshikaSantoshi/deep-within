import { z } from 'zod';
import type { Architecture } from './architecture';
import type { DatasetId } from './dataset';
import type { TrainingConfig } from './training';

/**
 * Curated experiments. Each experiment is a preset — an editable architecture
 * plus input/dataset/training defaults, narrative framing and guided steps —
 * not a separate engine. Outcomes are always produced by the user's real run.
 */

export const experimentIdSchema = z.enum([
  'pixels-to-edges',
  'why-nonlinearity-matters',
  'pooling-tradeoff',
  'inside-lenet-5',
  'learning-to-see',
  'when-networks-overfit',
  'following-the-gradient',
  'build-your-own-cnn',
]);
export type ExperimentId = z.infer<typeof experimentIdSchema>;

export type WorkspaceId = 'architect' | 'microscope' | 'experiment' | 'implement';

export interface ExperimentStep {
  title: string;
  /** Explains the mechanism or poses a question; must not assert results. */
  body: string;
  workspace?: WorkspaceId;
}

export interface ExperimentDefinition {
  id: ExperimentId;
  title: string;
  tagline: string;
  /** The guiding question shown on the experiment card. */
  question: string;
  focus: WorkspaceId;
  estimatedMinutes: number;
  dataset: DatasetId | null;
  architecture: Architecture;
  /** Partial overrides merged over the workspace's current training config. */
  training: Partial<TrainingConfig> | null;
  steps: ExperimentStep[];
}
