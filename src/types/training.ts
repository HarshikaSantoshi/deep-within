import { z } from 'zod';
import { datasetIdSchema } from './dataset';

/**
 * Training configuration, metrics and lifecycle types.
 * All metric values are produced by real forward passes, real loss functions
 * and real optimizer steps — never simulated.
 */

export const optimizerKindSchema = z.enum(['sgd', 'momentum', 'adam', 'rmsprop']);
export type OptimizerKind = z.infer<typeof optimizerKindSchema>;

export const trainingConfigSchema = z.strictObject({
  dataset: datasetIdSchema,
  epochs: z.number().int().min(1).max(200),
  learningRate: z.number().min(1e-6).max(10),
  optimizer: optimizerKindSchema,
  /** Used only when `optimizer === 'momentum'`; defaults to 0.9 in the engine. */
  momentum: z.number().min(0).max(0.999).optional(),
  batchSize: z.number().int().min(1).max(128),
  seed: z.number().int().min(0).max(2_147_483_647),
  /**
   * Deterministic fraction of the fixed training split to use (1 = all).
   * Splits are defined by the dataset manifest; this only subsamples `train`.
   */
  trainSubsetFraction: z.number().min(0.01).max(1).optional(),
});
export type TrainingConfig = z.infer<typeof trainingConfigSchema>;

export type TrainingStatus =
  | 'idle'
  | 'running'
  | 'paused'
  | 'stopping'
  | 'stopped'
  | 'completed'
  | 'error';

export interface EpochMetrics {
  epoch: number;
  loss: number;
  accuracy: number;
  valLoss: number;
  valAccuracy: number;
  durationMs: number;
  learningRate: number;
}

export interface StepMetrics {
  /** 1-based optimizer step within the whole run. */
  step: number;
  epoch: number;
  loss: number;
  accuracy: number;
}

export interface TrainingFailure {
  message: string;
  layerId?: string;
}

export interface GradientSummary {
  layerId: string;
  paramName: string;
  shape: number[];
  norm: number;
  mean: number;
  meanAbs: number;
  maxAbs: number;
}

/** Real gradient inspection for one batch (all values read from actual tensors). */
export interface GradientInspection {
  loss: number;
  accuracy: number;
  gradients: GradientSummary[];
}

export interface WeightUpdateSummary {
  layerId: string;
  paramName: string;
  shape: number[];
  beforeNorm: number;
  afterNorm: number;
  deltaNorm: number;
}

export interface TrainingRunSummary {
  id: string;
  architectureId: string;
  config: TrainingConfig;
  status: TrainingStatus;
  startedAt: string;
  endedAt?: string;
  epochs: EpochMetrics[];
  bestValAccuracy?: number;
  failure?: TrainingFailure;
}
