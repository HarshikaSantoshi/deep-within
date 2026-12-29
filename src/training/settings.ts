import { trainingConfigSchema, type TrainingConfig } from '../types';

export const key = 'deep-within.mnist.v1';
export function settings(): TrainingConfig {
  try {
    const parsed = trainingConfigSchema.safeParse(JSON.parse(localStorage.getItem(key) ?? 'null'));
    if (parsed.success && parsed.data.dataset === 'mnist') return parsed.data;
  } catch { /* Storage may be disabled. */ }
  return { dataset: 'mnist', seed: 42, optimizer: 'adam', learningRate: .005, epochs: 3, batchSize: 32, trainSubsetFraction: 1 };
}
