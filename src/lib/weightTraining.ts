import type { WeightOrigin } from '../types';

export interface WeightOriginRecord {
  origin: WeightOrigin;
  trainable: boolean;
}

export type WeightTrainingState = 'none' | 'untrained' | 'partial' | 'trained';

export interface WeightTrainingSummary {
  state: WeightTrainingState;
  trainable: number;
  trained: number;
  manual: boolean;
}

/**
 * Summarise parameter provenance so the UI can be explicit about whether the
 * network's outputs come from untrained (seeded/manual) or trained weights.
 */
export function summarizeWeightTraining(
  records: readonly WeightOriginRecord[],
): WeightTrainingSummary {
  let trainable = 0;
  let trained = 0;
  let manual = false;
  for (const record of records) {
    if (record.origin === 'manual') {
      manual = true;
    }
    if (!record.trainable) {
      continue;
    }
    trainable += 1;
    if (record.origin === 'trained') {
      trained += 1;
    }
  }
  let state: WeightTrainingState;
  if (trainable === 0) {
    state = 'none';
  } else if (trained === 0) {
    state = 'untrained';
  } else if (trained === trainable) {
    state = 'trained';
  } else {
    state = 'partial';
  }
  return { state, trainable, trained, manual };
}

export function trainingStateLabel(state: WeightTrainingState): string {
  switch (state) {
    case 'trained':
      return 'trained weights';
    case 'partial':
      return 'partially trained';
    case 'untrained':
      return 'untrained weights';
    case 'none':
      return 'no trainable weights';
  }
}

export function trainingStateDetail(summary: WeightTrainingSummary): string {
  switch (summary.state) {
    case 'trained':
      return `Weights are trained — ${summary.trained} of ${summary.trainable} trainable parameters have been updated by the optimizer.`;
    case 'partial':
      return `Weights are only partially trained — ${summary.trained} of ${summary.trainable} trainable parameters have been updated.`;
    case 'untrained':
      return `Weights are untrained — seeded initialization${summary.manual ? ' with manual edits' : ''}; no training has been run.`;
    case 'none':
      return 'This network has no trainable parameters.';
  }
}
