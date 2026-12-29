import { describe, expect, it } from 'vitest';
import {
  summarizeWeightTraining,
  trainingStateDetail,
  trainingStateLabel,
} from './weightTraining';

describe('weight training summary', () => {
  it('reports no trainable weights', () => {
    const summary = summarizeWeightTraining([{ origin: 'initialized', trainable: false }]);
    expect(summary.state).toBe('none');
    expect(trainingStateLabel(summary.state)).toBe('no trainable weights');
  });

  it('treats seeded and manual trainable weights as untrained', () => {
    const seeded = summarizeWeightTraining([{ origin: 'initialized', trainable: true }]);
    expect(seeded.state).toBe('untrained');
    expect(seeded.manual).toBe(false);
    expect(trainingStateDetail(seeded)).toContain('seeded initialization');

    const manual = summarizeWeightTraining([{ origin: 'manual', trainable: true }]);
    expect(manual.state).toBe('untrained');
    expect(manual.manual).toBe(true);
    expect(trainingStateDetail(manual)).toContain('manual edits');
  });

  it('ignores non-trainable provenance for the training state', () => {
    const summary = summarizeWeightTraining([
      { origin: 'initialized', trainable: true },
      { origin: 'trained', trainable: false },
    ]);
    expect(summary.state).toBe('untrained');
    expect(summary.trainable).toBe(1);
    expect(summary.trained).toBe(0);
  });

  it('distinguishes partially and fully trained networks', () => {
    const partial = summarizeWeightTraining([
      { origin: 'trained', trainable: true },
      { origin: 'initialized', trainable: true },
    ]);
    expect(partial.state).toBe('partial');
    expect(trainingStateDetail(partial)).toContain('1 of 2');

    const trained = summarizeWeightTraining([
      { origin: 'trained', trainable: true },
      { origin: 'trained', trainable: true },
    ]);
    expect(trained.state).toBe('trained');
    expect(trainingStateLabel(trained.state)).toBe('trained weights');
  });
});
