import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { createStarterArchitecture } from '../../lib/starterProject';
import { summarizeWeightTraining } from '../../lib/weightTraining';
import type { ExecutionView } from '../../hooks/useArchitectExecution';
import { OutputPanel } from './OutputPanel';

function executionWithClasses(values: number[]): ExecutionView {
  return {
    key: 'test',
    snapshots: new Map(),
    output: { shape: [values.length], data: Float32Array.from(values) },
    summary: {
      architectureId: 'starter-cnn',
      mode: 'eval',
      backend: 'cpu',
      inputShape: [32, 32, 3],
      outputShape: [values.length],
      layers: [],
      totalMs: 1,
    },
  };
}

function renderOutput(weightSummary: ReturnType<typeof summarizeWeightTraining>) {
  return render(
    <OutputPanel
      architecture={createStarterArchitecture()}
      execution={executionWithClasses([0.7, 0.2, 0.1])}
      executionError={null}
      runtimeError={null}
      pending={false}
      prepared={null}
      theme="light"
      backend={null}
      weightSummary={weightSummary}
    />,
  );
}

describe('OutputPanel', () => {
  it('labels outputs from untrained weights as not learned predictions', () => {
    renderOutput(
      summarizeWeightTraining([
        { origin: 'initialized', trainable: true },
        { origin: 'initialized', trainable: true },
      ]),
    );

    expect(screen.getByText('Softmax probabilities · untrained')).toBeInTheDocument();
    expect(screen.getAllByText('untrained weights').length).toBeGreaterThan(0);
    expect(screen.getByText(/not learned predictions/i)).toBeInTheDocument();
  });

  it('labels outputs from trained weights without the untrained suffix', () => {
    renderOutput(summarizeWeightTraining([{ origin: 'trained', trainable: true }]));

    expect(screen.getByText('Softmax probabilities')).toBeInTheDocument();
    expect(screen.getByText('trained weights')).toBeInTheDocument();
    expect(screen.queryByText(/not learned predictions/i)).not.toBeInTheDocument();
  });
});
