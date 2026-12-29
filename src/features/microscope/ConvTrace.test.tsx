import { act, render, screen, fireEvent } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import * as tf from '@tensorflow/tfjs';
import { ModelRuntime } from '../../engine';
import { convNode, ensureCpuBackend, inputNode, makeArchitecture } from '../../engine/testUtils';
import { analyzeArchitecture } from '../../hooks/useShapeReport';
import { formatParam } from '../../lib/format';
import type { Architecture, LayerOfType, TensorSnapshot } from '../../types';
import { ConvTrace } from './ConvTrace';

interface Fixture {
  arch: Architecture;
  runtime: ModelRuntime;
  snapshots: ReadonlyMap<string, TensorSnapshot>;
  dispose(): void;
}

let fixture: Fixture | null = null;

function snapshotOf(map: ReadonlyMap<string, TensorSnapshot>, id: string): TensorSnapshot {
  const snapshot = map.get(id);
  if (!snapshot) {
    throw new Error(`Missing snapshot for layer ${id}`);
  }
  return snapshot;
}

async function createFixture(): Promise<Fixture> {
  await ensureCpuBackend();
  const arch = makeArchitecture([inputNode(8, 8, 3), convNode('conv1', 4, 3, 1, 'same', true)]);
  const runtime = new ModelRuntime(arch);
  const [height, width, channels] = runtime.inputShape;
  const data = new Float32Array(height * width * channels);
  for (let i = 0; i < data.length; i += 1) {
    data[i] = ((i * 37) % 23) / 23 - 0.5;
  }
  const input = tf.tensor4d(data, [1, height, width, channels]);
  const result = runtime.forward(input, { mode: 'eval', capture: 'all', sampleIndex: 0 });
  input.dispose();
  return {
    arch,
    runtime,
    snapshots: result.snapshots,
    dispose() {
      result.dispose();
      runtime.dispose();
    },
  };
}

function renderTrace(options: { outputSnapshot?: TensorSnapshot | null } = {}) {
  const active = fixture;
  if (!active) {
    throw new Error('Fixture not created');
  }
  const node = active.arch.layers.find((layer) => layer.id === 'conv1');
  if (!node || node.type !== 'conv2d') {
    throw new Error('Fixture is missing conv1');
  }
  const analysis = analyzeArchitecture(active.arch);
  const output =
    options.outputSnapshot === null
      ? null
      : (options.outputSnapshot ?? snapshotOf(active.snapshots, 'conv1'));
  return render(
    <ConvTrace
      runtime={active.runtime}
      node={node as LayerOfType<'conv2d'>}
      analysis={analysis}
      inputSnapshot={snapshotOf(active.snapshots, 'input')}
      imageSnapshot={snapshotOf(active.snapshots, 'input')}
      outputSnapshot={output}
      readsImage
      theme="light"
    />,
  );
}

beforeEach(async () => {
  fixture = await createFixture();
});

afterEach(() => {
  fixture?.dispose();
  fixture = null;
});

describe('ConvTrace', () => {
  it('renders the trace from real tensors and agrees with the engine', () => {
    renderTrace();

    expect(screen.getByText(/matches engine/)).toBeInTheDocument();
    expect(screen.getByText('step 1 / 64')).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Input patch for channel 0' }).children).toHaveLength(9);
    expect(screen.getByRole('group', { name: 'Kernel weights for channel 0 and filter 0' }).children).toHaveLength(9);

    // `same` padding shifts the window to (−1, −1): cell [0, 0] is padding and
    // the first real cell [1, 1] reads input[0, 0, 0].
    expect(screen.getByTitle(/patch\[0, 0\] = zero padding/)).toBeInTheDocument();
    const expected = formatParam(((0 * 37) % 23) / 23 - 0.5);
    expect(screen.getByTitle(`patch[1, 1] = input[0, 0, 0] = ${expected}`)).toBeInTheDocument();

    // Summation panel: computed value equals the engine's own output pixel.
    expect(screen.getByText('computed')).toBeInTheDocument();
    expect(screen.getByText('engine')).toBeInTheDocument();
  });

  it('switches the input channel and updates the patch values', async () => {
    const user = userEvent.setup();
    renderTrace();

    await user.selectOptions(screen.getByLabelText('Input channel'), '1');

    expect(screen.getByTitle(/patch\[1, 1\] = input\[0, 0, 1\] =/)).toBeInTheDocument();
    expect(screen.getByLabelText('Input patch for channel 1')).toBeInTheDocument();
    expect(screen.queryByTitle(/input\[0, 0, 0\] =/)).not.toBeInTheDocument();
  });

  it('switches the output filter in the summation and output readouts', async () => {
    const user = userEvent.setup();
    renderTrace();

    await user.selectOptions(screen.getByLabelText('Output filter'), '2');

    expect(screen.getByText('Output pixel [0, 0, 2]')).toBeInTheDocument();
    expect(screen.getByText('bias [2]')).toBeInTheDocument();
    expect(screen.getAllByTitle(/filter 2/).length).toBeGreaterThan(0);
  });

  it('steps forward and backward through output positions', async () => {
    const user = userEvent.setup();
    renderTrace();

    await user.click(screen.getByRole('button', { name: 'Next position' }));
    expect(screen.getByText('step 2 / 64')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Next position' }));
    await user.click(screen.getByRole('button', { name: 'Previous position' }));
    expect(screen.getByText('step 2 / 64')).toBeInTheDocument();
  });

  it('scrubs to an absolute position with the range input', () => {
    renderTrace();

    fireEvent.change(screen.getByLabelText('Trace position'), { target: { value: '10' } });

    expect(screen.getByText('step 11 / 64')).toBeInTheDocument();
    expect(screen.getByText('Output pixel [1, 2, 0]')).toBeInTheDocument();
  });

  it('toggles play and pause', async () => {
    const user = userEvent.setup();
    renderTrace();

    await user.click(screen.getByRole('button', { name: 'Play through output pixels' }));
    expect(screen.getByRole('button', { name: 'Pause playback' })).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Pause playback' }));
    expect(screen.getByRole('button', { name: 'Play through output pixels' })).toBeInTheDocument();
  });

  it('adjusts playback speed and advances faster', () => {
    vi.useFakeTimers();
    try {
      renderTrace();

      const speed = screen.getByLabelText('Playback speed');
      expect(speed).toHaveValue('1');
      fireEvent.change(speed, { target: { value: '4' } });
      expect(speed).toHaveValue('4');

      fireEvent.click(screen.getByRole('button', { name: 'Play through output pixels' }));
      act(() => {
        vi.advanceTimersByTime(160);
      });
      expect(screen.getByText('step 2 / 64')).toBeInTheDocument();
      fireEvent.click(screen.getByRole('button', { name: 'Pause playback' }));
    } finally {
      vi.useRealTimers();
    }
  });

  it('shows numerical legends for maps, patch, kernel and products', () => {
    renderTrace();

    expect(screen.getAllByRole('group', { name: 'Feature colors color scale' })).toHaveLength(2);
    expect(screen.getByRole('group', { name: 'Values color scale' })).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Kernel weights color scale' })).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Signed products color scale' })).toBeInTheDocument();
  });

  it('selects a channel from the summation bar strip', async () => {
    const user = userEvent.setup();
    renderTrace();

    const bars = screen.getByRole('group', { name: 'Per-channel sums' });
    expect(bars.children).toHaveLength(3);
    await user.click(screen.getByRole('button', { name: /Input channel 1 contributes/ }));

    expect(screen.getByLabelText('Input channel')).toHaveValue('1');
  });

  it('writes kernel edits through to the runtime weight store', async () => {
    const user = userEvent.setup();
    renderTrace();
    const active = fixture;
    if (!active) {
      throw new Error('Fixture not created');
    }

    const cell = screen.getByLabelText('Kernel weight row 0 column 0, channel 0, filter 0');
    await user.clear(cell);
    await user.type(cell, '0.25');
    await user.tab();

    expect(active.runtime.weights.getValues('conv1', 'kernel')[0]).toBeCloseTo(0.25, 5);
  });

  it('shows an empty state when the output snapshot is missing', () => {
    renderTrace({ outputSnapshot: null });

    expect(screen.getByText('Trace unavailable')).toBeInTheDocument();
    expect(screen.queryByText(/matches engine/)).not.toBeInTheDocument();
  });
});
