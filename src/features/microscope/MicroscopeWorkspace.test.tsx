import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { createStarterProject } from '../../lib/starterProject';
import { createLayerNode } from '../../lib/layerDefaults';
import { useProjectStore } from '../../state/projectStore';
import { useRuntimeStore } from '../../state/runtimeStore';
import MicroscopeWorkspace from './MicroscopeWorkspace';

function renderMicroscope(path = '/microscope?backend=cpu') {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <MicroscopeWorkspace />
    </MemoryRouter>,
  );
}

beforeEach(() => {
  useProjectStore.setState({
    project: createStarterProject('2026-12-25T00:00:00.000Z'),
    selectedLayerId: 'conv2d-1',
  });
  useRuntimeStore.setState({
    fingerprint: null,
    runtime: null,
    error: null,
    backend: null,
    backendPreference: null,
    weightsEpoch: 0,
  });
});

afterEach(() => {
  useRuntimeStore.getState().dispose();
});

describe('MicroscopeWorkspace', () => {
  it('renders the workspace shell, layer picker and TopBar link', () => {
    renderMicroscope();

    expect(screen.getByRole('heading', { level: 1, name: 'Microscope' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Microscope' })).toHaveAttribute('href', '/microscope');
    expect(screen.getByRole('button', { name: /conv2d-1/ })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /conv2d-2/ })).toBeInTheDocument();
    expect(screen.getByText(/selection is shared with the Architect workspace/i)).toBeInTheDocument();
  });

  it('traces starter layers and maps spatial coordinates back to the flat vector', async () => {
    const user = userEvent.setup();
    renderMicroscope();

    await user.click(screen.getByRole('button', { name: /relu-1/ }));

    expect(await screen.findByText('Activation curve')).toBeInTheDocument();
    await user.click(screen.getByLabelText('Next step'));
    expect(screen.getByLabelText('Channel')).toHaveValue(1);
    for (const id of ['maxPool2d-1', 'flatten-1', 'dense-1', 'softmax-1']) {
      await user.click(screen.getByRole('button', { name: new RegExp(id) }));
      expect(screen.getByText('matches engine')).toBeInTheDocument();
      if (id === 'flatten-1') {
        await user.clear(screen.getByLabelText('Column'));
        await user.type(screen.getByLabelText('Column'), '2');
        expect(screen.getByLabelText('Flat index')).toHaveValue(32);
      }
    }
  }, 15000);

  it('switches from moving statistics and identity to batch statistics and live masks', async () => {
    const project = createStarterProject();
    const layers = project.architecture.layers;
    layers.splice(1, 0, createLayerNode('batchNorm', layers), createLayerNode('dropout', layers));
    useProjectStore.setState({ project, selectedLayerId: 'batchNorm-1' });
    const user = userEvent.setup();
    renderMicroscope();
    expect(await screen.findByText('Moving statistics')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /dropout-1/ }));
    expect(screen.getByText(/Identity · no mask/)).toBeInTheDocument();
    await user.click(screen.getByLabelText('Train-mode preview'));
    expect(screen.getByLabelText('Mask multipliers')).toBeInTheDocument();
    expect(screen.getByText('matches engine')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /batchNorm-1/ }));
    expect(screen.getByText('Batch statistics')).toBeInTheDocument();
    expect(screen.getByText('matches engine')).toBeInTheDocument();
  }, 15000);

  it('traces the selected Conv2D layer once the forward pass is ready', async () => {
    renderMicroscope();

    await waitFor(
      () => {
        expect(screen.getByRole('group', { name: 'Input patch for channel 0' })).toBeInTheDocument();
      },
      { timeout: 10_000 },
    );

    expect(screen.getByText(/matches engine/)).toBeInTheDocument();
    expect(screen.getByText(/3×3 kernel · 1×1 stride · same padding · 8 filters/)).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Trace controls' })).toBeInTheDocument();
    expect(screen.getByLabelText('Trace position')).toBeInTheDocument();
    expect(screen.getAllByText('untrained weights').length).toBeGreaterThan(0);
    expect(screen.getByText(/not learned predictions/i)).toBeInTheDocument();
  }, 20_000);

  it('shares the layer selection with the Architect workspace store', async () => {
    const user = userEvent.setup();
    renderMicroscope();

    await user.click(screen.getByRole('button', { name: /conv2d-2/ }));

    expect(useProjectStore.getState().selectedLayerId).toBe('conv2d-2');
  });
});
