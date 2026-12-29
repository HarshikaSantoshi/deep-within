import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it } from 'vitest';
import type { LayerNode } from '../../types';
import { createStarterProject } from '../../lib/starterProject';
import { useProjectStore } from '../../state/projectStore';
import { LayerInspector } from './LayerInspector';
import { analyzeArchitecture } from '../../hooks/useShapeReport';

function inspectorFor(layerId: string) {
  const architecture = useProjectStore.getState().project.architecture;
  const analysis = analyzeArchitecture(architecture);
  useProjectStore.getState().selectLayer(layerId);
  return render(
    <LayerInspector analysis={analysis} runtime={null} issues={analysis.report.issues} theme="light" />,
  );
}

beforeEach(() => {
  useProjectStore.setState({
    project: createStarterProject('2026-12-25T00:00:00.000Z'),
    selectedLayerId: 'conv2d-1',
  });
});

describe('LayerInspector', () => {
  it('shows an empty state when no layer is selected', () => {
    useProjectStore.getState().selectLayer(null);
    const architecture = useProjectStore.getState().project.architecture;
    const analysis = analyzeArchitecture(architecture);
    render(
      <LayerInspector analysis={analysis} runtime={null} issues={[]} theme="light" />,
    );

    expect(screen.getByRole('heading', { name: 'Inspector' })).toBeInTheDocument();
    expect(screen.getByText(/Select a layer in the tensor stack/i)).toBeInTheDocument();
  });

  it('displays shape, parameter and receptive-field details for the selected layer', () => {
    inspectorFor('conv2d-1');

    expect(screen.getByRole('textbox', { name: 'Layer name' })).toHaveValue('Conv2D 1');
    expect(screen.getByText('conv2d-1')).toBeInTheDocument();
    expect(screen.getByText('32 × 32 × 3')).toBeInTheDocument();
    expect(screen.getByText('32 × 32 × 8')).toBeInTheDocument();
    expect(screen.getByText(/224 trainable · 0 frozen/)).toBeInTheDocument();
    expect(screen.getByText(/3 × 3 px · jump 1/)).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Configuration' })).toBeInTheDocument();
  });

  it('renames the layer when the name field commits', async () => {
    const user = userEvent.setup();
    inspectorFor('conv2d-1');

    const name = screen.getByRole('textbox', { name: 'Layer name' });
    await user.clear(name);
    await user.type(name, 'First conv');
    await user.tab();

    const layer = useProjectStore
      .getState()
      .project.architecture.layers.find((entry: LayerNode) => entry.id === 'conv2d-1');
    expect(layer?.name).toBe('First conv');
  });

  it('updates Conv2D filters through the config form', async () => {
    const user = userEvent.setup();
    inspectorFor('conv2d-1');

    const filters = screen.getByLabelText('Filters');
    await user.clear(filters);
    await user.type(filters, '16');
    await user.tab();

    const layer = useProjectStore
      .getState()
      .project.architecture.layers.find((entry: LayerNode) => entry.id === 'conv2d-1');
    expect(layer?.config).toMatchObject({ filters: 16 });
  });

  it('duplicates and deletes the selected layer from the action row', async () => {
    const user = userEvent.setup();
    inspectorFor('relu-1');

    await user.click(screen.getByRole('button', { name: 'Duplicate layer' }));
    let ids = useProjectStore.getState().project.architecture.layers.map((entry) => entry.id);
    expect(ids).toContain('relu-3');
    expect(useProjectStore.getState().selectedLayerId).toBe('relu-3');

    await user.click(screen.getByRole('button', { name: 'Delete layer' }));
    ids = useProjectStore.getState().project.architecture.layers.map((entry) => entry.id);
    expect(ids).not.toContain('relu-3');
  });

  it('moves the layer down and back up', async () => {
    const user = userEvent.setup();
    inspectorFor('conv2d-1');

    await user.click(screen.getByRole('button', { name: 'Move layer down' }));
    let ids = useProjectStore.getState().project.architecture.layers.map((entry) => entry.id);
    expect(ids[1]).toBe('relu-1');
    expect(ids[2]).toBe('conv2d-1');

    await user.click(screen.getByRole('button', { name: 'Move layer up' }));
    ids = useProjectStore.getState().project.architecture.layers.map((entry) => entry.id);
    expect(ids[1]).toBe('conv2d-1');
    expect(ids[2]).toBe('relu-1');
  });

  it('hides weight editing and reinit when no runtime is available', () => {
    inspectorFor('conv2d-1');

    expect(screen.getByText(/Weights become available when the architecture is valid/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Reinitialize layer weights' })).toBeDisabled();
  });

  it('pins notes on the input layer and hides move/duplicate/delete', () => {
    inspectorFor('input');

    expect(screen.getByText(/The input layer is pinned first/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Move layer up' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Duplicate layer' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Delete layer' })).not.toBeInTheDocument();
  });
});
