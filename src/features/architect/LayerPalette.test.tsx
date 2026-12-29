import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it } from 'vitest';
import { createStarterProject } from '../../lib/starterProject';
import { useProjectStore } from '../../state/projectStore';
import { LayerPalette } from './LayerPalette';

function layerIds(): string[] {
  return useProjectStore.getState().project.architecture.layers.map((layer) => layer.id);
}

beforeEach(() => {
  useProjectStore.setState({
    project: createStarterProject('2026-12-25T00:00:00.000Z'),
    selectedLayerId: 'relu-1',
  });
});

describe('LayerPalette', () => {
  it('renders palette groups with an add button for every addable layer type', () => {
    render(<LayerPalette />);

    expect(screen.getByRole('heading', { name: 'Add a layer' })).toBeInTheDocument();
    // 12 addable types (all layer types except the pinned Input).
    expect(screen.getAllByRole('button', { name: /^Add .+ layer$/ })).toHaveLength(12);
    expect(screen.getByRole('button', { name: 'Add Dropout layer' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Add Conv2D layer' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Add Input layer' })).not.toBeInTheDocument();
  });

  it('inserts a new layer after the current selection and selects it', async () => {
    const user = userEvent.setup();
    render(<LayerPalette />);

    await user.click(screen.getByRole('button', { name: 'Add Dropout layer' }));

    const ids = layerIds();
    expect(ids.indexOf('dropout-1')).toBe(ids.indexOf('relu-1') + 1);
    expect(useProjectStore.getState().selectedLayerId).toBe('dropout-1');
  });

  it('appends when nothing is selected', async () => {
    const user = userEvent.setup();
    useProjectStore.getState().selectLayer(null);
    render(<LayerPalette />);

    await user.click(screen.getByRole('button', { name: 'Add Softmax layer' }));

    const ids = layerIds();
    // Starter CNN already contains Softmax 1, so the append gets the next free id.
    expect(ids[ids.length - 1]).toBe('softmax-2');
    expect(useProjectStore.getState().selectedLayerId).toBe('softmax-2');
  });
});
