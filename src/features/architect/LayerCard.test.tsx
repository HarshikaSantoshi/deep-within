import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import type { LayerInference, LayerNode, ShapeIssue } from '../../types';
import { createStarterProject } from '../../lib/starterProject';
import { LayerCard } from './LayerCard';

const layer: LayerNode = createStarterProject().architecture.layers.find(
  (entry) => entry.id === 'conv2d-1',
)!;

const inference: LayerInference = {
  layerId: 'conv2d-1',
  layerType: 'conv2d',
  inputShape: [32, 32, 3],
  outputShape: [32, 32, 8],
  params: { trainable: 224, nonTrainable: 0 },
  receptiveField: { scope: 'spatial', size: [3, 3], jump: [1, 1], center: [1, 1] },
};

describe('LayerCard', () => {
  it('shows shape chips, parameter count and receptive field from real inference', () => {
    render(
      <LayerCard
        layer={layer}
        index={2}
        inference={inference}
        issues={[]}
        selected={false}
        onSelect={() => {}}
        theme="light"
      />,
    );

    expect(screen.getByRole('button', { name: 'Select Conv2D 1' })).toHaveAttribute(
      'aria-pressed',
      'false',
    );
    expect(screen.getByText('32×32×3')).toBeInTheDocument();
    expect(screen.getByText('32×32×8')).toBeInTheDocument();
    expect(screen.getByText(/224 params/)).toBeInTheDocument();
    expect(screen.getByText(/RF 3×3/)).toBeInTheDocument();
    expect(screen.getByText(/8 filters · 3×3 · same · stride 1/)).toBeInTheDocument();
  });

  it('invokes select, duplicate and delete callbacks without bubbling into the card', async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();
    const onDuplicate = vi.fn();
    const onDelete = vi.fn();
    const cardClick = vi.fn();

    render(
      <div onClick={cardClick}>
        <LayerCard
          layer={layer}
          index={2}
          inference={inference}
          issues={[]}
          selected
          onSelect={onSelect}
          onDuplicate={onDuplicate}
          onDelete={onDelete}
          theme="light"
        />,
      </div>,
    );

    const select = screen.getByRole('button', { name: 'Select Conv2D 1' });
    expect(select).toHaveAttribute('aria-pressed', 'true');
    await user.click(select);
    expect(onSelect).toHaveBeenCalledWith('conv2d-1');
    expect(cardClick).not.toHaveBeenCalled();

    await user.click(screen.getByRole('button', { name: 'Duplicate Conv2D 1' }));
    expect(onDuplicate).toHaveBeenCalledWith('conv2d-1');
    expect(cardClick).not.toHaveBeenCalled();

    await user.click(screen.getByRole('button', { name: 'Delete Conv2D 1' }));
    expect(onDelete).toHaveBeenCalledWith('conv2d-1');
    expect(cardClick).not.toHaveBeenCalled();
  });

  it('surfaces per-layer errors and warnings', () => {
    const issues: ShapeIssue[] = [
      { code: 'KERNEL_TOO_LARGE', severity: 'error', layerId: 'conv2d-1', message: 'Kernel does not fit.' },
      { code: 'SOFTMAX_NOT_LAST', severity: 'warning', layerId: 'conv2d-1', message: 'Check ordering.' },
    ];
    const { container } = render(
      <LayerCard
        layer={layer}
        index={2}
        inference={inference}
        issues={issues}
        selected={false}
        onSelect={() => {}}
        theme="light"
      />,
    );

    expect(container.querySelector('.layer-card')).toHaveClass('has-error');
    expect(screen.getByText(/Kernel does not fit\./)).toBeInTheDocument();
    expect(screen.getByText(/Check ordering\./)).toBeInTheDocument();
  });

  it('hides duplicate/delete for the input layer and shows a preview placeholder without input', () => {
    const input = createStarterProject().architecture.layers[0]!;
    render(
      <LayerCard
        layer={input}
        index={1}
        inference={{
          layerId: 'input',
          layerType: 'input',
          inputShape: [],
          outputShape: [32, 32, 3],
          params: { trainable: 0, nonTrainable: 0 },
          receptiveField: { scope: 'spatial', size: [1, 1], jump: [1, 1], center: [0, 0] },
        }}
        issues={[]}
        selected={false}
        onSelect={() => {}}
        theme="light"
      />,
    );

    expect(screen.queryByRole('button', { name: /Duplicate Input/ })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Delete Input/ })).not.toBeInTheDocument();
    expect(screen.getByText('Choose an input source')).toBeInTheDocument();
  });

  it('renders a fallback when shape inference has not resolved', () => {
    render(
      <LayerCard
        layer={layer}
        index={2}
        issues={[]}
        selected={false}
        onSelect={() => {}}
        theme="light"
      />,
    );

    expect(screen.getByText('Shape unresolved — fix the layers above')).toBeInTheDocument();
    expect(screen.getByText('Waiting for a valid shape')).toBeInTheDocument();
  });
});
