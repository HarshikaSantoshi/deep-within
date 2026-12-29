import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ARCHITECTURE_FILE_KIND, ARCHITECTURE_SCHEMA_VERSION } from '../../types';
import type { ModelRuntime } from '../../engine';
import { analyzeArchitecture } from '../../hooks/useShapeReport';
import { createStarterProject } from '../../lib/starterProject';
import { useProjectStore } from '../../state/projectStore';
import { useRuntimeStore } from '../../state/runtimeStore';
import { StatusBar } from './StatusBar';

// jsdom's Blob/File lack .text(); the production helpers call it.
if (typeof Blob.prototype.text !== 'function') {
  Object.defineProperty(Blob.prototype, 'text', {
    configurable: true,
    writable: true,
    value(this: Blob): Promise<string> {
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result ?? ''));
        reader.onerror = () => reject(reader.error);
        reader.readAsText(this);
      });
    },
  });
}

function renderStatusBar(runtime: ModelRuntime | null = null) {
  const architecture = useProjectStore.getState().project.architecture;
  const analysis = analyzeArchitecture(architecture);
  return render(<StatusBar analysis={analysis} runtime={runtime} />);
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
  localStorage.clear();
});

describe('StatusBar', () => {
  it('reports validity, layer count, parameter totals and the starter preset', () => {
    renderStatusBar();

    expect(screen.getByText('Valid')).toBeInTheDocument();
    expect(screen.getByText('10 layers')).toBeInTheDocument();
    expect(screen.getByText('11,642 params')).toBeInTheDocument();
    expect(screen.getByLabelText('Architecture name')).toHaveValue('Starter CNN');
    expect(screen.getByLabelText('Architecture preset')).toHaveValue('starter-cnn');
  });

  it('renames the architecture when the name field blurs', async () => {
    const user = userEvent.setup();
    renderStatusBar();

    const name = screen.getByLabelText('Architecture name');
    await user.clear(name);
    await user.type(name, 'My Network');
    await user.tab();

    expect(useProjectStore.getState().project.architecture.name).toBe('My Network');
    expect(useProjectStore.getState().project.name).toBe('My Network');
  });

  it('replaces the architecture when a preset is chosen', async () => {
    const user = userEvent.setup();
    renderStatusBar();

    await user.selectOptions(screen.getByLabelText('Architecture preset'), 'lenet-5');

    const architecture = useProjectStore.getState().project.architecture;
    expect(architecture.name).toBe('LeNet-5');
    expect(architecture.layers).toHaveLength(14);
    expect(screen.getByLabelText('Architecture name')).toHaveValue('LeNet-5');
    expect(screen.getByLabelText('Architecture preset')).toHaveValue('lenet-5');
  });

  it('exports a schema-valid architecture file without weights', async () => {
    const user = userEvent.setup();
    renderStatusBar();

    const anchor = document.createElement('a');
    const created: { href?: string; download?: string } = {};
    const createObjectURL = vi.fn((_blob: Blob) => 'blob:mock');
    const revokeObjectURL = vi.fn();
    vi.spyOn(anchor, 'click').mockImplementation(() => {
      created.href = anchor.href;
      created.download = anchor.download;
    });
    vi.spyOn(document, 'createElement').mockImplementation(((tag: string) => {
      if (tag === 'a') return anchor;
      return document.createElementNS('http://www.w3.org/1999/xhtml', tag);
    }) as typeof document.createElement);
    const originalCreate = URL.createObjectURL;
    URL.createObjectURL = createObjectURL;
    URL.revokeObjectURL = revokeObjectURL;

    try {
      await user.click(screen.getByRole('button', { name: 'Export' }));
      expect(created.download).toBe('starter-cnn.architecture.json');
      expect(createObjectURL).toHaveBeenCalled();
      const blob = createObjectURL.mock.calls[0]?.[0] as unknown as Blob;
      expect(blob.type).toBe('application/json');
      const text = await blob.text();
      const parsed = JSON.parse(text) as Record<string, unknown>;
      expect(parsed.kind).toBe(ARCHITECTURE_FILE_KIND);
      expect(parsed.schemaVersion).toBe(ARCHITECTURE_SCHEMA_VERSION);
      expect((parsed.architecture as { name: string }).name).toBe('Starter CNN');
      expect(parsed.weights).toBeUndefined();
    } finally {
      URL.createObjectURL = originalCreate;
      vi.restoreAllMocks();
    }
  });

  it('imports a valid architecture export and rejects a malformed file', async () => {
    const user = userEvent.setup();
    renderStatusBar();

    const valid = {
      kind: ARCHITECTURE_FILE_KIND,
      schemaVersion: ARCHITECTURE_SCHEMA_VERSION,
      exportedAt: '2026-12-25T00:00:00.000Z',
      architecture: {
        ...createStarterProject('2026-12-25T00:00:00.000Z').architecture,
        name: 'Imported Net',
      },
    };
    const file = new File([JSON.stringify(valid)], 'imported.architecture.json', {
      type: 'application/json',
    });
    const input = screen.getByLabelText('Import architecture JSON');
    await user.upload(input, file);

    await waitFor(() => {
      expect(useProjectStore.getState().project.architecture.name).toBe('Imported Net');
    });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();

    const bad = new File([JSON.stringify({ kind: 'nope' })], 'bad.json', {
      type: 'application/json',
    });
    await user.upload(input, bad);

    await waitFor(() => {
      expect(screen.getByRole('alert')).toBeInTheDocument();
    });
    expect(useProjectStore.getState().project.architecture.name).toBe('Imported Net');
  });

  it('reinitialises weights through the runtime store when a runtime is present', async () => {
    const user = userEvent.setup();
    const reinitializeAll = vi.fn();
    useRuntimeStore.setState({
      fingerprint: 'test',
      runtime: { weights: { reinitializeAll } } as never,
      error: null,
      backend: null,
      backendPreference: null,
      weightsEpoch: 0,
    });
    renderStatusBar({ weights: { reinitializeAll } } as unknown as ModelRuntime);

    const button = screen.getByRole('button', { name: /Reinit weights/i });
    expect(button).toBeEnabled();
    await user.click(button);

    expect(reinitializeAll).toHaveBeenCalledTimes(1);
    expect(useRuntimeStore.getState().weightsEpoch).toBe(1);
  });

  it('disables reinitialise when no runtime is available', () => {
    renderStatusBar();
    expect(screen.getByRole('button', { name: /Reinit weights/i })).toBeDisabled();
  });
});
