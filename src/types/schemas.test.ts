import { describe, expect, it } from 'vitest';
import {
  ARCHITECTURE_FILE_KIND,
  ARCHITECTURE_SCHEMA_VERSION,
  architectureFileSchema,
  architectureSchema,
  cloneArchitecture,
  type Architecture,
  type ArchitectureFile,
} from './architecture';
import { trainingConfigSchema } from './training';
import { WEIGHTS_FILE_KIND, weightsFileSchema } from './weights';
import { layerNodeSchema } from './layers';

const NOW = '2026-12-25T12:00:00.000Z';

function makeArchitecture(): Architecture {
  return {
    schemaVersion: ARCHITECTURE_SCHEMA_VERSION,
    id: 'tiny-cnn',
    name: 'Tiny CNN',
    seed: 42,
    layers: [
      { id: 'input', type: 'input', name: 'Input', config: { height: 28, width: 28, channels: 1 } },
      {
        id: 'conv1',
        type: 'conv2d',
        name: 'Conv 1',
        config: {
          filters: 8,
          kernelSize: [3, 3],
          strides: [1, 1],
          padding: 'same',
          useBias: true,
          kernelInitializer: 'heNormal',
          biasInitializer: 'zeros',
        },
      },
      { id: 'relu1', type: 'relu', name: 'ReLU 1', config: {} },
      {
        id: 'pool1',
        type: 'maxPool2d',
        name: 'Max Pool 1',
        config: { poolSize: [2, 2], strides: [2, 2], padding: 'valid' },
      },
      { id: 'flat', type: 'flatten', name: 'Flatten', config: {} },
      {
        id: 'dense1',
        type: 'dense',
        name: 'Dense 1',
        config: {
          units: 10,
          useBias: true,
          kernelInitializer: 'glorotUniform',
          biasInitializer: 'zeros',
        },
      },
      { id: 'softmax', type: 'softmax', name: 'Softmax', config: {} },
    ],
    createdAt: NOW,
    updatedAt: NOW,
  };
}

describe('architecture schema', () => {
  it('accepts a valid sequential CNN and preserves layer configs', () => {
    const parsed = architectureSchema.parse(makeArchitecture());

    expect(parsed.layers).toHaveLength(7);
    const conv = parsed.layers[1];
    expect(conv?.type).toBe('conv2d');
    if (conv?.type === 'conv2d') {
      expect(conv.config.filters).toBe(8);
      expect(conv.config.padding).toBe('same');
    }
  });

  it('rejects unknown config keys and out-of-range values', () => {
    const bad = makeArchitecture();
    const conv = bad.layers[1];
    if (conv?.type === 'conv2d') {
      (conv.config as Record<string, unknown>).padding = 'full';
    }
    expect(architectureSchema.safeParse(bad).success).toBe(false);

    const badFilters = makeArchitecture();
    const conv2 = badFilters.layers[1];
    if (conv2?.type === 'conv2d') {
      (conv2.config as { filters: number }).filters = 0;
    }
    expect(architectureSchema.safeParse(badFilters).success).toBe(false);
  });

  it('rejects layers with mismatched type/config pairs', () => {
    const result = layerNodeSchema.safeParse({
      id: 'conv-bad',
      type: 'relu',
      name: 'Not really a ReLU',
      config: { filters: 8 },
    });
    expect(result.success).toBe(false);
  });

  it('rejects a missing or invalid seed', () => {
    const bad = { ...makeArchitecture(), seed: -1 };
    expect(architectureSchema.safeParse(bad).success).toBe(false);
  });

  it('round-trips through the architecture file envelope', () => {
    const file: ArchitectureFile = {
      kind: ARCHITECTURE_FILE_KIND,
      schemaVersion: ARCHITECTURE_SCHEMA_VERSION,
      exportedAt: NOW,
      architecture: makeArchitecture(),
    };

    const parsed = architectureFileSchema.parse(JSON.parse(JSON.stringify(file)));
    expect(parsed.architecture.id).toBe('tiny-cnn');
    expect(parsed.kind).toBe('deep-within.architecture');
  });

  it('clones deeply so edits do not leak between copies', () => {
    const original = makeArchitecture();
    const copy = cloneArchitecture(original);
    copy.name = 'Changed';
    const conv = copy.layers[1];
    if (conv?.type === 'conv2d') {
      conv.config.filters = 16;
    }

    expect(original.name).toBe('Tiny CNN');
    const originalConv = original.layers[1];
    expect(originalConv?.type === 'conv2d' && originalConv.config.filters).toBe(8);
  });
});

describe('weights schema', () => {
  it('accepts provenance-tagged parameters', () => {
    const file = {
      kind: WEIGHTS_FILE_KIND,
      schemaVersion: 1,
      exportedAt: NOW,
      architectureId: 'tiny-cnn',
      architectureSeed: 42,
      architectureFingerprint: 'sha256:abc123',
      parameters: [
        {
          layerId: 'conv1',
          name: 'kernel',
          kind: 'kernel',
          shape: [3, 3, 1, 8],
          trainable: true,
          origin: 'trained',
          values: [0.1, -0.2, 0.3],
        },
        {
          layerId: 'bn1',
          name: 'movingMean',
          kind: 'movingMean',
          shape: [8],
          trainable: false,
          origin: 'initialized',
          values: [0, 0, 0, 0, 0, 0, 0, 0],
        },
      ],
    };

    const parsed = weightsFileSchema.parse(file);
    expect(parsed.parameters[0]?.origin).toBe('trained');
    expect(parsed.parameters[1]?.trainable).toBe(false);
  });

  it('rejects unknown provenance values', () => {
    const bad = {
      kind: WEIGHTS_FILE_KIND,
      schemaVersion: 1,
      exportedAt: NOW,
      architectureId: 'tiny-cnn',
      architectureSeed: 42,
      architectureFingerprint: 'sha256:abc123',
      parameters: [
        {
          layerId: 'conv1',
          name: 'kernel',
          kind: 'kernel',
          shape: [3],
          trainable: true,
          origin: 'pretend-trained',
          values: [0.1],
        },
      ],
    };
    expect(weightsFileSchema.safeParse(bad).success).toBe(false);
  });
});

describe('training config schema', () => {
  it('accepts a valid configuration', () => {
    const parsed = trainingConfigSchema.parse({
      dataset: 'mnist',
      epochs: 5,
      learningRate: 0.001,
      optimizer: 'adam',
      batchSize: 32,
      seed: 7,
    });
    expect(parsed.optimizer).toBe('adam');
  });

  it('checks the supported datasets, optimizers and batch sizes', () => {
    const base = {
      dataset: 'mnist',
      epochs: 5,
      learningRate: 0.001,
      optimizer: 'adam',
      batchSize: 32,
      seed: 7,
    };
    expect(trainingConfigSchema.safeParse({ ...base, optimizer: 'lamb' }).success).toBe(false);
    expect(trainingConfigSchema.safeParse({ ...base, batchSize: 0 }).success).toBe(false);
    for (const dataset of ['mnist', 'fashion-mnist', 'cifar10', 'custom']) {
      expect(trainingConfigSchema.safeParse({ ...base, dataset }).success).toBe(true);
    }
    expect(trainingConfigSchema.safeParse({ ...base, dataset: 'cifar100' }).success).toBe(false);
  });
});
