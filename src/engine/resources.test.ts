import { describe, expect, it } from 'vitest';
import type { LayerNode } from '../types';
import { checkResourceLimits, estimateResources, IM2COL_WARNING_BYTES } from './resources';
import { inferArchitecture } from './shapeInference';
import {
  activationNode,
  convNode,
  denseNode,
  flattenNode,
  inputNode,
  makeArchitecture,
} from './testUtils';

function codes(issues: Array<{ code: string; severity: string }>): string[] {
  return issues.map((entry) => `${entry.severity}:${entry.code}`);
}

const smallNet = () =>
  makeArchitecture([
    inputNode(8, 8, 3),
    convNode('c1', 4, 3, 1, 'same'),
    flattenNode(),
    denseNode('fc', 5),
  ]);

describe('estimateResources', () => {
  it('computes parameter, activation and working-set estimates for a small network', () => {
    const architecture = smallNet();
    const report = inferArchitecture(architecture);
    expect(report.ok).toBe(true);

    const estimate = estimateResources(architecture, report, { batchSize: 4, training: true });
    // conv: 3*3*3*4 + 4 = 112; dense: 256*5 + 5 = 1285
    expect(estimate.totalParams).toBe(1397);
    expect(estimate.trainableParams).toBe(1397);
    expect(estimate.nonTrainableParams).toBe(0);
    expect(estimate.layerCount).toBe(4);
    expect(estimate.inputSide).toBe(8);
    expect(estimate.maxElementsPerSample).toBe(256);
    expect(estimate.maxSpatialChannels).toBe(4);
    expect(estimate.maxConvFilters).toBe(4);
    expect(estimate.batchSize).toBe(4);
    expect(estimate.activationBytesPerBatch).toBe(256 * 4 * 4);
    // im2col: batch 4 * out 8*8 * kh*kw 9 * inC 3 * 4 bytes
    expect(estimate.im2colBytesPerBatch).toBe(4 * 8 * 8 * 9 * 3 * 4);
    expect(estimate.parameterBytes).toBe(1397 * 4);
    expect(estimate.optimizerBytes).toBe(1397 * 4 * 2);
    expect(estimate.estimatedWorkingBytes).toBe(
      estimate.activationBytesPerBatch +
        estimate.im2colBytesPerBatch +
        estimate.parameterBytes +
        estimate.optimizerBytes,
    );

    const inferenceEstimate = estimateResources(architecture, report, { batchSize: 1 });
    expect(inferenceEstimate.batchSize).toBe(1);
    expect(inferenceEstimate.optimizerBytes).toBe(0);
    expect(inferenceEstimate.activationBytesPerBatch).toBe(256 * 4);
  });

  it('rejects invalid batch sizes', () => {
    const architecture = smallNet();
    const report = inferArchitecture(architecture);
    expect(() => estimateResources(architecture, report, { batchSize: 0 })).toThrow(RangeError);
    expect(() => estimateResources(architecture, report, { batchSize: 2.5 })).toThrow(RangeError);
  });
});

describe('checkResourceLimits', () => {
  it('accepts a small network', () => {
    const architecture = smallNet();
    const result = checkResourceLimits(architecture, inferArchitecture(architecture), {
      batchSize: 32,
      training: true,
    });
    expect(result.ok).toBe(true);
    expect(result.issues).toEqual([]);
  });

  it('rejects invalid architectures', () => {
    const architecture = makeArchitecture([inputNode(4, 4, 1), denseNode('fc', 3)]);
    const result = checkResourceLimits(architecture, inferArchitecture(architecture));
    expect(result.ok).toBe(false);
    expect(codes(result.issues)).toContain('error:RESOURCE_INVALID_ARCHITECTURE');
  });

  it('rejects architectures with too many layers', () => {
    const layers: LayerNode[] = [inputNode(4, 4, 1), convNode('c1', 2, 3, 1, 'same')];
    for (let i = 0; i < 31; i++) {
      layers.push(activationNode('relu', `relu${i}`));
    }
    const architecture = makeArchitecture(layers); // 33 layers
    const report = inferArchitecture(architecture);
    expect(report.ok).toBe(true);
    const result = checkResourceLimits(architecture, report);
    expect(result.ok).toBe(false);
    expect(codes(result.issues)).toEqual(['error:RESOURCE_TOO_MANY_LAYERS']);
  });

  it('rejects architectures with too many parameters', () => {
    const architecture = makeArchitecture([
      inputNode(28, 28, 1),
      flattenNode(),
      denseNode('fc', 4096),
    ]);
    const report = inferArchitecture(architecture);
    expect(report.ok).toBe(true);
    const result = checkResourceLimits(architecture, report);
    expect(result.ok).toBe(false);
    expect(codes(result.issues)).toEqual(['error:RESOURCE_TOO_MANY_PARAMS']);
    expect(result.estimate.totalParams).toBe(784 * 4096 + 4096);
  });

  it('rejects oversized inputs', () => {
    const architecture = makeArchitecture([inputNode(300, 300, 1)]);
    const report = inferArchitecture(architecture);
    expect(report.ok).toBe(true);
    const result = checkResourceLimits(architecture, report);
    expect(result.ok).toBe(false);
    expect(codes(result.issues)).toEqual(['error:RESOURCE_INPUT_TOO_LARGE']);
    expect(result.issues[0]?.layerId).toBe('input');
  });

  it('rejects too many channels and filters with the offending layer id', () => {
    const architecture = makeArchitecture([
      inputNode(16, 16, 1),
      convNode('big', 300, 1, 1, 'same'),
      flattenNode(),
      denseNode('fc', 2),
    ]);
    const report = inferArchitecture(architecture);
    expect(report.ok).toBe(true);
    const result = checkResourceLimits(architecture, report);
    expect(result.ok).toBe(false);
    expect(codes(result.issues)).toEqual([
      'error:RESOURCE_TOO_MANY_CHANNELS',
      'error:RESOURCE_TOO_MANY_FILTERS',
    ]);
    expect(result.issues.every((entry) => entry.layerId === 'big')).toBe(true);
  });

  it('rejects an activation that is too large per sample', () => {
    const architecture = makeArchitecture([
      inputNode(128, 128, 1),
      convNode('wide', 256, 1, 1, 'same'),
    ]);
    const report = inferArchitecture(architecture);
    expect(report.ok).toBe(true);
    const result = checkResourceLimits(architecture, report, { batchSize: 1 });
    expect(result.ok).toBe(false);
    expect(codes(result.issues)).toEqual(['error:RESOURCE_ACTIVATION_TOO_LARGE']);
    expect(result.issues[0]?.layerId).toBe('wide');
    expect(result.estimate.maxElementsPerSample).toBe(128 * 128 * 256);
  });

  it('rejects batch sizes above the limit', () => {
    const architecture = smallNet();
    const result = checkResourceLimits(architecture, inferArchitecture(architecture), {
      batchSize: 129,
      training: true,
    });
    expect(result.ok).toBe(false);
    expect(codes(result.issues)).toEqual(['error:RESOURCE_BATCH_TOO_LARGE']);
  });

  it('rejects batches whose activation budget exceeds the limit', () => {
    const architecture = makeArchitecture([
      inputNode(96, 96, 1),
      convNode('c1', 64, 3, 1, 'same'),
      flattenNode(),
      denseNode('fc', 2),
    ]);
    const report = inferArchitecture(architecture);
    expect(report.ok).toBe(true);
    const result = checkResourceLimits(architecture, report, { batchSize: 128, training: true });
    expect(result.ok).toBe(false);
    expect(codes(result.issues)).toEqual(['error:RESOURCE_ACTIVATION_BUDGET']);
    expect(result.estimate.activationBytesPerBatch).toBe(96 * 96 * 64 * 128 * 4);
  });

  it('warns (without failing) when the estimated im2col working set is heavy', () => {
    const architecture = makeArchitecture([
      inputNode(128, 128, 3),
      convNode('c1', 32, 3, 1, 'valid'),
      convNode('c2', 64, 3, 1, 'same'),
    ]);
    const report = inferArchitecture(architecture);
    expect(report.ok).toBe(true);
    const result = checkResourceLimits(architecture, report, { batchSize: 32, training: true });
    expect(codes(result.issues)).toEqual(['warning:RESOURCE_IM2COL_HEAVY']);
    expect(result.ok).toBe(true);
    expect(result.estimate.im2colBytesPerBatch).toBeGreaterThan(IM2COL_WARNING_BYTES);
    expect(result.estimate.im2colBytesPerBatch).toBe(32 * 126 * 126 * 9 * 32 * 4);
    expect(result.estimate.activationBytesPerBatch).toBeLessThanOrEqual(256 * 1024 * 1024);
  });

  it('honours custom limits', () => {
    const architecture = smallNet();
    const report = inferArchitecture(architecture);
    const result = checkResourceLimits(architecture, report, {
      limits: {
        maxLayers: 2,
        maxTotalParams: 100,
        maxElementsPerSample: 100,
        maxActivationBytesPerBatch: 100,
        maxBatchSize: 2,
        maxInputSide: 4,
        maxChannels: 2,
        maxFilters: 2,
      },
      batchSize: 4,
      training: true,
    });
    expect(result.ok).toBe(false);
    const found = codes(result.issues);
    for (const code of [
      'error:RESOURCE_TOO_MANY_LAYERS',
      'error:RESOURCE_TOO_MANY_PARAMS',
      'error:RESOURCE_INPUT_TOO_LARGE',
      'error:RESOURCE_TOO_MANY_CHANNELS',
      'error:RESOURCE_TOO_MANY_FILTERS',
      'error:RESOURCE_ACTIVATION_TOO_LARGE',
      'error:RESOURCE_BATCH_TOO_LARGE',
      'error:RESOURCE_ACTIVATION_BUDGET',
    ]) {
      expect(found, code).toContain(code);
    }
  });
});
