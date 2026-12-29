import { describe, expect, it } from 'vitest';
import { inferArchitecture } from './shapeInference';
import {
  activationNode,
  avgPoolNode,
  bnNode,
  convNode,
  denseNode,
  dropoutNode,
  flattenNode,
  inputNode,
  makeArchitecture,
  maxPoolNode,
  softmaxNode,
} from './testUtils';
import type { Architecture, ShapeReport } from '../types';

function layerById(report: ShapeReport, id: string) {
  return report.layers.find((layer) => layer.layerId === id);
}

describe('inferArchitecture — valid networks', () => {
  it('computes LeNet-5 shapes, parameter counts and receptive fields', () => {
    const architecture = makeArchitecture([
      inputNode(32, 32, 1),
      convNode('conv1', 6, 5, 1, 'valid', true),
      avgPoolNode('pool1', 2, 2, 'valid'),
      convNode('conv2', 16, 5, 1, 'valid', true),
      avgPoolNode('pool2', 2, 2, 'valid'),
      flattenNode(),
      denseNode('fc1', 120),
      denseNode('fc2', 84),
      denseNode('fc3', 10),
      softmaxNode(),
    ]);

    const report = inferArchitecture(architecture);
    expect(report.ok).toBe(true);
    expect(report.issues).toEqual([]);
    expect(report.outputShape).toEqual([10]);

    expect(layerById(report, 'input')).toMatchObject({
      outputShape: [32, 32, 1],
      params: { trainable: 0, nonTrainable: 0 },
      receptiveField: { scope: 'spatial', size: [1, 1], jump: [1, 1], center: [0, 0] },
    });
    expect(layerById(report, 'conv1')).toMatchObject({
      inputShape: [32, 32, 1],
      outputShape: [28, 28, 6],
      params: { trainable: 156, nonTrainable: 0 },
      receptiveField: { scope: 'spatial', size: [5, 5], jump: [1, 1], center: [2, 2] },
    });
    expect(layerById(report, 'pool1')).toMatchObject({
      outputShape: [14, 14, 6],
      params: { trainable: 0, nonTrainable: 0 },
      receptiveField: { scope: 'spatial', size: [6, 6], jump: [2, 2], center: [2.5, 2.5] },
    });
    expect(layerById(report, 'conv2')).toMatchObject({
      outputShape: [10, 10, 16],
      params: { trainable: 2416, nonTrainable: 0 },
      receptiveField: { scope: 'spatial', size: [14, 14], jump: [2, 2], center: [6.5, 6.5] },
    });
    expect(layerById(report, 'pool2')).toMatchObject({
      outputShape: [5, 5, 16],
      receptiveField: { scope: 'spatial', size: [16, 16], jump: [4, 4], center: [7.5, 7.5] },
    });
    expect(layerById(report, 'flatten')).toMatchObject({
      inputShape: [5, 5, 16],
      outputShape: [400],
      receptiveField: { scope: 'global', size: [32, 32] },
    });
    expect(layerById(report, 'fc1')).toMatchObject({
      inputShape: [400],
      outputShape: [120],
      params: { trainable: 48_120, nonTrainable: 0 },
      receptiveField: { scope: 'global', size: [32, 32] },
    });
    expect(layerById(report, 'fc2')).toMatchObject({
      outputShape: [84],
      params: { trainable: 10_164, nonTrainable: 0 },
    });
    expect(layerById(report, 'fc3')).toMatchObject({
      outputShape: [10],
      params: { trainable: 850, nonTrainable: 0 },
    });
    expect(layerById(report, 'softmax')).toMatchObject({
      outputShape: [10],
      params: { trainable: 0, nonTrainable: 0 },
    });

    // Classic LeNet-5 parameter total.
    expect(report.totals).toEqual({ trainable: 61_706, nonTrainable: 0 });
  });

  it('counts Batch Norm parameters for every center/scale combination', () => {
    const cases = [
      { config: { center: true, scale: true }, trainable: 8, nonTrainable: 8 },
      { config: { center: true, scale: false }, trainable: 4, nonTrainable: 8 },
      { config: { center: false, scale: true }, trainable: 4, nonTrainable: 8 },
      { config: { center: false, scale: false }, trainable: 0, nonTrainable: 8 },
    ];
    for (const entry of cases) {
      const report = inferArchitecture(
        makeArchitecture([inputNode(8, 8, 3), convNode('c1', 4, 3, 1, 'same'), bnNode('bn', entry.config)]),
      );
      expect(report.ok).toBe(true);
      expect(layerById(report, 'bn')?.params).toEqual({
        trainable: entry.trainable,
        nonTrainable: entry.nonTrainable,
      });
      // 3×3×3×4 + 4 bias = 112
      expect(report.totals.trainable).toBe(112 + entry.trainable);
      expect(report.totals.nonTrainable).toBe(entry.nonTrainable);
    }
  });

  it('supports every layer type in one stack and preserves receptive fields through elementwise layers', () => {
    const architecture = makeArchitecture([
      inputNode(12, 10, 3),
      convNode('conv', 4, 3, 1, 'same'),
      activationNode('relu'),
      activationNode('leakyRelu'),
      activationNode('sigmoid'),
      activationNode('tanh'),
      maxPoolNode('maxpool', 2, 2, 'valid'),
      avgPoolNode('avgpool', 2, 2, 'valid'),
      bnNode('bn'),
      dropoutNode('drop', 0.25),
      flattenNode(),
      denseNode('dense', 6, false),
      softmaxNode(),
    ]);

    const report = inferArchitecture(architecture);
    expect(report.ok).toBe(true);
    expect(report.layers).toHaveLength(architecture.layers.length);

    const convRf = layerById(report, 'conv')?.receptiveField;
    for (const id of ['relu', 'leakyRelu', 'sigmoid', 'tanh']) {
      expect(layerById(report, id)?.receptiveField).toEqual(convRf);
    }
    // 12×10 → maxpool 6×5 → avgpool 3×2
    expect(layerById(report, 'maxpool')?.outputShape).toEqual([6, 5, 4]);
    expect(layerById(report, 'avgpool')?.outputShape).toEqual([3, 2, 4]);
    expect(layerById(report, 'bn')?.outputShape).toEqual([3, 2, 4]);
    expect(layerById(report, 'drop')?.outputShape).toEqual([3, 2, 4]);
    expect(layerById(report, 'flatten')?.outputShape).toEqual([24]);
    expect(layerById(report, 'dense')).toMatchObject({
      outputShape: [6],
      params: { trainable: 24 * 6, nonTrainable: 0 },
      receptiveField: { scope: 'global', size: [12, 10] },
    });
    // conv: 3*3*3*4 + 4 = 112; bn: 4 + 4 trainable, 8 non-trainable
    expect(report.totals).toEqual({ trainable: 112 + 8 + 144, nonTrainable: 8 });
  });

  it('uses asymmetric same padding for output shapes and receptive-field centers', () => {
    const report = inferArchitecture(
      makeArchitecture([inputNode(5, 4, 1), convNode('conv', 2, [3, 2], [2, 1], 'same')]),
    );
    expect(report.ok).toBe(true);
    // height: 5, k3, s2 → out 3, padBefore 1; width: 4, k2, s1 → out 4, padBefore 0
    expect(layerById(report, 'conv')?.outputShape).toEqual([3, 4, 2]);
    // RF: height center 0 + (1 - 1) * 1 = 0; width center 0 + (0.5 - 0) * 1 = 0.5
    expect(layerById(report, 'conv')?.receptiveField).toEqual({
      scope: 'spatial',
      size: [3, 2],
      jump: [2, 1],
      center: [0, 0.5],
    });
  });

  it('allows softmax on a spatial tensor and treats it as elementwise along the last axis', () => {
    const report = inferArchitecture(
      makeArchitecture([inputNode(4, 4, 3), softmaxNode(), convNode('conv', 2, 1, 1, 'valid')]),
    );
    expect(report.ok).toBe(true);
    expect(layerById(report, 'softmax')?.outputShape).toEqual([4, 4, 3]);
    expect(report.issues.map((entry) => entry.code)).toEqual(['SOFTMAX_NOT_LAST']);
    expect(report.issues[0]).toMatchObject({ severity: 'warning', layerId: 'softmax' });
    expect(layerById(report, 'conv')?.outputShape).toEqual([4, 4, 2]);
  });
});

describe('inferArchitecture — invalid architectures', () => {
  it('requires the first layer to be the input layer', () => {
    const report = inferArchitecture(makeArchitecture([convNode('conv', 4, 3, 1, 'same'), flattenNode()]));
    expect(report.ok).toBe(false);
    expect(report.layers).toEqual([]);
    expect(report.outputShape).toBeNull();
    expect(report.issues[0]).toMatchObject({ code: 'INPUT_REQUIRED', severity: 'error', layerId: 'conv' });
  });

  it('rejects an empty layer list defensively', () => {
    const report = inferArchitecture({ ...makeArchitecture([]), layers: [] } as Architecture);
    expect(report.ok).toBe(false);
    expect(report.issues[0]?.code).toBe('EMPTY_ARCHITECTURE');
  });

  it('rejects a second input layer', () => {
    const report = inferArchitecture(
      makeArchitecture([inputNode(8, 8, 1), convNode('conv', 2, 3, 1, 'same'), inputNode(8, 8, 1, 'input2')]),
    );
    expect(report.ok).toBe(false);
    expect(report.layers.map((layer) => layer.layerId)).toEqual(['input', 'conv']);
    expect(report.issues[0]).toMatchObject({
      code: 'UNEXPECTED_INPUT',
      layerId: 'input2',
      severity: 'error',
    });
    expect(report.outputShape).toBeNull();
  });

  it('rejects duplicate layer ids and stops there', () => {
    const report = inferArchitecture(
      makeArchitecture([
        inputNode(8, 8, 1),
        convNode('conv', 2, 3, 1, 'same'),
        convNode('conv', 4, 3, 1, 'same'),
        flattenNode(),
      ]),
    );
    expect(report.ok).toBe(false);
    expect(report.layers.map((layer) => layer.layerId)).toEqual(['input', 'conv']);
    expect(report.issues[0]).toMatchObject({ code: 'DUPLICATE_LAYER_ID', layerId: 'conv' });
    // Totals only include the successfully inferred layers.
    expect(report.totals.trainable).toBe(1 * 3 * 3 * 2 + 2);
  });

  it('rejects Conv2D on a flat tensor', () => {
    const report = inferArchitecture(
      makeArchitecture([inputNode(4, 4, 1), flattenNode(), convNode('conv', 2, 1, 1, 'valid')]),
    );
    expect(report.ok).toBe(false);
    expect(report.layers.map((layer) => layer.layerId)).toEqual(['input', 'flatten']);
    expect(report.issues[0]).toMatchObject({ code: 'CONV_REQUIRES_SPATIAL', layerId: 'conv' });
  });

  it('rejects kernels and pooling windows that do not fit with valid padding', () => {
    const convReport = inferArchitecture(
      makeArchitecture([inputNode(2, 2, 1), convNode('conv', 4, 3, 1, 'valid')]),
    );
    expect(convReport.ok).toBe(false);
    expect(convReport.issues[0]).toMatchObject({ code: 'CONV_KERNEL_TOO_LARGE', layerId: 'conv' });
    expect(convReport.layers.map((layer) => layer.layerId)).toEqual(['input']);

    const poolReport = inferArchitecture(
      makeArchitecture([inputNode(2, 2, 1), maxPoolNode('pool', 3, 1, 'valid')]),
    );
    expect(poolReport.ok).toBe(false);
    expect(poolReport.issues[0]).toMatchObject({ code: 'POOL_KERNEL_TOO_LARGE', layerId: 'pool' });
  });

  it('rejects Dense on a spatial tensor and Flatten on a flat tensor', () => {
    const denseReport = inferArchitecture(makeArchitecture([inputNode(4, 4, 1), denseNode('fc', 3)]));
    expect(denseReport.ok).toBe(false);
    expect(denseReport.issues[0]).toMatchObject({ code: 'DENSE_REQUIRES_FLAT', layerId: 'fc' });

    const flattenReport = inferArchitecture(
      makeArchitecture([inputNode(4, 4, 1), flattenNode('f1'), flattenNode('f2')]),
    );
    expect(flattenReport.ok).toBe(false);
    expect(flattenReport.issues[0]).toMatchObject({
      code: 'FLATTEN_REQUIRES_SPATIAL',
      layerId: 'f2',
    });
  });

  it('rejects pooling on a flat tensor', () => {
    const report = inferArchitecture(
      makeArchitecture([inputNode(4, 4, 1), flattenNode(), avgPoolNode('pool', 2, 2, 'valid')]),
    );
    expect(report.ok).toBe(false);
    expect(report.issues[0]).toMatchObject({ code: 'POOL_REQUIRES_SPATIAL', layerId: 'pool' });
  });

  it('stops inference at the first error and reports outputShape as null', () => {
    const report = inferArchitecture(
      makeArchitecture([
        inputNode(4, 4, 1),
        convNode('conv1', 2, 3, 1, 'valid'),
        convNode('conv2', 2, 5, 1, 'valid'), // 2×2 input, 5×5 kernel → error
        flattenNode(),
        denseNode('fc', 2),
        softmaxNode(),
      ]),
    );
    expect(report.ok).toBe(false);
    expect(report.layers.map((layer) => layer.layerId)).toEqual(['input', 'conv1']);
    expect(report.issues).toHaveLength(1);
    expect(report.issues[0]).toMatchObject({ code: 'CONV_KERNEL_TOO_LARGE', layerId: 'conv2' });
    expect(report.outputShape).toBeNull();
  });
});
