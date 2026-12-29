import { describe, expect, it } from 'vitest';
import {
  formatBytes,
  formatInt,
  formatMs,
  formatParam,
  formatReceptiveField,
  formatReceptiveFieldShort,
  formatShape,
  formatShapeCompact,
  layerConfigSummary,
  slugify,
  totalElements,
} from './format';
import { createLayerNode, createInputLayer } from './layerDefaults';

describe('number formatting', () => {
  it('formats integers with thousands separators', () => {
    expect(formatInt(0)).toBe('0');
    expect(formatInt(11642)).toBe('11,642');
    expect(formatInt(61706.4)).toBe('61,706');
  });

  it('formats parameters compactly and handles edge values', () => {
    expect(formatParam(0.1)).toBe('0.1');
    expect(formatParam(-0.5)).toBe('-0.5');
    expect(formatParam(1.23456)).toBe('1.2346');
    expect(formatParam(-0)).toBe('0');
    expect(formatParam(0.0000123)).toBe('1.2e-5');
    expect(formatParam(Number.NaN)).toBe('NaN');
    expect(formatParam(Number.POSITIVE_INFINITY)).toBe('Infinity');
  });

  it('formats durations across scales', () => {
    expect(formatMs(0.123)).toBe('0.12 ms');
    expect(formatMs(6.24)).toBe('6.24 ms');
    expect(formatMs(42.6)).toBe('42.6 ms');
    expect(formatMs(119.4)).toBe('119 ms');
    expect(formatMs(1500)).toBe('1.50 s');
    expect(formatMs(Number.NaN)).toBe('—');
  });

  it('formats byte estimates', () => {
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(4096)).toBe('4.0 KB');
    expect(formatBytes(130_056)).toBe('127 KB');
    expect(formatBytes(1024 * 1024 * 12.5)).toBe('12.5 MB');
    expect(formatBytes(-1)).toBe('—');
  });
});

describe('shape and receptive-field formatting', () => {
  it('formats spatial and flat shapes', () => {
    expect(formatShape([32, 32, 3])).toBe('32 × 32 × 3');
    expect(formatShape([1024])).toBe('1,024');
    expect(formatShape([4, 4])).toBe('4 × 4');
    expect(formatShapeCompact([32, 32, 3])).toBe('32×32×3');
    expect(formatShapeCompact([1024])).toBe('1,024');
  });

  it('formats spatial and global receptive fields', () => {
    expect(
      formatReceptiveField({ scope: 'spatial', size: [5, 5], jump: [1, 1], center: [2, 2] }),
    ).toBe('5 × 5 px · jump 1 · center (2, 2)');
    expect(
      formatReceptiveField({ scope: 'spatial', size: [6, 6], jump: [2, 2], center: [2.5, 2.5] }),
    ).toBe('6 × 6 px · jump 2 · center (2.5, 2.5)');
    expect(formatReceptiveField({ scope: 'global', size: [32, 32] })).toBe('Global · full 32 × 32 px');
    expect(formatReceptiveField(null)).toBe('—');
    expect(formatReceptiveFieldShort({ scope: 'spatial', size: [7, 7], jump: [2, 2], center: [0, 0] })).toBe('RF 7×7');
    expect(formatReceptiveFieldShort({ scope: 'global', size: [32, 32] })).toBe('RF global');
    expect(formatReceptiveFieldShort(undefined)).toBe('RF —');
  });
});

describe('layer summaries and helpers', () => {
  it('summarises layer configuration for cards', () => {
    expect(layerConfigSummary(createInputLayer(28, 28, 1))).toBe('28 × 28 × 1 image input');
    const conv = createLayerNode('conv2d', [createInputLayer(32, 32, 3)]);
    expect(layerConfigSummary(conv)).toBe('8 filters · 3×3 · same · stride 1');
    if (conv.type === 'conv2d') {
      conv.config.strides = [2, 1];
      conv.config.useBias = false;
      conv.config.padding = 'valid';
      expect(layerConfigSummary(conv)).toBe('8 filters · 3×3 · valid · stride 2×1 · no bias');
    }
    const pool = createLayerNode('avgPool2d', []);
    expect(layerConfigSummary(pool)).toBe('2×2 window · valid · stride 2');
    const dense = createLayerNode('dense', []);
    expect(layerConfigSummary(dense)).toBe('10 units');
    const dropout = createLayerNode('dropout', []);
    expect(layerConfigSummary(dropout)).toBe('rate 0.25 · training only');
    const bn = createLayerNode('batchNorm', []);
    expect(layerConfigSummary(bn)).toContain('momentum 0.99');
    const leaky = createLayerNode('leakyRelu', []);
    expect(layerConfigSummary(leaky)).toContain('α = 0.1');
    expect(layerConfigSummary(createLayerNode('relu', []))).toBe('max(0, x)');
    expect(layerConfigSummary(createLayerNode('flatten', []))).toBe('NHWC → feature vector');
    expect(layerConfigSummary(createLayerNode('softmax', []))).toBe('softmax over last axis');
  });

  it('slugifies names and counts tensor elements', () => {
    expect(slugify('Starter CNN')).toBe('starter-cnn');
    expect(slugify('  LeNet-5 (Classic)  ')).toBe('lenet-5-classic');
    expect(slugify('***')).toBe('architecture');
    expect(totalElements([32, 32, 3])).toBe(3072);
    expect(totalElements([1024])).toBe(1024);
  });
});
