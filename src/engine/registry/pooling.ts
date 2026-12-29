import * as tf from '@tensorflow/tfjs';
import type { PaddingMode } from '../../types';
import { computeSpatialPadding } from '../padding';
import { applyKernelReceptiveField } from '../receptiveField';
import { fail, formatShape, type LayerDefinition } from './types';

/**
 * Average pooling with TensorFlow/Keras `same` semantics (padded cells are
 * excluded from the divisor) implemented with explicit padding and a valid
 * mask. TF.js's own `avgPool` forward matches these semantics, but its `same`
 * gradient does not account for the reduced divisor at borders, so the
 * engine builds the operation from differentiable primitives instead:
 *
 *   out = sum_pool(pad(x)) / count_pool(pad(ones))
 *
 * `count` depends only on the shape, not on the data, so the gradient w.r.t.
 * valid inputs is exactly 1 / (number of valid cells in the window).
 */
function averagePoolForward(
  x: tf.Tensor4D,
  window: readonly [number, number],
  strides: readonly [number, number],
  padding: PaddingMode,
): tf.Tensor {
  const stridePair: [number, number] = [strides[0], strides[1]];
  const windowPair: [number, number] = [window[0], window[1]];
  if (padding === 'valid') {
    return tf.avgPool(x, windowPair, stridePair, 'valid');
  }
  const height = x.shape[1] ?? 0;
  const width = x.shape[2] ?? 0;
  const pad = computeSpatialPadding([height, width], window, strides, 'same');
  const paddings: Array<[number, number]> = [
    [0, 0],
    [pad.padTop, pad.padBottom],
    [pad.padLeft, pad.padRight],
    [0, 0],
  ];
  const windowArea = window[0] * window[1];
  const padded = tf.pad(x, paddings) as tf.Tensor4D;
  const sums = tf.mul(tf.avgPool(padded, windowPair, stridePair, 'valid'), windowArea);
  const ones = tf.ones([1, height, width, 1], 'float32');
  const paddedOnes = tf.pad(ones, paddings) as tf.Tensor4D;
  const counts = tf.mul(tf.avgPool(paddedOnes, windowPair, stridePair, 'valid'), windowArea);
  return tf.div(sums, counts);
}

function poolDefinition<K extends 'maxPool2d' | 'avgPool2d'>(
  type: K,
  label: string,
  kind: 'max' | 'avg',
): LayerDefinition<K> {
  return {
    type,
    label,
    category: 'pooling',

    infer(inputShape, config, ctx) {
      if (inputShape.length !== 3) {
        fail(
          'POOL_REQUIRES_SPATIAL',
          `${label} requires a spatial [height, width, channels] input, received ${formatShape(inputShape)}.`,
        );
      }
      const [height, width, channels] = inputShape as [number, number, number];
      const [ph, pw] = config.poolSize;
      if (config.padding === 'valid' && (ph > height || pw > width)) {
        fail(
          'POOL_KERNEL_TOO_LARGE',
          `${label} window ${ph}×${pw} does not fit input ${height}×${width} with valid padding.`,
        );
      }
      const padding = computeSpatialPadding(
        [height, width],
        config.poolSize,
        config.strides,
        config.padding,
      );
      const receptiveField = applyKernelReceptiveField(
        ctx.receptiveField,
        config.poolSize,
        config.strides,
        [padding.padTop, padding.padLeft],
      );
      return {
        outputShape: [padding.outHeight, padding.outWidth, channels],
        receptiveField,
      };
    },

    paramSpecs() {
      return [];
    },

    forward(x, config) {
      const x4d = x as tf.Tensor4D;
      const window: [number, number] = [config.poolSize[0], config.poolSize[1]];
      const strides: [number, number] = [config.strides[0], config.strides[1]];
      return kind === 'max'
        ? tf.maxPool(x4d, window, strides, config.padding)
        : averagePoolForward(x4d, window, strides, config.padding);
    },
  };
}

export const maxPool2dDefinition = poolDefinition('maxPool2d', 'Max Pool 2D', 'max');
export const avgPool2dDefinition = poolDefinition('avgPool2d', 'Average Pool 2D', 'avg');
