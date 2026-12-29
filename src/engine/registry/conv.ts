import * as tf from '@tensorflow/tfjs';
import { computeSpatialPadding } from '../padding';
import { applyKernelReceptiveField } from '../receptiveField';
import { fail, formatShape, getParam, type LayerDefinition, type ParamSpec } from './types';

export const conv2dDefinition: LayerDefinition<'conv2d'> = {
  type: 'conv2d',
  label: 'Conv2D',
  category: 'convolution',

  infer(inputShape, config, ctx) {
    if (inputShape.length !== 3) {
      fail(
        'CONV_REQUIRES_SPATIAL',
        `Conv2D requires a spatial [height, width, channels] input, received ${formatShape(inputShape)}.`,
      );
    }
    const [height, width] = inputShape as [number, number, number];
    const [kh, kw] = config.kernelSize;
    if (config.padding === 'valid' && (kh > height || kw > width)) {
      fail(
        'CONV_KERNEL_TOO_LARGE',
        `Conv2D kernel ${kh}×${kw} does not fit input ${height}×${width} with valid padding.`,
      );
    }
    const padding = computeSpatialPadding(
      [height, width],
      config.kernelSize,
      config.strides,
      config.padding,
    );
    const receptiveField = applyKernelReceptiveField(
      ctx.receptiveField,
      config.kernelSize,
      config.strides,
      [padding.padTop, padding.padLeft],
    );
    return {
      outputShape: [padding.outHeight, padding.outWidth, config.filters],
      receptiveField,
    };
  },

  paramSpecs(inputShape, config) {
    const inChannels = inputShape[2] ?? 0;
    const [kh, kw] = config.kernelSize;
    const specs: ParamSpec[] = [
      {
        name: 'kernel',
        kind: 'kernel',
        shape: [kh, kw, inChannels, config.filters],
        trainable: true,
        init: {
          type: 'kernel',
          initializer: config.kernelInitializer,
          fanIn: kh * kw * inChannels,
          fanOut: kh * kw * config.filters,
        },
      },
    ];
    if (config.useBias) {
      specs.push({
        name: 'bias',
        kind: 'bias',
        shape: [config.filters],
        trainable: true,
        init: { type: 'bias', initializer: config.biasInitializer },
      });
    }
    return specs;
  },

  forward(x, config, ctx) {
    const kernel = getParam(ctx, 'kernel') as unknown as tf.Tensor4D;
    const conv = tf.conv2d(
      x as tf.Tensor4D,
      kernel,
      [config.strides[0], config.strides[1]],
      config.padding,
    );
    if (!config.useBias) {
      return conv;
    }
    const bias = getParam(ctx, 'bias');
    return tf.add(conv, tf.reshape(bias, [1, 1, 1, config.filters]));
  },
};
