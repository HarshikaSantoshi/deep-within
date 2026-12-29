import * as tf from '@tensorflow/tfjs';
import { globalReceptiveField } from '../receptiveField';
import { fail, formatShape, getParam, type LayerDefinition, type ParamSpec } from './types';

export const flattenDefinition: LayerDefinition<'flatten'> = {
  type: 'flatten',
  label: 'Flatten',
  category: 'shape',

  infer(inputShape, _config, ctx) {
    if (inputShape.length !== 3) {
      fail(
        'FLATTEN_REQUIRES_SPATIAL',
        `Flatten requires a spatial [height, width, channels] input, received ${formatShape(inputShape)}.`,
      );
    }
    const [height, width, channels] = inputShape as [number, number, number];
    return {
      outputShape: [height * width * channels],
      receptiveField: globalReceptiveField(ctx.inputSpatial),
    };
  },

  paramSpecs() {
    return [];
  },

  forward(x) {
    const shape = x.shape;
    const features = (shape[1] ?? 0) * (shape[2] ?? 0) * (shape[3] ?? 0);
    return tf.reshape(x, [-1, features]);
  },
};

export const denseDefinition: LayerDefinition<'dense'> = {
  type: 'dense',
  label: 'Dense',
  category: 'dense',

  infer(inputShape, config, ctx) {
    if (inputShape.length !== 1) {
      fail(
        'DENSE_REQUIRES_FLAT',
        `Dense requires a flat [features] input, received ${formatShape(inputShape)}. Add a Flatten layer first.`,
      );
    }
    return {
      outputShape: [config.units],
      receptiveField: ctx.receptiveField,
    };
  },

  paramSpecs(inputShape, config) {
    const inFeatures = inputShape[0] ?? 0;
    const specs: ParamSpec[] = [
      {
        name: 'kernel',
        kind: 'kernel',
        shape: [inFeatures, config.units],
        trainable: true,
        init: {
          type: 'kernel',
          initializer: config.kernelInitializer,
          fanIn: inFeatures,
          fanOut: config.units,
        },
      },
    ];
    if (config.useBias) {
      specs.push({
        name: 'bias',
        kind: 'bias',
        shape: [config.units],
        trainable: true,
        init: { type: 'bias', initializer: config.biasInitializer },
      });
    }
    return specs;
  },

  forward(x, config, ctx) {
    const kernel = getParam(ctx, 'kernel') as unknown as tf.Tensor2D;
    const output = tf.matMul(x as tf.Tensor2D, kernel);
    if (!config.useBias) {
      return output;
    }
    return tf.add(output, getParam(ctx, 'bias'));
  },
};

export const softmaxDefinition: LayerDefinition<'softmax'> = {
  type: 'softmax',
  label: 'Softmax',
  category: 'output',

  infer(inputShape, _config, ctx) {
    return { outputShape: inputShape.slice(), receptiveField: ctx.receptiveField };
  },

  paramSpecs() {
    return [];
  },

  forward(x) {
    return tf.softmax(x, -1);
  },
};
