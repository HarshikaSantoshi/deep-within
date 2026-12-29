import * as tf from '@tensorflow/tfjs';
import type { LayerDefinition } from './types';

function activationDefinition<K extends 'relu' | 'sigmoid' | 'tanh'>(
  type: K,
  label: string,
  apply: (x: tf.Tensor) => tf.Tensor,
): LayerDefinition<K> {
  return {
    type,
    label,
    category: 'activation',

    infer(inputShape, _config, ctx) {
      return {
        outputShape: inputShape.slice(),
        receptiveField: ctx.receptiveField,
      };
    },

    paramSpecs() {
      return [];
    },

    forward(x) {
      return apply(x);
    },
  };
}

export const reluDefinition = activationDefinition('relu', 'ReLU', (x) => tf.relu(x));

export const sigmoidDefinition = activationDefinition('sigmoid', 'Sigmoid', (x) => tf.sigmoid(x));

export const tanhDefinition = activationDefinition('tanh', 'Tanh', (x) => tf.tanh(x));

export const leakyReluDefinition: LayerDefinition<'leakyRelu'> = {
  type: 'leakyRelu',
  label: 'Leaky ReLU',
  category: 'activation',

  infer(inputShape, _config, ctx) {
    return {
      outputShape: inputShape.slice(),
      receptiveField: ctx.receptiveField,
    };
  },

  paramSpecs() {
    return [];
  },

  forward(x, config) {
    return tf.leakyRelu(x, config.alpha);
  },
};
