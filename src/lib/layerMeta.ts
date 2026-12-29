import type { LayerType } from '../types';

/**
 * Lightweight UI metadata for every layer type. Kept free of TensorFlow.js
 * imports so the app shell and landing page never pull the engine into the
 * main bundle. A test asserts labels stay in sync with the engine registry.
 */
export interface LayerMeta {
  type: LayerType;
  label: string;
  short: string;
  category:
    | 'Input'
    | 'Convolution'
    | 'Activations'
    | 'Pooling'
    | 'Regularization'
    | 'Shape'
    | 'Dense & Output';
  description: string;
}

export const LAYER_META: Record<LayerType, LayerMeta> = {
  input: {
    type: 'input',
    label: 'Input',
    short: 'IN',
    category: 'Input',
    description: 'Image tensor entering the network (height × width × channels).',
  },
  conv2d: {
    type: 'conv2d',
    label: 'Conv2D',
    short: 'CONV',
    category: 'Convolution',
    description: 'Slides learned kernels over the image to detect local features.',
  },
  relu: {
    type: 'relu',
    label: 'ReLU',
    short: 'RELU',
    category: 'Activations',
    description: 'Zeroes negative values and keeps positive activations.',
  },
  leakyRelu: {
    type: 'leakyRelu',
    label: 'Leaky ReLU',
    short: 'LRELU',
    category: 'Activations',
    description: 'Like ReLU, but keeps a small slope for negative values.',
  },
  sigmoid: {
    type: 'sigmoid',
    label: 'Sigmoid',
    short: 'SIG',
    category: 'Activations',
    description: 'Squashes every value into (0, 1).',
  },
  tanh: {
    type: 'tanh',
    label: 'Tanh',
    short: 'TANH',
    category: 'Activations',
    description: 'Squashes every value into (−1, 1).',
  },
  maxPool2d: {
    type: 'maxPool2d',
    label: 'Max Pool 2D',
    short: 'MAXP',
    category: 'Pooling',
    description: 'Takes the maximum in each window; shrinks maps and adds local invariance.',
  },
  avgPool2d: {
    type: 'avgPool2d',
    label: 'Average Pool 2D',
    short: 'AVGP',
    category: 'Pooling',
    description: 'Averages each window; padded cells are excluded from the divisor.',
  },
  batchNorm: {
    type: 'batchNorm',
    label: 'Batch Norm',
    short: 'BN',
    category: 'Regularization',
    description: 'Normalizes channels with batch statistics and learns a scale and shift.',
  },
  dropout: {
    type: 'dropout',
    label: 'Dropout',
    short: 'DROP',
    category: 'Regularization',
    description: 'Randomly zeroes activations during training; identity at inference.',
  },
  flatten: {
    type: 'flatten',
    label: 'Flatten',
    short: 'FLAT',
    category: 'Shape',
    description: 'Reshapes height × width × channels into one feature vector (NHWC order).',
  },
  dense: {
    type: 'dense',
    label: 'Dense',
    short: 'DENSE',
    category: 'Dense & Output',
    description: 'Fully connected layer: a weighted sum plus bias for every unit.',
  },
  softmax: {
    type: 'softmax',
    label: 'Softmax',
    short: 'SOFT',
    category: 'Dense & Output',
    description: 'Turns scores into probabilities that sum to 1.',
  },
};

export interface PaletteGroup {
  label: string;
  types: Exclude<LayerType, 'input'>[];
}

export const PALETTE_GROUPS: readonly PaletteGroup[] = [
  { label: 'Convolution', types: ['conv2d'] },
  { label: 'Activations', types: ['relu', 'leakyRelu', 'sigmoid', 'tanh'] },
  { label: 'Pooling', types: ['maxPool2d', 'avgPool2d'] },
  { label: 'Regularization', types: ['batchNorm', 'dropout'] },
  { label: 'Shape', types: ['flatten'] },
  { label: 'Dense & Output', types: ['dense', 'softmax'] },
];

/** CSS modifier suffix for a layer category badge. */
export function categoryClass(type: LayerType): string {
  switch (LAYER_META[type].category) {
    case 'Convolution':
      return 'cat-convolution';
    case 'Activations':
      return 'cat-activation';
    case 'Pooling':
      return 'cat-pooling';
    case 'Regularization':
      return 'cat-regularization';
    case 'Shape':
      return 'cat-shape';
    case 'Dense & Output':
      return 'cat-dense';
    case 'Input':
      return 'cat-input';
  }
}
