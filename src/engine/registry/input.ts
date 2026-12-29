import type { LayerDefinition } from './types';
import { initialReceptiveField } from '../receptiveField';

export const inputDefinition: LayerDefinition<'input'> = {
  type: 'input',
  label: 'Input',
  category: 'input',

  infer(_inputShape, config) {
    return {
      outputShape: [config.height, config.width, config.channels],
      receptiveField: initialReceptiveField(),
    };
  },

  paramSpecs() {
    return [];
  },

  forward(x) {
    return x;
  },
};
