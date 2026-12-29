import type { Architecture } from '../types';

export function lossIssue(model:Architecture){
  if (model.layers.slice(0,-1).some(n=>n.type==='softmax')) return 'For classification use at most one Softmax, at the end.';
  const final=model.layers.at(-1)?.type==='softmax'?model.layers.at(-2):model.layers.at(-1);
  if (final?.type==='sigmoid' || final?.type==='tanh')
    return 'Categorical cross-entropy requires class logits, optionally followed by Softmax. Remove the bounded output activation.';
}
