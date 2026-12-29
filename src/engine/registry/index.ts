import type * as tf from '@tensorflow/tfjs';
import type { LayerNode, LayerType, TensorShape } from '../../types';
import { inputDefinition } from './input';
import { conv2dDefinition } from './conv';
import { leakyReluDefinition, reluDefinition, sigmoidDefinition, tanhDefinition } from './activations';
import { avgPool2dDefinition, maxPool2dDefinition } from './pooling';
import { batchNormDefinition, dropoutDefinition } from './normalization';
import { denseDefinition, flattenDefinition, softmaxDefinition } from './head';
import type {
  ForwardContext,
  InferContext,
  LayerDefinition,
  LayerDefinitionMap,
  LayerInferOutcome,
  ParamSpec,
} from './types';

export const LAYER_DEFINITIONS: LayerDefinitionMap = {
  input: inputDefinition,
  conv2d: conv2dDefinition,
  relu: reluDefinition,
  leakyRelu: leakyReluDefinition,
  sigmoid: sigmoidDefinition,
  tanh: tanhDefinition,
  maxPool2d: maxPool2dDefinition,
  avgPool2d: avgPool2dDefinition,
  batchNorm: batchNormDefinition,
  dropout: dropoutDefinition,
  flatten: flattenDefinition,
  dense: denseDefinition,
  softmax: softmaxDefinition,
};

export function getLayerDefinition<K extends LayerType>(type: K): LayerDefinition<K> {
  return LAYER_DEFINITIONS[type];
}

/**
 * Registry dispatch helpers. The node's `type` selects the definition whose
 * config schema matches that node, so the correlated config is sound at
 * runtime; the cast only bridges TypeScript's inability to correlate the two
 * union members.
 */
function definitionForNode(node: LayerNode): LayerDefinition<LayerType> {
  return LAYER_DEFINITIONS[node.type] as LayerDefinition<LayerType>;
}

export function inferLayerNode(
  node: LayerNode,
  inputShape: TensorShape,
  ctx: InferContext,
): LayerInferOutcome {
  return definitionForNode(node).infer(inputShape, node.config, ctx);
}

export function paramSpecsForNode(node: LayerNode, inputShape: TensorShape): ParamSpec[] {
  return definitionForNode(node).paramSpecs(inputShape, node.config);
}

export function forwardLayerNode(node: LayerNode, x: tf.Tensor, ctx: ForwardContext): tf.Tensor {
  return definitionForNode(node).forward(x, node.config, ctx);
}

export * from './types';
export { LAYER_DEFINITIONS as definitions };
