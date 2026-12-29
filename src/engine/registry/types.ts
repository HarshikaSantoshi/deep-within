import type * as tf from '@tensorflow/tfjs';
import type {
  BiasInitializer,
  KernelInitializer,
  LayerConfig,
  LayerDetail,
  LayerType,
  ParamKind,
  ReceptiveFieldInfo,
  TensorShape,
} from '../../types';
import { EngineError } from '../errors';

export type ForwardMode = 'train' | 'eval';

export type LayerCategory =
  | 'input'
  | 'convolution'
  | 'activation'
  | 'pooling'
  | 'regularization'
  | 'shape'
  | 'dense'
  | 'output';

export interface InferContext {
  /** Spatial size [height, width] of the network input image. */
  readonly inputSpatial: readonly [number, number];
  /** Receptive field of this layer's input tensor. */
  readonly receptiveField: ReceptiveFieldInfo;
}

export interface LayerInferOutcome {
  outputShape: TensorShape;
  receptiveField: ReceptiveFieldInfo;
}

export type ParamInit =
  | {
      readonly type: 'kernel';
      readonly initializer: KernelInitializer;
      readonly fanIn: number;
      readonly fanOut: number;
    }
  | { readonly type: 'bias'; readonly initializer: BiasInitializer }
  | { readonly type: 'constant'; readonly value: number };

export interface ParamSpec {
  readonly name: string;
  readonly kind: ParamKind;
  readonly shape: number[];
  readonly trainable: boolean;
  readonly init: ParamInit;
}

export interface ForwardContext {
  readonly mode: ForwardMode;
  readonly layerId: string;
  /** Deterministic uniform stream in [0, 1) for this layer and forward pass. */
  readonly random: () => number;
  /** Whether batch-norm moving statistics should be updated (train mode only). */
  readonly updateMovingStats: boolean;
  getParam(name: string): tf.Variable;
  /**
   * Optional diagnostics hook: only present when the caller requested layer
   * details. Layers report the exact masks/statistics they actually used.
   */
  readonly reportDetail?: (detail: LayerDetail) => void;
}

/**
 * Contract for every layer type. Definitions own shape inference, parameter
 * specs and the TF.js forward implementation so they cannot drift apart.
 */
export interface LayerDefinition<K extends LayerType> {
  readonly type: K;
  readonly label: string;
  readonly category: LayerCategory;
  infer(inputShape: TensorShape, config: LayerConfig<K>, ctx: InferContext): LayerInferOutcome;
  paramSpecs(inputShape: TensorShape, config: LayerConfig<K>): ParamSpec[];
  forward(x: tf.Tensor, config: LayerConfig<K>, ctx: ForwardContext): tf.Tensor;
}

export type LayerDefinitionMap = { [K in LayerType]: LayerDefinition<K> };

/** Fatal, user-facing shape/configuration error raised by `infer`. */
export class LayerInferenceError extends Error {
  readonly code: string;

  constructor(code: string, message: string) {
    super(message);
    this.name = 'LayerInferenceError';
    this.code = code;
  }
}

export function fail(code: string, message: string): never {
  throw new LayerInferenceError(code, message);
}

export function getParam(ctx: ForwardContext, name: string): tf.Variable {
  try {
    return ctx.getParam(name);
  } catch (error) {
    if (error instanceof EngineError) {
      throw error;
    }
    throw new EngineError('MISSING_PARAM', `Layer "${ctx.layerId}" is missing parameter "${name}".`, {
      layerId: ctx.layerId,
    });
  }
}

export function formatShape(shape: readonly number[]): string {
  return `[${shape.join(', ')}]`;
}

export function elementCount(shape: readonly number[]): number {
  return shape.reduce((total, dim) => total * dim, 1);
}

export function passthroughShape(shape: TensorShape): TensorShape {
  return shape.slice();
}
