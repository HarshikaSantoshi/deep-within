import { z } from 'zod';

/**
 * Layer schema definitions. These zod schemas are the single source of truth
 * for layer configuration types — TypeScript types are inferred from them so
 * runtime validation (imports, persistence, codegen) and compile-time types
 * can never drift apart.
 *
 * Semantic constraints that depend on neighbouring layers (channel counts,
 * spatial sizes, flatten dimensions, ordering) are enforced by the shape
 * inference engine, not here.
 */

export const paddingModeSchema = z.enum(['valid', 'same']);
export type PaddingMode = z.infer<typeof paddingModeSchema>;

export const kernelInitializerSchema = z.enum([
  'glorotUniform',
  'glorotNormal',
  'heNormal',
  'heUniform',
  'lecunNormal',
  'randomNormal',
]);
export type KernelInitializer = z.infer<typeof kernelInitializerSchema>;

export const biasInitializerSchema = z.enum(['zeros', 'randomNormal']);
export type BiasInitializer = z.infer<typeof biasInitializerSchema>;

const layerIdSchema = z
  .string()
  .min(1)
  .max(64)
  .regex(/^[A-Za-z0-9][A-Za-z0-9_-]*$/, 'Layer ids may contain letters, digits, "_" and "-".');

const layerNameSchema = z.string().trim().min(1).max(80);

const kernelSizeSchema = z.tuple([
  z.number().int().min(1).max(11),
  z.number().int().min(1).max(11),
]);

const strideSchema = z.tuple([
  z.number().int().min(1).max(8),
  z.number().int().min(1).max(8),
]);

const poolSizeSchema = z.tuple([
  z.number().int().min(1).max(16),
  z.number().int().min(1).max(16),
]);

const emptyConfigSchema = z.strictObject({});

/* ------------------------------------------------------------------ */
/* Per-layer config schemas                                            */
/* ------------------------------------------------------------------ */

export const inputConfigSchema = z.strictObject({
  height: z.number().int().min(1).max(512),
  width: z.number().int().min(1).max(512),
  channels: z.union([z.literal(1), z.literal(3)]),
});

export const conv2dConfigSchema = z.strictObject({
  filters: z.number().int().min(1).max(512),
  kernelSize: kernelSizeSchema,
  strides: strideSchema,
  padding: paddingModeSchema,
  useBias: z.boolean(),
  kernelInitializer: kernelInitializerSchema,
  biasInitializer: biasInitializerSchema,
});

export const leakyReluConfigSchema = z.strictObject({
  alpha: z.number().min(0).max(1),
});

export const pool2dConfigSchema = z.strictObject({
  poolSize: poolSizeSchema,
  strides: z.tuple([
    z.number().int().min(1).max(16),
    z.number().int().min(1).max(16),
  ]),
  padding: paddingModeSchema,
});

export const batchNormConfigSchema = z.strictObject({
  momentum: z.number().min(0).max(0.999),
  epsilon: z.number().min(1e-8).max(1e-2),
  center: z.boolean(),
  scale: z.boolean(),
});

export const dropoutConfigSchema = z.strictObject({
  rate: z.number().min(0).max(0.9),
});

export const denseConfigSchema = z.strictObject({
  units: z.number().int().min(1).max(4096),
  useBias: z.boolean(),
  kernelInitializer: kernelInitializerSchema,
  biasInitializer: biasInitializerSchema,
});

/* ------------------------------------------------------------------ */
/* Layer nodes                                                         */
/* ------------------------------------------------------------------ */

export const layerTypeSchema = z.enum([
  'input',
  'conv2d',
  'relu',
  'leakyRelu',
  'sigmoid',
  'tanh',
  'maxPool2d',
  'avgPool2d',
  'batchNorm',
  'dropout',
  'flatten',
  'dense',
  'softmax',
]);
export type LayerType = z.infer<typeof layerTypeSchema>;

function nodeSchema<T extends LayerType, C extends z.ZodType>(type: T, config: C) {
  return z.strictObject({
    id: layerIdSchema,
    type: z.literal(type),
    name: layerNameSchema,
    config,
  });
}

export const inputLayerSchema = nodeSchema('input', inputConfigSchema);
export const conv2dLayerSchema = nodeSchema('conv2d', conv2dConfigSchema);
export const reluLayerSchema = nodeSchema('relu', emptyConfigSchema);
export const leakyReluLayerSchema = nodeSchema('leakyRelu', leakyReluConfigSchema);
export const sigmoidLayerSchema = nodeSchema('sigmoid', emptyConfigSchema);
export const tanhLayerSchema = nodeSchema('tanh', emptyConfigSchema);
export const maxPool2dLayerSchema = nodeSchema('maxPool2d', pool2dConfigSchema);
export const avgPool2dLayerSchema = nodeSchema('avgPool2d', pool2dConfigSchema);
export const batchNormLayerSchema = nodeSchema('batchNorm', batchNormConfigSchema);
export const dropoutLayerSchema = nodeSchema('dropout', dropoutConfigSchema);
export const flattenLayerSchema = nodeSchema('flatten', emptyConfigSchema);
export const denseLayerSchema = nodeSchema('dense', denseConfigSchema);
export const softmaxLayerSchema = nodeSchema('softmax', emptyConfigSchema);

export const layerNodeSchema = z.discriminatedUnion('type', [
  inputLayerSchema,
  conv2dLayerSchema,
  reluLayerSchema,
  leakyReluLayerSchema,
  sigmoidLayerSchema,
  tanhLayerSchema,
  maxPool2dLayerSchema,
  avgPool2dLayerSchema,
  batchNormLayerSchema,
  dropoutLayerSchema,
  flattenLayerSchema,
  denseLayerSchema,
  softmaxLayerSchema,
]);
export type LayerNode = z.infer<typeof layerNodeSchema>;

/** Narrowed node type for a specific layer kind, e.g. `LayerOfType<'conv2d'>`. */
export type LayerOfType<K extends LayerType> = Extract<LayerNode, { type: K }>;

/** Config type for a specific layer kind, e.g. `LayerConfig<'conv2d'>`. */
export type LayerConfig<K extends LayerType> = LayerOfType<K>['config'];

/** Map of every layer kind to its config type. */
export type LayerConfigMap = { [K in LayerType]: LayerConfig<K> };

export type InputConfig = LayerConfig<'input'>;
export type Conv2DConfig = LayerConfig<'conv2d'>;
export type LeakyReluConfig = LayerConfig<'leakyRelu'>;
export type Pool2DConfig = LayerConfig<'maxPool2d'>;
export type BatchNormConfig = LayerConfig<'batchNorm'>;
export type DropoutConfig = LayerConfig<'dropout'>;
export type DenseConfig = LayerConfig<'dense'>;
