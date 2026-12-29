import * as tf from '@tensorflow/tfjs';
import { EngineError } from '../errors';
import { fail, formatShape, getParam, type LayerDefinition, type ParamSpec } from './types';

/**
 * Batch normalization over the channel axis (last axis).
 *
 *  - train: normalizes with batch statistics over (batch, H, W) for spatial
 *    inputs, or over (batch) for flat inputs; uses biased variance; updates
 *    moving statistics as `moving = moving * momentum + batchStat * (1 - momentum)`
 *    (Keras convention, verified against tf.layers in parity tests).
 *  - eval: normalizes with moving statistics.
 */
export const batchNormDefinition: LayerDefinition<'batchNorm'> = {
  type: 'batchNorm',
  label: 'Batch Norm',
  category: 'regularization',

  infer(inputShape, _config, ctx) {
    if (inputShape.length !== 3 && inputShape.length !== 1) {
      fail(
        'BATCHNORM_REQUIRES_CHANNELS',
        `Batch Norm requires a spatial or flat input, received ${formatShape(inputShape)}.`,
      );
    }
    const channels = inputShape[inputShape.length - 1] ?? 0;
    if (channels < 1) {
      fail('BATCHNORM_REQUIRES_CHANNELS', 'Batch Norm requires at least one channel.');
    }
    return { outputShape: inputShape.slice(), receptiveField: ctx.receptiveField };
  },

  paramSpecs(inputShape, config) {
    const channels = inputShape[inputShape.length - 1] ?? 0;
    const specs: ParamSpec[] = [];
    if (config.scale) {
      specs.push({
        name: 'gamma',
        kind: 'gamma',
        shape: [channels],
        trainable: true,
        init: { type: 'constant', value: 1 },
      });
    }
    if (config.center) {
      specs.push({
        name: 'beta',
        kind: 'beta',
        shape: [channels],
        trainable: true,
        init: { type: 'constant', value: 0 },
      });
    }
    specs.push(
      {
        name: 'movingMean',
        kind: 'movingMean',
        shape: [channels],
        trainable: false,
        init: { type: 'constant', value: 0 },
      },
      {
        name: 'movingVariance',
        kind: 'movingVariance',
        shape: [channels],
        trainable: false,
        init: { type: 'constant', value: 1 },
      },
    );
    return specs;
  },

  forward(x, config, ctx) {
    if (x.rank !== 4 && x.rank !== 2) {
      throw new EngineError(
        'FORWARD_FAILED',
        `Batch Norm received a rank-${x.rank} tensor; expected [batch, H, W, C] or [batch, C].`,
        { layerId: ctx.layerId },
      );
    }
    const axes = x.rank === 4 ? [0, 1, 2] : [0];
    let mean: tf.Tensor;
    let variance: tf.Tensor;

    const source = ctx.mode === 'train' ? 'batch' : 'moving';
    if (ctx.mode === 'train') {
      const moments = tf.moments(x, axes);
      mean = moments.mean;
      variance = moments.variance;
    } else {
      mean = getParam(ctx, 'movingMean');
      variance = getParam(ctx, 'movingVariance');
    }
    if (ctx.reportDetail) {
      const toFloat32 = (values: ArrayLike<number>) =>
        values instanceof Float32Array ? new Float32Array(values) : Float32Array.from(values);
      ctx.reportDetail({
        kind: 'batchNorm',
        mode: ctx.mode,
        source,
        axes: axes.slice(),
        mean: toFloat32(mean.dataSync()),
        variance: toFloat32(variance.dataSync()),
        epsilon: config.epsilon,
      });
    }

    const invStd = tf.rsqrt(tf.add(variance, config.epsilon));
    let y = tf.mul(tf.sub(x, mean), invStd);
    if (config.scale) {
      y = tf.mul(y, getParam(ctx, 'gamma'));
    }
    if (config.center) {
      y = tf.add(y, getParam(ctx, 'beta'));
    }

    if (ctx.mode === 'train' && ctx.updateMovingStats) {
      const movingMean = getParam(ctx, 'movingMean');
      const movingVariance = getParam(ctx, 'movingVariance');
      const decay = config.momentum;
      const fresh = 1 - decay;
      tf.tidy(() => {
        movingMean.assign(tf.add(tf.mul(movingMean, decay), tf.mul(mean, fresh)));
        movingVariance.assign(tf.add(tf.mul(movingVariance, decay), tf.mul(variance, fresh)));
      });
    }

    return y;
  },
};

/**
 * Inverted dropout.
 *  - train: each element is kept with probability (1 - rate) and scaled by
 *    1 / (1 - rate); the mask is drawn from the seeded per-layer random stream.
 *  - eval (or rate 0): identity.
 */
export const dropoutDefinition: LayerDefinition<'dropout'> = {
  type: 'dropout',
  label: 'Dropout',
  category: 'regularization',

  infer(inputShape, _config, ctx) {
    return { outputShape: inputShape.slice(), receptiveField: ctx.receptiveField };
  },

  paramSpecs() {
    return [];
  },

  forward(x, config, ctx) {
    const keepProb = 1 - config.rate;
    if (ctx.mode !== 'train' || config.rate === 0) {
      ctx.reportDetail?.({
        kind: 'dropout',
        mode: ctx.mode,
        rate: config.rate,
        keepProb,
        scale: 1,
        applied: false,
        shape: x.shape.slice(),
        mask: null,
      });
      return x;
    }
    const scale = 1 / keepProb;
    const size = x.size;
    const mask = new Float32Array(size);
    for (let i = 0; i < size; i++) {
      mask[i] = ctx.random() < keepProb ? scale : 0;
    }
    ctx.reportDetail?.({
      kind: 'dropout',
      mode: ctx.mode,
      rate: config.rate,
      keepProb,
      scale,
      applied: true,
      shape: x.shape.slice(),
      mask: new Float32Array(mask),
    });
    return tf.mul(x, tf.tensor(mask, x.shape, 'float32'));
  },
};
