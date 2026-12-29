import type {
  Architecture,
  InputConfig,
  LayerInference,
  ParamCounts,
  ReceptiveFieldInfo,
  ShapeIssue,
  ShapeReport,
  TensorShape,
} from '../types';
import { initialReceptiveField } from './receptiveField';
import {
  inferLayerNode,
  paramSpecsForNode,
  type InferContext,
  type ParamSpec,
} from './registry';
import { LayerInferenceError } from './registry/types';

function countParams(specs: readonly ParamSpec[]): ParamCounts {
  let trainable = 0;
  let nonTrainable = 0;
  for (const spec of specs) {
    const count = spec.shape.reduce((total, dim) => total * dim, 1);
    if (spec.trainable) {
      trainable += count;
    } else {
      nonTrainable += count;
    }
  }
  return { trainable, nonTrainable };
}

function issue(
  code: string,
  layerId: string | null,
  message: string,
  severity: ShapeIssue['severity'] = 'error',
): ShapeIssue {
  return { code, severity, layerId, message };
}

/**
 * Pure, synchronous shape inference for a sequential architecture.
 *
 * Validates structure (single input first, unique ids), computes every layer's
 * output shape, trainable/non-trainable parameter counts and receptive field,
 * and stops at the first error. Warnings do not affect `ok`.
 */
export function inferArchitecture(architecture: Architecture): ShapeReport {
  const layers: LayerInference[] = [];
  const issues: ShapeIssue[] = [];
  const totals: ParamCounts = { trainable: 0, nonTrainable: 0 };
  const failed = (): ShapeReport => ({
    ok: false,
    layers,
    issues,
    totals,
    outputShape: null,
  });

  const nodes = architecture.layers;
  const first = nodes[0];
  if (!first) {
    issues.push(issue('EMPTY_ARCHITECTURE', null, 'An architecture needs at least one layer.'));
    return failed();
  }
  if (first.type !== 'input') {
    issues.push(
      issue(
        'INPUT_REQUIRED',
        first.id,
        `The first layer must be an Input layer, but "${first.name}" (${first.type}) is first.`,
      ),
    );
    return failed();
  }

  const seenIds = new Set<string>();
  let currentShape: TensorShape | null = null;
  let currentRf: ReceptiveFieldInfo | null = null;
  let inputSpatial: [number, number] = [0, 0];

  for (const [index, layer] of nodes.entries()) {
    if (seenIds.has(layer.id)) {
      issues.push(
        issue('DUPLICATE_LAYER_ID', layer.id, `Layer id "${layer.id}" is used more than once.`),
      );
      return failed();
    }
    seenIds.add(layer.id);

    if (index === 0) {
      const inputConfig = layer.config as InputConfig;
      const outcome = inferLayerNode(layer, [], {
        inputSpatial: [0, 0],
        receptiveField: initialReceptiveField(),
      });
      inputSpatial = [inputConfig.height, inputConfig.width];
      currentShape = outcome.outputShape;
      currentRf = outcome.receptiveField;
      const params = countParams(paramSpecsForNode(layer, []));
      totals.trainable += params.trainable;
      totals.nonTrainable += params.nonTrainable;
      layers.push({
        layerId: layer.id,
        layerType: 'input',
        inputShape: [],
        outputShape: outcome.outputShape,
        params,
        receptiveField: outcome.receptiveField,
      });
      continue;
    }

    if (layer.type === 'input') {
      issues.push(
        issue(
          'UNEXPECTED_INPUT',
          layer.id,
          'An architecture may only contain one Input layer, and it must be first.',
        ),
      );
      return failed();
    }

    if (currentShape === null || currentRf === null) {
      return failed();
    }

    const inputShape = currentShape;
    const ctx: InferContext = { inputSpatial, receptiveField: currentRf };
    try {
      const outcome = inferLayerNode(layer, inputShape, ctx);
      const params = countParams(paramSpecsForNode(layer, inputShape));
      totals.trainable += params.trainable;
      totals.nonTrainable += params.nonTrainable;
      layers.push({
        layerId: layer.id,
        layerType: layer.type,
        inputShape: inputShape.slice(),
        outputShape: outcome.outputShape,
        params,
        receptiveField: outcome.receptiveField,
      });
      if (layer.type === 'softmax' && index < nodes.length - 1) {
        issues.push(
          issue(
            'SOFTMAX_NOT_LAST',
            layer.id,
            'Softmax is usually the final layer; later layers will operate on probabilities.',
            'warning',
          ),
        );
      }
      currentShape = outcome.outputShape;
      currentRf = outcome.receptiveField;
    } catch (error) {
      if (error instanceof LayerInferenceError) {
        issues.push(issue(error.code, layer.id, error.message));
        return failed();
      }
      throw error;
    }
  }

  const ok = layers.length === nodes.length;
  const lastLayer = layers[layers.length - 1];
  return {
    ok,
    layers,
    issues,
    totals,
    outputShape: ok && lastLayer ? lastLayer.outputShape.slice() : null,
  };
}
