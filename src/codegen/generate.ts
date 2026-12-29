import { lossIssue } from '../training/loss';
import type { Recipe } from '../training/datasets';
import preprocess from './preprocess.py?raw';
import { architectureSchema, codegenOptionsSchema, trainingConfigSchema,
  type Architecture, type CodegenOptions, type CodegenResult, type LayerNode,
  type ShapeReport, type TrainingConfig } from '../types';
import { stableStringify, fingerprintArchitecture } from '../engine/fingerprint';
import { kernelInitializerScale, paramSeed } from '../engine/initializers';
import { paramSpecsForNode } from '../engine/registry';
import { computeSpatialPadding } from '../engine/padding';
import { inferArchitecture } from '../engine/shapeInference';
import parameters from './parameters.py?raw';
import channelNorm from './channel_norm.py?raw';
import { training } from './training';

const tuple = (values: number[]) => '(' + values.join(', ') + (values.length === 1 ? ',' : '') + ')';
const bool = (v: boolean) => v ? 'True' : 'False';
const names = { movingMean: 'moving_mean', movingVariance: 'moving_variance' };

function kerasLayer(node: LayerNode): string {
  switch (node.type) {
    case 'input': return 'Input(' + tuple([node.config.height, node.config.width, node.config.channels]);
    case 'conv2d': {
      const c = node.config;
      return `Conv2D(${c.filters}, ${tuple(c.kernelSize)}, strides=${tuple(c.strides)}, padding="${c.padding}", use_bias=${bool(c.useBias)}, data_format="channels_last"`;
    }
    case 'dense': return `Dense(${node.config.units}, use_bias=${bool(node.config.useBias)}`;
    case 'batchNorm': {
      const c = node.config;
      return `BatchNormalization(axis=-1, momentum=${c.momentum}, epsilon=${c.epsilon}, scale=${bool(c.scale)}, center=${bool(c.center)}`;
    }
    case 'maxPool2d':
    case 'avgPool2d': {
      const c = node.config;
      return `${node.type === 'maxPool2d' ? 'Max' : 'Average'}Pooling2D(${tuple(c.poolSize)}, strides=${tuple(c.strides)}, padding="${c.padding}", data_format="channels_last"`;
    }
    case 'leakyRelu': return `LeakyReLU(negative_slope=${node.config.alpha}`;
    case 'dropout': return `Dropout(${node.config.rate}`;
    case 'flatten': return 'Flatten(data_format="channels_last"';
    case 'softmax': return 'Softmax(axis=-1';
    default: return `Activation("${node.type}"`;
  }
}

function pytorchLayer(node: LayerNode, shape: number[], slot: string, init: string[]) {
  const channels = shape.at(-1)!;
  function module(definition: string) {
    init.push(`${slot} = nn.${definition}`);
    return `x = ${slot}(x)`;
  }
  switch (node.type) {
    case 'input': return '# NCHW input';
    case 'conv2d':
    case 'maxPool2d':
    case 'avgPool2d': {
      const c = node.config;
      const kernel = 'kernelSize' in c ? c.kernelSize : c.poolSize;
      const p = computeSpatialPadding([shape[0]!, shape[1]!], kernel, c.strides, c.padding);
      const pad = tuple([p.padLeft, p.padRight, p.padTop, p.padBottom]);
      const size = tuple(kernel), stride = tuple(c.strides);
      if ('filters' in c) {
        const op = module(`Conv2d(${channels}, ${c.filters}, ${size}, stride=${stride}, bias=${bool(c.useBias)})`);
        return c.padding === 'same' ? `x = F.pad(x, ${pad})\n${op}` : op;
      }
      if (node.type === 'maxPool2d') {
        const source = c.padding === 'same' ? `F.pad(x, ${pad}, value=-float("inf"))` : 'x';
        return `x = F.max_pool2d(${source}, ${size}, ${stride})`;
      }
      if (c.padding === 'valid') return `x = F.avg_pool2d(x, ${size}, ${stride})`;
      return `# Only real pixels count in a border window.
valid = F.pad(torch.ones_like(x[:, :1]), ${pad})
count = F.avg_pool2d(valid, ${size}, ${stride}, divisor_override=1)
x = F.avg_pool2d(F.pad(x, ${pad}), ${size}, ${stride}, divisor_override=1) / count`;
    }
    case 'batchNorm': {
      const c = node.config;
      init.push(`${slot} = ChannelNorm(${channels}, ${c.momentum}, ${c.epsilon}, ${bool(c.scale)}, ${bool(c.center)})`);
      return `x = ${slot}(x)`;
    }
    case 'dense': return module(`Linear(${channels}, ${node.config.units}, bias=${bool(node.config.useBias)})`);
    case 'dropout': return `x = F.dropout(x, p=${node.config.rate}, training=self.training)`;
    case 'leakyRelu': return `x = F.leaky_relu(x, negative_slope=${node.config.alpha})`;
    case 'flatten': return 'x = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1)  # NHWC order';
    case 'softmax': return 'x = torch.softmax(x, dim=1)';
    default: return `x = torch.${node.type}(x)`;
  }
}

const indent = (lines: string[], n: number) => lines.join('\n').split('\n').map(l => ' '.repeat(n) + l).join('\n');

export function generateCode(architecture: Architecture, report: ShapeReport, options: CodegenOptions,
  settings?: TrainingConfig, {recipe,checkpoint=false}:{recipe?:Recipe;checkpoint?:boolean}={}): CodegenResult {
  const arch = architectureSchema.parse(architecture);
  const { target, mode, className = 'DeepWithin' } = codegenOptionsSchema.parse(options);
  const torch = target === 'pytorch';
  if (!/^[A-Z][A-Za-z0-9_]*$/.test(className) || ['None','True','False','SEED','SPECS','F','INPUT_SHAPE','FINGERPRINT'].includes(className)) {
    throw Error('Use a non-reserved class name beginning with an uppercase letter.');
  }
  if (!report.ok || !report.outputShape || stableStringify(report) !== stableStringify(inferArchitecture(arch))) {
    throw Error(report.issues.find(i => i.severity === 'error')?.message ?? 'Invalid or stale architecture report.');
  }
  const input = report.layers[0]!.outputShape;
  const spatial = report.outputShape.length === 3;
  const channels = report.outputShape.at(-1)!;
  const head = spatial || channels !== (recipe?.classes.length??10) || !report.totals.trainable;
  const trailing = arch.layers.at(-1)!.type === 'softmax';
  const config = trainingConfigSchema.parse(settings ?? { dataset: 'mnist', seed: arch.seed,
    optimizer: 'adam', epochs: 3, learningRate: .005, batchSize: 32 });
  if(mode==='training' && config.dataset!==(recipe?.id??'mnist')) throw Error('Load the matching dataset and split in Experiment.');
  if(recipe && mode==='training'){
    const error=lossIssue(arch);
    if(error)throw Error(error);
  }
  const incompatible=recipe && (input.join()!==recipe.shape.join() || head);
  if(recipe && incompatible && mode==='training') throw Error('Dataset requires '+recipe.shape.join(' × ')+' input and '+recipe.classes.length+' class scores.');
  const warnings = report.issues.map(({ code, message }) => ({ code, message }));
  if(incompatible){
    warnings.push({code:'DATASET',message:'The selected dataset does not fit this model. Model-only code omits image preprocessing and labels.'});
    recipe=undefined;
  }
  if (mode === 'training') {
    if (head) warnings.push({ code: 'DIGIT_HEAD', message: 'Training adds a separate ten-class linear readout' +
      (spatial ? ' after global average pooling' : '') + '. The base model stays unchanged.' });
    else if (!trailing && arch.layers.at(-1)?.type !== 'dense') warnings.push({
      code: 'LOGITS', message: 'The final output is treated as logits for cross-entropy.' });
    if (!recipe && input.join() !== '28,28,1') warnings.push({ code: 'PREPROCESS',
      message: 'MNIST is adapted to the input shape. 32×32 uses zero padding, other sizes use nearest resizing. RGB repeats grayscale.' });
  }
  const specs: string[] = [], init: string[] = [], body: string[] = [], assign: string[] = [];
  arch.layers.forEach((node, i) => {
    const layer = report.layers[i]!;
    const name = 'layer_' + i;
    const note = `# ${i} · ${node.id} (${node.type}) → ${layer.outputShape.join(' × ')}`;
    if (torch) {
      const op = pytorchLayer(node, layer.inputShape, 'self.' + name, init);
      body.push(note + '\n' + (trailing && i === arch.layers.length - 1 ? '# Applied in forward()' : op));
    } else {
      const op = `layers.${kerasLayer(node)}, name="${name}")`;
      body.push(note + '\n' + (i === 0 ? `inputs = x = ${op}` : `x = ${op}(x)`));
    }
    for (const spec of paramSpecsForNode(node, layer.inputShape)) {
      const key = JSON.stringify(node.id + '/' + spec.name);
      const rule = spec.init;
      const scale = rule.type === 'kernel' ? kernelInitializerScale(rule.initializer, rule.fanIn, rule.fanOut) :
        rule.type === 'bias' && rule.initializer === 'randomNormal' ? { distribution: 'normal', std: .05 } as const :
        { distribution: 'constant', std: rule.type === 'constant' ? rule.value : 0 } as const;
      const value = 'limit' in scale ? scale.limit : scale.std;
      specs.push(`${key}: (${JSON.stringify(spec.shape)}, ${paramSeed(arch.seed, node.id, spec.name)}, "${scale.distribution}", ${value}),  # ${'initializer' in rule ? rule.initializer : rule.type}`);
      if (torch) {
        const kernel = spec.kind === 'kernel';
        const transform = !kernel ? '' : node.type === 'conv2d' ? '.permute(3, 2, 0, 1)' : '.t()';
        assign.push(`self.${name}.${kernel ? 'weight' : spec.name}.copy_(torch.from_numpy(p[${key}])${transform})`);
      } else {
        const attr = spec.kind === 'movingMean' || spec.kind === 'movingVariance' ? names[spec.kind] : spec.name;
        assign.push(`model.get_layer("${name}").${attr}.assign(p[${key}])`);
      }
    }
  });
  const imports = torch ? 'import torch\nfrom torch import nn\nimport torch.nn.functional as F' :
    'import tensorflow as tf\nfrom tensorflow import keras\nfrom tensorflow.keras import layers';
  const header = `"""Deep Within · ${torch ? 'PyTorch 2 · NCHW' : 'TensorFlow 2.16+ / Keras 3 · NHWC'}.
build_model() recreates seeded parameters. Pass a weights JSON path for learned or edited values.
Spatial shapes in comments follow the browser's height × width × channels convention.
"""
import json
import math
import numpy as np
${imports}

SEED = ${arch.seed}
INPUT_SHAPE = ${tuple(input)}
FINGERPRINT = "${fingerprintArchitecture(arch)}"
SPECS = {
${indent(specs, 4)}
}

${parameters}`;
  const model = torch ? `
${arch.layers.some(n => n.type === 'batchNorm') ? channelNorm : ''}
class ${className}(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
${indent(init, 8)}
        p = parameters(weights)
        # HWIO → OIHW and input × output → output × input
        with torch.no_grad():
${indent(assign.length ? assign : ['pass'], 12)}

    def forward_logits(self, x):
${indent(body, 8)}
        return x

    def forward(self, x):
        x = self.forward_logits(x)
        return ${trailing ? 'torch.softmax(x, dim=1)' : 'x'}


def build_model(weights=None):
    torch.manual_seed(SEED)
    return ${className}(weights).eval()
` : `
def build_model(weights=None):
    keras.utils.set_random_seed(SEED)
${indent(body, 4)}
    ${body.length === 1 ? 'x = layers.Activation("linear")(x)  # Identity input' : '# Shared graph for inference and training'}
    model = keras.Model(inputs, x, name="${className}")
    p = parameters(weights)
${indent(assign, 4)}
    return model
`;
  const codeHeader=checkpoint?header.replace('build_model() recreates seeded parameters. Pass a weights JSON path for learned or edited values.',
    'build_model() requires model.weights.json next to this file. Pass None explicitly to reinitialize.'):header;
  const context=(recipe||checkpoint?'\nfrom pathlib import Path\n':'')+(checkpoint?'CHECKPOINT = Path(__file__).with_name("model.weights.json")\n':'');
  const classifier=recipe?`
DATASET = "${recipe.id}"
BORDER = ${recipe.border??0}
CLASSES = json.loads(${JSON.stringify(JSON.stringify(recipe.classes))})
MEAN = ${JSON.stringify(recipe.mean)}
STD = ${JSON.stringify(recipe.std)}
SPLIT_SEED = ${recipe.seed}
COUNTS = ${JSON.stringify([recipe.splits.train.length,recipe.splits.val.length,recipe.splits.test.length])}
FILES = ${JSON.stringify(recipe.files)}
SOURCE_SHAPE = ${JSON.stringify(recipe.sourceShape)}

${preprocess}

def predict_image(model, path):
    x = preprocess([path])
    ${torch?`model.eval()
    with torch.no_grad():
        scores = model(torch.from_numpy(x).permute(0, 3, 1, 2))
        probs = ${trailing?'scores':'scores.softmax(1)'}[0].numpy()`:`scores = model(x, training=False)
    probs = ${trailing?'scores':'tf.nn.softmax(scores)'}[0].numpy()`}
    return dict(zip(CLASSES, probs.tolist()))
`:'';
  const content = codeHeader + context + (checkpoint?model.replaceAll('weights=None','weights=CHECKPOINT'):model) +
    classifier + (mode === 'training' ? training(config, torch, head, spatial, channels, trailing,recipe,checkpoint) : '');
  if (body.length !== arch.layers.length || /\b(undefined|NaN)\b/.test(content.replace(/^CLASSES = .*$/m,'').replace(/#.*/g, '').replace(/"[^"]*"/g, ''))) {
    throw Error('Invalid generated layer or value.');
  }
  return { target, mode, warnings, files: [{ language: 'python', path: `deep_within_${target}_${mode}.py`, content }] };
}
