// @vitest-environment node
import * as tf from '@tensorflow/tfjs';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, rmSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { inferArchitecture, ModelRuntime } from '../engine';
import { activationNode, avgPoolNode, bnNode, convNode, denseNode, dropoutNode, ensureCpuBackend,
  flattenNode, inputNode, makeArchitecture, maxPoolNode, softmaxNode } from '../engine/testUtils';
import { createHash } from 'node:crypto';
import { architectureSchema, weightsFileSchema } from '../types';
import { generateCode } from './generate';

const mixed = makeArchitecture([
  inputNode(8, 9, 3), convNode('conv', 4, [3,4], [2,2], 'same', false, 'heUniform'),
  bnNode('norm', {center:false}), activationNode('leakyRelu', 'leaky', .13),
  avgPoolNode('avg', [3,2], [2,2], 'same'), activationNode('tanh'),
  maxPoolNode('max', [2,2], 2, 'same'), flattenNode(), denseNode('fc', 14, false, 'lecunNormal'),
  bnNode('flat', {scale:false}), activationNode('sigmoid'), dropoutNode('drop', .3),
  activationNode('relu'), denseNode('classes',10,true,'glorotNormal'),softmaxNode(),
]);
const spatial = makeArchitecture([inputNode(7, 6),convNode('filter',3,2,1,'valid',true,'randomNormal'),
  avgPoolNode('pool',3,2,'same'),bnNode('bn'),softmaxNode()]);
const targets = ['pytorch','keras'] as const;
const modes = ['model','training'] as const;

describe('Implement', () => {
  for (const target of targets) for (const mode of modes) {
    it(`emits the full stack once in order for ${target} ${mode}`, () => {
      const report = inferArchitecture(mixed);
      const result = generateCode(mixed, report, {target,mode});
      const code = result.files[0]!.content;
      expect(generateCode(mixed, report, {target,mode})).toEqual(result);
      expect(Array.from(code.matchAll(/# \d+ · (\S+) \(/g), m => m[1])).toEqual(mixed.layers.map(l => l.id));
      expect(code.includes('def main()')).toBe(mode === 'training');
      expect(code).toContain('movingVariance');
      if (target === 'pytorch') {
        expect(code).toContain('F.pad(x, (1, 2, 0, 1))');
        expect(code).toContain('divisor_override=1');
        expect(code).toContain('permute(0, 2, 3, 1)');
        expect(code).toContain('.permute(3, 2, 0, 1)');
        expect(code).toContain('.t()');
        if (mode === 'training') expect(code).toContain('model.forward_logits(x)');
      } else {
        expect(code).toContain('center=False');
        expect(code).toContain('Softmax(axis=-1');
        if (mode === 'training') expect(code).toContain('model.layers[-1].input');
      }
    });
  }
  it('rejects invalid and stale shapes and separates the optional digit head', () => {
    const options = { target:'pytorch',mode:'training' } as const;
    const invalid = makeArchitecture([inputNode(4,4),denseNode('d',10)]);
    expect(() => generateCode(invalid,inferArchitecture(invalid),options)).toThrow();
    expect(() => generateCode(mixed,inferArchitecture(spatial),options)).toThrow();
    expect(generateCode(spatial,inferArchitecture(spatial),options).warnings.some(w => w.code === 'DIGIT_HEAD')).toBe(true);
  });
});

// v1 is read-only. Any new reference or tolerance requires a separately reviewed version.
const digests = {
  'forward-replay.json': '7fe68408ff3c06890d4677e7558ea9c4c69e8e8b05a306e3a1e89c750a64d3c9',
  'execution.txt': '1dd1901515882895c8d47165d06eca97f5ac8b63dfd222d85cf097a996364671',
  'fixtures.json': '07b20ec555cbcae8d1c418bb5dd5b6b430d09ccdf7dbb93bc7dc675757ab2626',
  'results.json': 'd914024b67da18ce940f3f00b55f0d11416f7ad2ba111cbeca911750422a611b',
  'verify-original.py': '126180ea3a476c56de0c50c87125a40e664b22819a03ab6db7234f2cfcf7634d',
};

function baseline(file: keyof typeof digests) {
  const source = readFileSync('verification/framework-parity/v1/' + file, 'utf8').replace(/\r\n/g, '\n');
  expect(createHash('sha256').update(source).digest('hex'), file).toBe(digests[file]);
  return source;
}

interface Output { shape: number[]; values: number[] }
interface Fixture {
  architecture: unknown;
  weights: unknown;
  initial: unknown;
  input: number[];
  shape: number[];
  seeded: Output;
  transferred: Output;
}

function compare(values: ArrayLike<number>, expected: number[]) {
  expect(values.length).toBe(expected.length);
  for (let j = 0; j < values.length; j++) {
    const v = expected[j]!;
    if (!(Math.abs(values[j]! - v) <= 2e-5 + 2e-5 * Math.abs(v))) {
      throw Error(`Mismatch at ${j}: received ${values[j]}, expected ${v}`);
    }
  }
}

it('replays frozen v1 inputs, parameters and outputs on TF.js CPU', async () => {
  baseline('execution.txt');
  baseline('forward-replay.json');
  baseline('verify-original.py');
  const reference = JSON.parse(baseline('results.json'));
  expect([reference.atol,reference.rtol,reference.results.length,reference.metrics.length]).toEqual([2e-5,2e-5,40,6]);
  const fixtures: Fixture[] = JSON.parse(baseline('fixtures.json'));
  expect(fixtures).toHaveLength(5);
  await ensureCpuBackend();
  const folder = mkdtempSync(join(tmpdir(), 'dw-parity-'));
  try {
    for (const [i, fixture] of fixtures.entries()) {
      const arch = architectureSchema.parse(fixture.architecture);
      const runtime = new ModelRuntime(arch);
      const x = tf.tensor(fixture.input, fixture.shape);
      try {
        for (const record of weightsFileSchema.parse(fixture.initial).parameters) {
          compare(runtime.weights.getValues(record.layerId, record.name), record.values);
        }
        const weights = weightsFileSchema.parse(fixture.weights);
        expect(weights.architectureFingerprint).toBe(runtime.fingerprint);
        for (const label of ['seeded','transferred'] as const) {
          if (label === 'transferred') runtime.weights.applySnapshot(weights.parameters);
          const pass = runtime.forward(x);
          try {
            expect(pass.output.shape).toEqual(fixture[label].shape);
            compare(pass.output.dataSync(), fixture[label].values);
          } finally { pass.dispose(); }
        }
        if (process.env.DW_VERIFY_CODEGEN === '1') {
          writeFileSync(join(folder,i + '.json'),JSON.stringify(fixture));
          writeFileSync(join(folder,i + '.weights.json'),JSON.stringify(weights));
          for (const target of targets) for (const mode of modes) {
            const code = generateCode(arch,runtime.report,{target,mode}).files[0]!.content;
            writeFileSync(join(folder,i + '_' + target + '_' + mode + '.py'),code);
          }
        }
      } finally { x.dispose(); runtime.dispose(); }
    }
    if (process.env.DW_VERIFY_CODEGEN === '1') {
      execFileSync(process.env.DW_PYTHON || 'python',['scripts/verify-codegen.py',folder],
        { stdio:'inherit',timeout:300000 });
    }
  } finally { rmSync(folder, {recursive:true,force:true}); }
}, 330000);
