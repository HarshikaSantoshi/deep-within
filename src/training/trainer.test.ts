// @vitest-environment node
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import * as tf from '@tensorflow/tfjs';
import { beforeAll, describe, expect, it } from 'vitest';
import { decodeDigits, prepareDrawing } from './mnist';
import { initial, Trainer } from './trainer';

const file = (name: string) => readFileSync('public/data/' + name);
const dataset = decodeDigits(JSON.parse(file('mnist.json').toString()), gunzipSync(file('mnist.bin')),
  JSON.parse(file('labels.json').toString()));
const { train, val, test } = dataset.splits;
const small = { ...dataset, splits: { train: train.slice(0, 12), val: val.slice(0, 7), test: test.slice(0, 9) } };
const config = { dataset: 'mnist', seed: 42, batchSize: 6, learningRate: 0.01, optimizer: 'adam', epochs: 3 } as const;
beforeAll(async () => { await tf.setBackend('cpu'); });

describe('browser trainer', () => {
  it('loads distinct pools and centers canvas ink', () => {
    expect([train.length, val.length, test.length]).toEqual([5000,1000,1000]);
    expect(new Set([...train,...val,...test].map(s => s.index)).size).toBe(7000);
    expect(new Set(train.map(s => s.label)).size).toBe(10);
    const canvas = new Uint8ClampedArray(280 * 280 * 4);
    expect(prepareDrawing(canvas)).toBeNull();
    for (let y = 10; y < 110; y++) canvas[(y * 280 + 50) * 4 + 3] = 255;
    expect(prepareDrawing(canvas)![14 * 28 + 14]).toBe(1);
  });

  it('learns from MNIST, evaluates partial batches and repeats seeded runs', async () => {
    const baseline = tf.memory().numTensors;
    async function fit() {
      let p = initial();
      const run = new Trainer(config, value => { p = value; });
      try {
        await run.run(small);
        expect(p.error).toBeUndefined();
        expect(p.status).toBe('completed');
        expect(p.test?.loss).toBeGreaterThan(0);
        expect(p.points.at(-1)!.loss).toBeLessThan(p.points[0]!.loss);
        expect(run.kernel()).not.toEqual(run.before);
        expect(run.runtime.weights.list().every(w => w.origin === 'trained')).toBe(true);
        const probabilities = run.predict(test[0]!.pixels).probabilities;
        expect(probabilities.reduce((a,b) => a+b)).toBeCloseTo(1);
        return p.points;
      } finally { run.dispose(); }
    }
    expect(await fit()).toEqual(await fit());
    expect(tf.memory().numTensors).toBe(baseline);
  }, 30000);

  it.each(['sgd','momentum','adam','rmsprop'] as const)('pauses, resumes and cancels %s without leaks', async optimizer => {
    const baseline = tf.memory().numTensors;
    let p = initial();
    const run = new Trainer({ ...config, optimizer }, value => { p = value; });
    const pending = run.run(small);
    run.pause();
    await new Promise(resolve => setTimeout(resolve, 20));
    expect(p.step).toBe(1);
    run.resume();
    run.pause();
    run.stop();
    await pending;
    expect(p.status).toBe('stopped');
    run.dispose();
    expect(tf.memory().numTensors).toBe(baseline);
  });
});
