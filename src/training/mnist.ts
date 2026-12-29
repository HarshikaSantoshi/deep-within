import { bounded } from './zip';
import { datasetManifestSchema, type DatasetBundle, type DatasetSample } from '../types';

export function normalize(bytes: Uint8Array) {
  return Float32Array.from(bytes, v => v / 255);
}

export function decodeDigits(raw: unknown, pixels: Uint8Array, labels: unknown): DatasetBundle {
  const manifest = datasetManifestSchema.parse(raw);
  const { train, val, test } = manifest.counts;
  const total = train + val + test;
  if (manifest.id !== 'mnist' || manifest.imageShape.join() !== '28,28,1' || manifest.numClasses !== 10 ||
      train !== 5000 || val !== 1000 || test !== 1000 || pixels.length !== total * 784 ||
      !Array.isArray(labels) || labels.length !== total ||
      labels.some(n => !Number.isInteger(n) || n < 0 || n > 9)) throw Error('Invalid MNIST split, shape or labels.');
  const samples = labels.map((label, index): DatasetSample => ({
    label, index, pixels: normalize(pixels.subarray(index * 784, (index + 1) * 784)),
  }));
  return { manifest, splits: {
    train: samples.slice(0, train), val: samples.slice(train, train + val), test: samples.slice(train + val),
  } };
}

export async function loadRaw(signal: AbortSignal,id:'mnist'|'fashion-mnist'|'cifar10') {
  async function get(path: string) {
    const response = await fetch(import.meta.env.BASE_URL + 'data/' + path, { signal });
    if (!response.ok) throw Error('Cannot load dataset ' + path + ' (' + response.status + ')');
    return response;
  }
  const manifest = datasetManifestSchema.parse(await (await get(id+'.json')).json());
  const count=id==='cifar10'?3500:7000;
  if (manifest.id!==id || manifest.imageShape.join()!==(id==='cifar10'?'32,32,3':'28,28,1') ||
    manifest.numClasses!==10 || manifest.counts.train!==count*5/7 || manifest.counts.val!==count/7 || manifest.counts.test!==count/7)
    throw Error('Invalid dataset manifest.');
  async function file(role: 'images' | 'labels') {
    const entry = manifest.files.find(f => f.role === role);
    if (!entry || !/^[\w.-]+$/.test(entry.path)) throw Error('Invalid MNIST manifest.');
    const bytes = await (await get(entry.path)).arrayBuffer();
    if (bytes.byteLength !== entry.bytes) throw Error('Incomplete dataset ' + role);
    if (crypto.subtle) {
      const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
      const hash = Array.from(digest, b => b.toString(16).padStart(2, '0')).join('');
      if (hash !== entry.sha256) throw Error('Dataset checksum mismatch for ' + role);
    }
    return bytes;
  }
  const [images, labels] = await Promise.all([file('images'), file('labels')]);
  const stream = new Blob([images]).stream().pipeThrough(new DecompressionStream('gzip'));
  const pixels=await bounded(stream,count*(id==='cifar10'?3072:784));
  const targets:unknown=JSON.parse(new TextDecoder().decode(labels));
  if (!Array.isArray(targets) || targets.length!==count || targets.some(n=>!Number.isInteger(n)||n<0||n>9))
    throw Error('Invalid dataset labels.');
  return {manifest,pixels,labels:targets as number[]};
}

// Black strokes on a transparent 280px canvas. Alpha is white ink on black.
export function prepareDrawing(data: Uint8ClampedArray) {
  let left = 280, top = 280, right = -1, bottom = -1;
  for (let i = 0; i < 280 * 280; i++) {
    if (!data[i * 4 + 3]) continue;
    const x = i % 280, y = Math.floor(i / 280);
    left = Math.min(left, x);
    right = Math.max(right, x);
    top = Math.min(top, y);
    bottom = Math.max(bottom, y);
  }
  if (right < 0) return null;
  const scale = 20 / Math.max(right - left + 1, bottom - top + 1);
  const width = Math.max(1, Math.round((right - left + 1) * scale));
  const height = Math.max(1, Math.round((bottom - top + 1) * scale));
  const tile = new Uint8Array(width * height);
  let mass = 0, mx = 0, my = 0;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const x0 = left + Math.floor(x / scale), y0 = top + Math.floor(y / scale);
    let sum = 0, n = 0;
    for (let j = y0; j < Math.min(bottom + 1, top + (y + 1) / scale); j++)
      for (let i = x0; i < Math.min(right + 1, left + (x + 1) / scale); i++) {
        sum += data[(j * 280 + i) * 4 + 3]!;
        n++;
      }
    const v = Math.round(sum / n);
    tile[y * width + x] = v;
    mass += v;
    mx += v * x;
    my += v * y;
  }
  if (!mass) return null;
  const dx = Math.max(0, Math.min(28 - width, Math.round(13.5 - mx / mass)));
  const dy = Math.max(0, Math.min(28 - height, Math.round(13.5 - my / mass)));
  const result = new Uint8Array(784);
  for (let i = 0; i < tile.length; i++) result[(dy + Math.floor(i / width)) * 28 + dx + i % width] = tile[i]!;
  return normalize(result);
}