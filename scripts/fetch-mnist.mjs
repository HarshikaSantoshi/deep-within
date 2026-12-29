import { execFileSync } from 'node:child_process';
import { gunzipSync, gzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import { mkdirSync, writeFileSync } from 'node:fs';

const url = 'https://storage.googleapis.com/cvdf-datasets/mnist/';
const dir = new URL('../public/data/', import.meta.url);
mkdirSync(dir, { recursive: true });
const splitSeed = 4217;
let state = splitSeed;
const images = Buffer.alloc(7000 * 784);
const labels = [];
function idx(name, count, pixels) {
  const raw = gunzipSync(execFileSync('curl', ['-fsSL', '--retry', '3', url + name], { maxBuffer: 20000000 }));
  const header = pixels ? 16 : 8;
  if (raw.readUInt32BE() !== (pixels ? 2051 : 2049) || raw.readUInt32BE(4) !== count ||
    (pixels && (raw.readUInt32BE(8) !== 28 || raw.readUInt32BE(12) !== 28)) ||
    raw.length !== header + count * (pixels ? 784 : 1)) throw Error('Invalid IDX ' + name);
  return raw.subarray(header);
}
for (const [prefix, count, take] of [['train', 60000, 6000], ['t10k', 10000, 1000]]) {
  const data = idx(prefix + '-images-idx3-ubyte.gz', count, true);
  const targets = idx(prefix + '-labels-idx1-ubyte.gz', count, false);
  const order = Array.from({ length: count }, (_, i) => i);
  for (let i = count - 1; i > 0; i--) {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    const j = Math.floor((state / 4294967296) * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  for (const i of order.slice(0, take)) {
    data.copy(images, labels.length * 784, i * 784, (i + 1) * 784);
    if (targets[i] > 9) throw Error('Invalid digit');
    labels.push(targets[i]);
  }
}
function save(role, path, bytes) {
  writeFileSync(new URL(path, dir), bytes);
  return { role, path, bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') };
}
const manifest = {
  id: 'mnist', version: '1', title: 'MNIST digits',
  description: 'Shuffled training pool split into training and validation, independent official test pool.',
  source: { name: 'MNIST', url, citation: 'Yann LeCun, Corinna Cortes and Christopher J.C. Burges. The MNIST database of handwritten digits.' },
  license: 'Derived from NIST data. See the original MNIST distribution for terms.',
  imageShape: [28,28,1], numClasses: 10, counts: { train: 5000, val: 1000, test: 1000 },
  splitSeed, createdAt: new Date().toISOString(),
  files: [save('images', 'mnist.bin', gzipSync(images)), save('labels', 'labels.json', Buffer.from(JSON.stringify(labels)))],
};
writeFileSync(new URL('mnist.json', dir), JSON.stringify(manifest, null, 2));
console.log(manifest.files);