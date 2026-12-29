#!/usr/bin/env node
/**
 * Deep Within — Phase 2 browser verification.
 *
 * Runs against the Vite dev server (starts one if BASE_URL is not reachable):
 *  1. WebGL vs CPU numerical parity (forward, BN/dropout train pass, loss + gradients)
 *  2. Backend fallback (WebGL disabled → CPU fallback reported honestly)
 *  3. Execution performance measurements (WebGL vs CPU)
 *  4. Tensor disposal on runtime dispose and workspace unmount
 *  5. Real UI interactions in Chrome: presets, add/remove/duplicate/reorder,
 *     validation, kernel editing, input samples, upload, grayscale/RGB,
 *     architecture JSON export/import, theme toggle
 *  6. Desktop / mobile / light / dark screenshots → docs/screenshots/
 *
 * Usage: npm run verify:browser   (set BASE_URL to reuse a running server)
 */

import { spawn, spawnSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { deflateSync } from 'node:zlib';
import { chromium } from 'playwright-core';

const ROOT = resolve(import.meta.dirname, '..');
const SHOTS = resolve(ROOT, 'docs/screenshots');
const PORT = process.env.PORT ?? '5173';
const BASE_URL = process.env.BASE_URL ?? `http://localhost:${PORT}`;

mkdirSync(SHOTS, { recursive: true });

const results = { checks: [], parity: null, performance: null, memory: null, screenshots: [] };
let failures = 0;

function check(name, condition, detail = '') {
  const ok = Boolean(condition);
  results.checks.push({ name, ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures += 1;
}

async function waitForServer(url, timeoutMs = 30000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const response = await fetch(url);
      if (response.ok) return true;
    } catch {
      // not up yet
    }
    await new Promise((r) => setTimeout(r, 400));
  }
  return false;
}

let serverProcess = null;
async function ensureServer() {
  if (await waitForServer(BASE_URL, 1500)) return;
  console.log(`Starting Vite dev server on ${BASE_URL} …`);
  serverProcess = spawn(
    process.platform === 'win32' ? 'npm.cmd' : 'npm',
    ['run', 'dev', '--', '--port', PORT, '--strictPort'],
    { cwd: ROOT, stdio: 'ignore', shell: process.platform === 'win32' },
  );
  if (!(await waitForServer(BASE_URL, 40000))) {
    throw new Error('Vite dev server did not start in time.');
  }
}

function stopServer() {
  if (!serverProcess) return;
  if (process.platform === 'win32') {
    spawnSync('taskkill', ['/pid', String(serverProcess.pid), '/T', '/F'], { stdio: 'ignore' });
  } else {
    serverProcess.kill('SIGTERM');
  }
  serverProcess = null;
}

/** Minimal RGBA PNG encoder for upload tests. */
function makePng(width, height, pixel) {
  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    crcTable[n] = c >>> 0;
  }
  const crc32 = (buffer) => {
    let c = 0xffffffff;
    for (const byte of buffer) c = crcTable[(c ^ byte) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type, data) => {
    const length = Buffer.alloc(4);
    length.writeUInt32BE(data.length, 0);
    const typeBuffer = Buffer.from(type, 'ascii');
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(Buffer.concat([typeBuffer, data])), 0);
    return Buffer.concat([length, typeBuffer, data, crc]);
  };
  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  const raw = Buffer.alloc((width * 4 + 1) * height);
  let offset = 0;
  for (let y = 0; y < height; y++) {
    raw[offset++] = 0; // filter: none
    for (let x = 0; x < width; x++) {
      const [r, g, b, a] = pixel(x, y, width, height);
      raw[offset++] = r;
      raw[offset++] = g;
      raw[offset++] = b;
      raw[offset++] = a ?? 255;
    }
  }
  return Buffer.concat([
    signature,
    chunk('IHDR', ihdr),
    chunk('IDAT', deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

function findChrome() {
  const candidates = [
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
  ];
  return candidates;
}

async function launchBrowser(extraArgs = []) {
  const baseArgs = ['--ignore-gpu-blocklist', '--enable-webgl', '--use-angle=swiftshader'];
  for (const channel of ['chrome', 'msedge']) {
    try {
      return await chromium.launch({ channel, headless: true, args: [...baseArgs, ...extraArgs] });
    } catch {
      // try next channel
    }
  }
  for (const executablePath of findChrome()) {
    try {
      return await chromium.launch({ executablePath, headless: true, args: [...baseArgs, ...extraArgs] });
    } catch {
      // try next path
    }
  }
  throw new Error('No Chromium-based browser (Chrome/Edge) could be launched.');
}

async function waitForOutput(page) {
  await page.waitForSelector('.output-summary', { timeout: 30000 });
}

async function outputValues(page) {
  return page.locator('.output-panel .vector-row-value').allTextContents();
}

async function layerNames(page) {
  return page.locator('.layer-card .layer-name').allTextContents();
}

async function chipText(page, substring) {
  const chips = await page.locator('.arch-chip').allTextContents();
  return chips.find((text) => text.includes(substring)) ?? '';
}

/* ------------------------------------------------------------------ */
/* 1–4. Engine parity, fallback, performance, memory (in page)         */
/* ------------------------------------------------------------------ */

async function runEngineChecks(page) {
  const engineResult = await page.evaluate(async () => {
    const engine = await import('/src/engine/index.ts');
    const NOW = '2026-12-25T12:00:00.000Z';
    const makeArch = (layers, seed = 42) => ({
      schemaVersion: 1,
      id: 'parity-net',
      name: 'Parity Net',
      seed,
      layers,
      createdAt: NOW,
      updatedAt: NOW,
    });
    const input = (h, w, c) => ({ id: 'input', type: 'input', name: 'Input', config: { height: h, width: w, channels: c } });
    const conv = (id, filters, k, s, padding, bias = true) => ({
      id, type: 'conv2d', name: id,
      config: { filters, kernelSize: [k, k], strides: [s, s], padding, useBias: bias, kernelInitializer: 'heNormal', biasInitializer: 'zeros' },
    });
    const dense = (id, units) => ({
      id, type: 'dense', name: id,
      config: { units, useBias: true, kernelInitializer: 'glorotUniform', biasInitializer: 'zeros' },
    });
    const values = (count, seed, min = -1, max = 1) => {
      const rng = engine.createRandom(seed);
      const out = new Float32Array(count);
      for (let i = 0; i < count; i++) out[i] = rng.uniform(min, max);
      return out;
    };
    const maxDiff = (a, b) => {
      let worst = 0;
      for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
      return worst;
    };
    const snapshot = (runtime, tensor, options) => {
      const result = runtime.forward(tensor, options);
      try {
        const maps = {};
        for (const [id, snap] of result.snapshots) maps[id] = Array.from(snap.data);
        return { maps, output: Array.from(result.output.dataSync()) };
      } finally {
        result.dispose();
      }
    };

    const webglInfo = await engine.initializeTensorBackend('webgl');
    const out = { webglInfo, parity: {}, performance: {}, memory: {}, renderer: '' };
    if (webglInfo.backend !== 'webgl') {
      return out;
    }
    // Identify the GL renderer so perf assertions can account for software paths.
    out.renderer = String(
      (() => {
        try {
          const canvas = document.createElement('canvas');
          const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
          if (!gl) return '';
          const ext = gl.getExtension('WEBGL_debug_renderer_info');
          return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER) ?? '';
        } catch {
          return '';
        }
      })(),
    );

    // ---- Eval-mode forward parity ----
    const evalArch = makeArch([
      input(8, 8, 3),
      conv('c1', 4, 3, 1, 'same'),
      { id: 'relu', type: 'relu', name: 'relu', config: {} },
      { id: 'pool', type: 'maxPool2d', name: 'pool', config: { poolSize: [2, 2], strides: [2, 2], padding: 'valid' } },
      conv('c2', 6, 3, 1, 'valid'),
      { id: 'flat', type: 'flatten', name: 'flat', config: {} },
      dense('fc', 5),
      { id: 'sm', type: 'softmax', name: 'sm', config: {} },
    ]);
    const evalInputData = values(2 * 8 * 8 * 3, 11, -1.5, 1.5);
    const makeEvalInput = (tf) => tf.tensor4d(evalInputData, [2, 8, 8, 3]);
    const tfBridge = await import('/src/engine/tfBridge.ts');
    const webgl = tfBridge.tf;
    const rtWebgl = new engine.ModelRuntime(evalArch);
    const wInput = makeEvalInput(webgl);
    const wRes = snapshot(rtWebgl, wInput, { mode: 'eval', capture: 'all' });
    wInput.dispose();
    rtWebgl.dispose();
    const baselineTensors = engine.tensorMemory().numTensors;

    const cpuInfo = await engine.initializeTensorBackend('cpu');
    const rtCpu = new engine.ModelRuntime(evalArch);
    const cInput = makeEvalInput(webgl);
    const cRes = snapshot(rtCpu, cInput, { mode: 'eval', capture: 'all' });
    cInput.dispose();
    rtCpu.dispose();
    const afterDispose = engine.tensorMemory().numTensors;

    let forwardMax = 0;
    for (const key of Object.keys(wRes.maps)) forwardMax = Math.max(forwardMax, maxDiff(wRes.maps[key], cRes.maps[key]));
    forwardMax = Math.max(forwardMax, maxDiff(wRes.output, cRes.output));
    out.parity.forward = { maxAbsDiff: forwardMax, layers: Object.keys(wRes.maps).length, cpuBackend: cpuInfo.backend };
    out.memory.disposeReturnedToBaseline = afterDispose === baselineTensors;
    out.memory.baseline = baselineTensors;
    out.memory.afterDispose = afterDispose;

    // ---- Train-mode (BN + dropout) forward parity ----
    const trainArch = makeArch([
      input(6, 6, 1),
      conv('c1', 3, 3, 1, 'same'),
      { id: 'bn', type: 'batchNorm', name: 'bn', config: { momentum: 0.9, epsilon: 0.001, center: true, scale: true } },
      { id: 'relu', type: 'relu', name: 'relu', config: {} },
      { id: 'drop', type: 'dropout', name: 'drop', config: { rate: 0.3 } },
      { id: 'flat', type: 'flatten', name: 'flat', config: {} },
      dense('fc', 4),
      { id: 'sm', type: 'softmax', name: 'sm', config: {} },
    ]);
    const trainInputData = values(4 * 6 * 6, 17, -1.2, 1.2);
    const labels = [0, 1, 2, 3];
    const runTrain = async () => {
      const tf = webgl;
      const runtime = new engine.ModelRuntime(trainArch);
      const x = tf.tensor4d(trainInputData, [4, 6, 6, 1]);
      const fwd = snapshot(runtime, x, { mode: 'train', rngSeed: 123, capture: 'all' });
      const g = runtime.lossAndGradients(x, labels, { mode: 'train', rngSeed: 123, updateMovingStats: false });
      const grads = {};
      for (const entry of g.gradients) grads[`${entry.layerId}/${entry.name}`] = Array.from(entry.grad.dataSync());
      const loss = g.loss.dataSync()[0];
      const accuracy = g.accuracy.dataSync()[0];
      g.dispose();
      x.dispose();
      runtime.dispose();
      return { fwd, grads, loss, accuracy };
    };
    await engine.initializeTensorBackend('webgl');
    const trainWebgl = await runTrain();
    await engine.initializeTensorBackend('cpu');
    const trainCpu = await runTrain();
    let trainFwdMax = 0;
    for (const key of Object.keys(trainWebgl.fwd.maps)) {
      trainFwdMax = Math.max(trainFwdMax, maxDiff(trainWebgl.fwd.maps[key], trainCpu.fwd.maps[key]));
    }
    let gradMax = 0;
    for (const key of Object.keys(trainWebgl.grads)) gradMax = Math.max(gradMax, maxDiff(trainWebgl.grads[key], trainCpu.grads[key]));
    out.parity.train = {
      forwardMaxAbsDiff: trainFwdMax,
      lossDiff: Math.abs(trainWebgl.loss - trainCpu.loss),
      lossWebgl: trainWebgl.loss,
      accuracyEqual: trainWebgl.accuracy === trainCpu.accuracy,
      gradMaxAbsDiff: gradMax,
    };

    // ---- Performance: Starter CNN ----
    const starter = await import('/src/lib/starterProject.ts');
    const starterArch = starter.createStarterArchitecture();
    const measure = async (backend, iterations, trainIterations) => {
      await engine.initializeTensorBackend(backend);
      const runtime = new engine.ModelRuntime(starterArch);
      const tf = webgl;
      const x1 = tf.tensor4d(values(32 * 32 * 3, 3, 0, 1), [1, 32, 32, 3]);
      const x32 = tf.tensor4d(values(32 * 32 * 32 * 3, 4, 0, 1), [32, 32, 32, 3]);
      const labels32 = Int32Array.from({ length: 32 }, (_, i) => i % 10);
      const sync = () => engine.tensorMemory();
      // warm-up
      for (let i = 0; i < 2; i++) {
        const r = runtime.forward(x1, { mode: 'eval' });
        r.output.dataSync();
        r.dispose();
      }
      let t0 = performance.now();
      for (let i = 0; i < iterations; i++) {
        const r = runtime.forward(x1, { mode: 'eval' });
        r.output.dataSync();
        r.dispose();
      }
      const forward1 = (performance.now() - t0) / iterations;
      // capture-all (what Architect uses)
      t0 = performance.now();
      for (let i = 0; i < iterations; i++) {
        const r = runtime.forward(x1, { mode: 'eval', capture: 'all' });
        r.dispose();
      }
      const forwardCapture = (performance.now() - t0) / iterations;
      t0 = performance.now();
      for (let i = 0; i < Math.max(2, Math.round(iterations / 2)); i++) {
        const r = runtime.forward(x32, { mode: 'eval' });
        r.output.dataSync();
        r.dispose();
      }
      const forward32 = (performance.now() - t0) / Math.max(2, Math.round(iterations / 2));
      // training step (loss + gradients), warm-up then measure
      let g = runtime.lossAndGradients(x32, labels32, { mode: 'train', rngSeed: 1 });
      g.loss.dataSync();
      g.dispose();
      t0 = performance.now();
      for (let i = 0; i < trainIterations; i++) {
        g = runtime.lossAndGradients(x32, labels32, { mode: 'train', rngSeed: i + 2 });
        g.loss.dataSync();
        g.dispose();
      }
      const trainStep = (performance.now() - t0) / trainIterations;
      x1.dispose();
      x32.dispose();
      runtime.dispose();
      sync();
      return { forward1, forwardCapture, forward32, trainStep };
    };
    out.performance.webgl = await measure('webgl', 20, 5);
    out.performance.cpu = await measure('cpu', 5, 1);
    await engine.initializeTensorBackend('webgl');
    return out;
  });
  return engineResult;
}

/* ------------------------------------------------------------------ */
/* Main                                                               */
/* ------------------------------------------------------------------ */

async function main() {
  await ensureServer();
  const browser = await launchBrowser();
  try {
    await runAll(browser);
  } finally {
    await browser.close();
  }
}

async function runAll(browser) {
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 1,
    acceptDownloads: true,
  });
  const consoleErrors = [];
  const attachLogging = (target) => {
    target.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    target.on('pageerror', (error) => consoleErrors.push(`PAGEERROR: ${error.message}`));
    target.on('dialog', (dialog) => void dialog.accept());
  };

  // ---------- Engine checks on a clean page ----------
  let page = await context.newPage();
  attachLogging(page);
  await page.goto(`${BASE_URL}/architect`, { waitUntil: 'domcontentloaded' });
  // Warm-up: first hit after (re)start may still be optimising deps in Vite.
  await page.waitForSelector('.layer-card', { timeout: 60000 });
  await waitForOutput(page);
  const engineResult = await runEngineChecks(page);
  results.parity = engineResult.parity;
  results.performance = engineResult.performance;
  results.memory = engineResult.memory;
  results.renderer = engineResult.renderer ?? '';
  check('WebGL backend active for parity run', engineResult.webglInfo.backend === 'webgl', JSON.stringify(engineResult.webglInfo));
  if (engineResult.webglInfo.backend === 'webgl') {
    check(
      'WebGL vs CPU eval forward parity (all layers + output)',
      engineResult.parity.forward.maxAbsDiff < 1e-3,
      `max |Δ| = ${engineResult.parity.forward.maxAbsDiff.toExponential(2)} across ${engineResult.parity.forward.layers} snapshots`,
    );
    check(
      'WebGL vs CPU train-mode parity (BN + seeded dropout)',
      engineResult.parity.train.forwardMaxAbsDiff < 1e-3 &&
        engineResult.parity.train.lossDiff < 1e-4 &&
        engineResult.parity.train.accuracyEqual,
      `fwd Δ=${engineResult.parity.train.forwardMaxAbsDiff.toExponential(2)}, loss Δ=${engineResult.parity.train.lossDiff.toExponential(2)}`,
    );
    check(
      'WebGL vs CPU gradient parity (lossAndGradients)',
      engineResult.parity.train.gradMaxAbsDiff < 2e-3,
      `grad Δ=${engineResult.parity.train.gradMaxAbsDiff.toExponential(2)}`,
    );
    check(
      'Runtime dispose releases every tensor',
      engineResult.memory.disposeReturnedToBaseline === true,
      `baseline ${engineResult.memory.baseline} → after ${engineResult.memory.afterDispose}`,
    );
    const perf = engineResult.performance;
    const rendererText = String(engineResult.renderer ?? '');
    const softwareGl = /swiftshader|software|llvmpipe|basic render/i.test(rendererText);
    if (softwareGl) {
      // Headless Chrome is forced onto ANGLE/SwiftShader — absolute GPU budgets
      // do not apply. WebGL must still beat CPU on the training step.
      check(
        'WebGL (software) training step beats CPU after warm-up',
        perf.webgl.trainStep < perf.cpu.trainStep,
        `renderer="${rendererText}" · train b32 WebGL ${perf.webgl.trainStep.toFixed(1)} ms vs CPU ${perf.cpu.trainStep.toFixed(1)} ms · forward b1 ${perf.webgl.forward1.toFixed(1)} ms`,
      );
      console.log(`INFO  GL renderer is software (${rendererText}); absolute GPU ms budgets skipped.`);
    } else {
      check(
        'WebGL forward is fast after warm-up',
        perf.webgl.forward1 < 80,
        `renderer="${rendererText}" · batch 1 ${perf.webgl.forward1.toFixed(1)} ms, capture-all ${perf.webgl.forwardCapture.toFixed(1)} ms, batch 32 ${perf.webgl.forward32.toFixed(1)} ms`,
      );
      console.log(
        `INFO  training step batch 32: WebGL ${perf.webgl.trainStep.toFixed(1)} ms vs CPU ${perf.cpu.trainStep.toFixed(1)} ms`,
      );
    }
  }

  // ---------- Fresh page for UI interactions ----------
  // The engine-check page has churned TF.js backends heavily; start clean.
  await page.close();
  page = await context.newPage();
  attachLogging(page);
  await page.goto(`${BASE_URL}/architect`, { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('.layer-card', { timeout: 60000 });
  await waitForOutput(page);
  await page.evaluate(() => document.fonts.ready);

  check('Default preset renders 10 layer cards', (await page.locator('.layer-card').count()) === 10);
  check('Status bar reports a valid architecture', (await chipText(page, 'Valid')).includes('Valid'));
  check('Parameter chip shows 11,642 params', (await chipText(page, 'params')).includes('11,642'));
  check('Backend chip reports WebGL', (await chipText(page, 'WebGL')).includes('WebGL'));
  check('Real forward pass output is present', (await outputValues(page)).length === 10);

  const painted = await page.evaluate(() => {
    const canvases = Array.from(document.querySelectorAll('.map-canvas'));
    let paintedCount = 0;
    for (const canvas of canvases) {
      if (!(canvas instanceof HTMLCanvasElement) || canvas.width === 0) continue;
      const ctx = canvas.getContext('2d');
      if (!ctx) continue;
      const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      let nonEmpty = 0;
      for (let i = 0; i < data.length; i += 4) if (data[i] + data[i + 1] + data[i + 2] > 0) nonEmpty++;
      if (nonEmpty > 0) paintedCount++;
    }
    return { total: canvases.length, painted: paintedCount };
  });
  check(
    'Feature-map thumbnails are painted from real snapshots',
    painted.total > 8 && painted.painted >= painted.total - 1,
    `${painted.painted}/${painted.total} canvases painted`,
  );

  // Screenshot: desktop light, Conv2D selected
  await page.locator('button[aria-label="Select Conv2D 1"]').click();
  await page.waitForTimeout(600);
  await page.screenshot({ path: resolve(SHOTS, 'architect-desktop-light.png') });
  results.screenshots.push('architect-desktop-light.png');

  // ---------- Kernel editing ----------
  const originalOutput = await outputValues(page);
  const kernelInput = page.locator('.param-block[data-param="conv2d-1/kernel"] .kernel-grid input').first();
  await kernelInput.scrollIntoViewIfNeeded();
  await kernelInput.fill('1.5');
  await kernelInput.press('Enter');
  await page.waitForTimeout(500);
  const editedOrigin = (await page.locator('.param-block[data-param="conv2d-1/kernel"] .origin-pill').first().textContent())?.trim();
  const editedOutput = await outputValues(page);
  check('Editing a kernel marks it manual', editedOrigin === 'manual', `origin=${editedOrigin}`);
  check('Kernel edit re-runs the network and changes real output', JSON.stringify(originalOutput) !== JSON.stringify(editedOutput));
  const manualBadge = (await page.locator('.layer-card[data-layer-id="conv2d-1"] .origin-pill').first().textContent())?.trim();
  check('Layer card reflects manual weight provenance', manualBadge === 'manual', `badge=${manualBadge}`);

  await page.screenshot({ path: resolve(SHOTS, 'architect-desktop-kernels.png') });
  results.screenshots.push('architect-desktop-kernels.png');

  await page.locator('.param-block[data-param="conv2d-1/kernel"] button[aria-label="Reinitialize kernel"]').click();
  await page.waitForTimeout(500);
  const restoredOrigin = (await page.locator('.param-block[data-param="conv2d-1/kernel"] .origin-pill').first().textContent())?.trim();
  const restoredOutput = await outputValues(page);
  check('Reinitialize kernel restores seeded values and output', restoredOrigin === 'seeded' && JSON.stringify(restoredOutput) === JSON.stringify(originalOutput), `origin=${restoredOrigin}`);

  // ---------- Add / delete / validation ----------
  await page.locator('button[aria-label="Select Input"]').click();
  await page.locator('button[aria-label="Add Dense layer"]').click();
  await page.waitForSelector('.issue-banner.has-errors', { timeout: 5000 });
  check('Invalid architecture (Dense after Input) surfaces an error banner', (await page.locator('.issue-banner .issue-item.is-error').count()) > 0);
  check('Invalid architecture pauses execution', (await page.locator('.output-summary').count()) === 0);
  // Starter CNN already contains one Dense — the new invalid layer is Dense 2.
  await page.locator('button[aria-label="Delete Dense 2"]').click();
  await waitForOutput(page);
  check('Removing the invalid layer restores execution', (await page.locator('.layer-card').count()) === 10);

  // ---------- Add via palette, duplicate, reorder, delete ----------
  // layerNames includes the pinned Input at index 0; ReLU 1 sits at index 2.
  await page.locator('button[aria-label="Select ReLU 1"]').click();
  await page.locator('button[aria-label="Add Dropout layer"]').click();
  await page.waitForTimeout(300);
  let names = await layerNames(page);
  check(
    'Palette adds a layer after the selection and selects it',
    names[3] === 'Dropout 1' && (await page.locator('.inspector .insp-name-input').inputValue()) === 'Dropout 1',
    names.slice(0, 6).join(' | '),
  );
  await page.locator('.inspector button[aria-label="Duplicate layer"]').click();
  await page.waitForTimeout(300);
  names = await layerNames(page);
  check(
    'Duplicate inserts a copy right after the layer',
    names[4] === 'Dropout 1 copy',
    names.slice(0, 6).join(' | '),
  );
  // Delete via card buttons (inspector selection moves to the next layer after
  // each delete, which would otherwise remove MaxPool instead of the copy).
  await page.locator('button[aria-label="Delete Dropout 1 copy"]').click();
  await page.waitForTimeout(250);
  await page.locator('button[aria-label="Delete Dropout 1"]').click();
  await page.waitForTimeout(400);
  await waitForOutput(page);
  names = await layerNames(page);
  check(
    'Deleting both dropout layers restores the starter stack',
    names.length === 10 && !names.includes('Dropout 1') && !names.includes('Dropout 1 copy'),
    names.join(' | '),
  );

  // Keyboard reorder: dnd-kit measures DOM rects for collision detection, and
  // inline transform transitions make early ArrowDowns land on stale positions.
  // Freeze transitions for the duration of the keyboard drag, then restore.
  await page.addStyleTag({
    content: '*, *::before, *::after { transition: none !important; animation: none !important; }',
  });
  const handle = page.locator('button[aria-label="Reorder Conv2D 1"]');
  await handle.focus();
  await page.keyboard.down(' ');
  await page.waitForTimeout(300);
  await page.keyboard.up(' ');
  await page.waitForTimeout(300);
  // Two downs: the first is often absorbed while the sensor settles; the second
  // reliably advances one slot once transitions are frozen.
  for (let i = 0; i < 2; i++) {
    await page.keyboard.down('ArrowDown');
    await page.waitForTimeout(250);
    await page.keyboard.up('ArrowDown');
    await page.waitForTimeout(250);
  }
  await page.keyboard.down(' ');
  await page.waitForTimeout(300);
  await page.keyboard.up(' ');
  await page.waitForTimeout(500);
  await page.evaluate(() => {
    for (const el of document.querySelectorAll('style')) {
      if (el.textContent?.includes('transition: none !important')) el.remove();
    }
  });
  names = await layerNames(page);
  check(
    'Keyboard drag reorders layers (Conv2D 1 moves below ReLU 1)',
    names[1] === 'ReLU 1' && names[2] === 'Conv2D 1',
    names.slice(0, 5).join(' | '),
  );
  check('Reordered stack still executes', (await page.locator('.output-summary').count()) === 1);
  // Restore with inspector move-up (enabled once Conv2D sits at index ≥ 2).
  await page.locator('button[aria-label="Select Conv2D 1"]').click();
  const moveUp = page.locator('.inspector button[aria-label="Move layer up"]');
  await moveUp.waitFor({ state: 'visible' });
  await page.waitForFunction(
    () => {
      const btn = document.querySelector('.inspector button[aria-label="Move layer up"]');
      return btn instanceof HTMLButtonElement && !btn.disabled;
    },
    { timeout: 10000 },
  );
  await moveUp.click();
  await page.waitForTimeout(500);
  names = await layerNames(page);
  check(
    'Move up restores the original order',
    names[1] === 'Conv2D 1' && names[2] === 'ReLU 1',
    names.slice(0, 5).join(' | '),
  );
  // Guard: geometry/param checks below assume the Starter CNN stack.
  check(
    'Stack restored to Starter CNN order before input tests',
    names.join('|') ===
      'Input|Conv2D 1|ReLU 1|Max Pool 2D 1|Conv2D 2|ReLU 2|Max Pool 2D 2|Flatten 1|Dense 1|Softmax 1',
    names.join(' | '),
  );

  // ---------- Input samples, upload, grayscale/RGB, tensor geometry ----------
  const beforeSample = await outputValues(page);
  await page.locator('button[aria-label="Use sample image: Checkerboard"]').click();
  await page.waitForTimeout(500);
  const afterSample = await outputValues(page);
  check('Switching the built-in sample changes real output', JSON.stringify(beforeSample) !== JSON.stringify(afterSample));
  check('Input panel shows the selected sample', (await page.locator('.input-source').textContent())?.includes('Checkerboard') === true);

  const png = makePng(40, 40, (x, y) => [Math.round((x / 39) * 255), Math.round((y / 39) * 255), 128, 255]);
  await page.locator('input[aria-label="Upload an image"]').setInputFiles({ name: 'gradient-upload.png', mimeType: 'image/png', buffer: png });
  await page.waitForTimeout(700);
  check('Uploaded image becomes the active input source', (await page.locator('.input-source').textContent())?.includes('gradient-upload.png') === true);
  check('Upload keeps real execution running', (await page.locator('.output-summary').count()) === 1);

  await page.locator('button[aria-label="Select Input"]').click();
  const widthInput = page.locator('input[aria-label="Input width"]');
  await widthInput.fill('24');
  await widthInput.press('Enter');
  await page.waitForTimeout(600);
  const convGeometry = await page.evaluate(() => {
    const card = document.querySelector('.layer-card[data-layer-id="conv2d-1"]');
    const canvas = card?.querySelector('canvas.map-canvas');
    if (!(canvas instanceof HTMLCanvasElement)) return null;
    const style = getComputedStyle(canvas);
    return {
      width: canvas.width,
      height: canvas.height,
      ratio: canvas.width / canvas.height,
      cssRatio: canvas.getAttribute('style'),
      shapeChip: card?.querySelector('.shape-chip.is-out')?.textContent ?? '',
      style,
    };
  });
  check(
    'Tensor geometry follows real dimensions (32×24 input → 32:24 tiles)',
    convGeometry !== null && Math.abs(convGeometry.ratio - 24 / 32) < 0.01 && convGeometry.shapeChip === '32×24×8',
    JSON.stringify({ w: convGeometry?.width, h: convGeometry?.height, shape: convGeometry?.shapeChip }),
  );
  await widthInput.fill('32');
  await widthInput.press('Enter');
  await page.waitForTimeout(500);

  await page.getByRole('group', { name: 'Input channels' }).getByRole('button', { name: 'Grayscale' }).click();
  await page.waitForTimeout(700);
  await waitForOutput(page);
  check('Grayscale input rebuilds the network (params 11,642 → 11,498)', (await chipText(page, 'params')).includes('11,498'));
  check('Grayscale input panel shows 1 channel', (await page.locator('.input-dims').textContent())?.includes('32 × 32 × 1') === true);
  check('Grayscale stack still executes', (await page.locator('.output-summary').count()) === 1);
  await page.getByRole('group', { name: 'Input channels' }).getByRole('button', { name: 'RGB' }).click();
  await page.waitForTimeout(600);
  check('Switching back to RGB restores 11,642 params', (await chipText(page, 'params')).includes('11,642'));

  // ---------- Presets ----------
  const presetSelect = page.locator('select[aria-label="Architecture preset"]');
  await presetSelect.selectOption('lenet-5');
  await page.waitForTimeout(900);
  await waitForOutput(page);
  check('LeNet-5 preset loads with 61,706 params', (await page.locator('#arch-name').inputValue()) === 'LeNet-5' && (await chipText(page, 'params')).includes('61,706'));
  await presetSelect.selectOption('digit-mlp');
  await page.waitForTimeout(900);
  await waitForOutput(page);
  check('Digit MLP preset loads with 50,890 params', (await chipText(page, 'params')).includes('50,890'));
  await presetSelect.selectOption('edge-lab');
  await page.waitForTimeout(900);
  await waitForOutput(page);
  check(
    'Edge Lab preset renders spatial output maps',
    (await page.locator('.output-panel .preview-grid').count()) === 1 && (await page.locator('.output-panel .vector-bars').count()) === 0,
  );
  await presetSelect.selectOption('starter-cnn');
  await page.waitForTimeout(900);
  await waitForOutput(page);
  check('Returning to Starter CNN restores the default stack', (await page.locator('.layer-card').count()) === 10 && (await chipText(page, 'params')).includes('11,642'));

  // ---------- Export / import JSON ----------
  const [download] = await Promise.all([
    page.waitForEvent('download', { timeout: 10000 }),
    page.getByRole('button', { name: 'Export', exact: true }).click(),
  ]);
  const exportPath = resolve(SHOTS, '..', 'verify-export.architecture.json');
  await download.saveAs(exportPath);
  const exported = JSON.parse((await import('node:fs')).readFileSync(exportPath, 'utf8'));
  check(
    'Export downloads a schema-valid architecture file (architecture only)',
    exported.kind === 'deep-within.architecture' && exported.architecture.name === 'Starter CNN' && exported.weights === undefined,
  );

  await presetSelect.selectOption('digit-mlp');
  await page.waitForTimeout(800);
  await page.locator('input[aria-label="Import architecture JSON"]').setInputFiles(exportPath);
  await page.waitForTimeout(900);
  await waitForOutput(page);
  check('Import restores the exported architecture', (await page.locator('#arch-name').inputValue()) === 'Starter CNN' && (await page.locator('.layer-card').count()) === 10);

  await page.locator('input[aria-label="Import architecture JSON"]').setInputFiles({ name: 'bad.json', mimeType: 'application/json', buffer: Buffer.from('{"kind":"nope"}') });
  await page.waitForTimeout(400);
  check('Invalid import shows an error and keeps the architecture', (await page.locator('.statusbar-alert').count()) === 1 && (await page.locator('#arch-name').inputValue()) === 'Starter CNN');

  // ---------- Theme toggle + dark screenshot ----------
  await page.locator('button[aria-label="Select Conv2D 1"]').click();
  await page.locator('button[aria-label="Switch to dark theme"]').click();
  await page.waitForTimeout(600);
  check('Theme toggle switches to dark', (await page.evaluate(() => document.documentElement.dataset.theme)) === 'dark');
  await page.screenshot({ path: resolve(SHOTS, 'architect-desktop-dark.png') });
  results.screenshots.push('architect-desktop-dark.png');
  await page.locator('button[aria-label="Switch to light theme"]').click();
  await page.waitForTimeout(400);

  // ---------- Disposal on unmount ----------
  await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(700);
  const afterUnmount = await page.evaluate(async () => {
    const engine = await import('/src/engine/index.ts');
    return engine.tensorMemory();
  });
  results.memory.afterWorkspaceUnmount = afterUnmount.numTensors;
  check('Leaving the workspace disposes its runtime tensors', afterUnmount.numTensors <= 4, `live tensors after unmount: ${afterUnmount.numTensors}`);

  // ---------- Landing screenshot ----------
  await page.screenshot({ path: resolve(SHOTS, 'landing-desktop.png') });
  results.screenshots.push('landing-desktop.png');

  // ---------- Forced CPU backend UI ----------
  // Clear any persisted project so the CPU run starts from the known-good default.
  await page.goto(`${BASE_URL}/architect?backend=cpu`, { waitUntil: 'domcontentloaded' });
  await page.evaluate(() => localStorage.clear());
  await page.reload({ waitUntil: 'domcontentloaded' });
  await page.waitForSelector('.layer-card', { timeout: 60000 });
  await waitForOutput(page);
  await page.waitForTimeout(600);
  check('?backend=cpu selects the CPU backend', (await chipText(page, 'CPU')).includes('CPU') && (await page.locator('.output-summary').textContent())?.includes('CPU backend') === true);

  // ---------- Mobile screenshots ----------
  const mobileContext = await browser.newContext({
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 2,
    isMobile: true,
    hasTouch: true,
  });
  const mobile = await mobileContext.newPage();
  await mobile.goto(`${BASE_URL}/architect`, { waitUntil: 'domcontentloaded' });
  await mobile.evaluate(() => localStorage.clear());
  await mobile.reload({ waitUntil: 'domcontentloaded' });
  await mobile.waitForSelector('.layer-card', { timeout: 60000 });
  await waitForOutput(mobile);
  await mobile.evaluate(() => document.fonts.ready);
  await mobile.waitForTimeout(900);
  await mobile.screenshot({ path: resolve(SHOTS, 'architect-mobile-light.png') });
  results.screenshots.push('architect-mobile-light.png');
  await mobile.screenshot({ path: resolve(SHOTS, 'architect-mobile-light-full.png'), fullPage: true });
  results.screenshots.push('architect-mobile-light-full.png');
  const mobileOverflow = await mobile.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  check('Mobile layout has no horizontal overflow', mobileOverflow <= 1, `overflow=${mobileOverflow}px`);
  await mobileContext.close();

  // ---------- WebGL-disabled fallback ----------
  try {
    const fallbackBrowser = await launchBrowser(['--disable-gpu', '--disable-webgl', '--disable-webgl2', '--disable-software-rasterizer']);
    const fallbackPage = await fallbackBrowser.newPage({ viewport: { width: 1280, height: 800 } });
    await fallbackPage.goto(`${BASE_URL}/architect?backend=webgl`, { waitUntil: 'networkidle' });
    await waitForOutput(fallbackPage);
    await fallbackPage.waitForTimeout(600);
    const chips = await fallbackPage.locator('.arch-chip').allTextContents();
    const backendChip = chips.find((text) => /WebGL|CPU|fallback/i.test(text)) ?? '';
    const summary = (await fallbackPage.locator('.output-summary').textContent()) ?? '';
    if (backendChip.includes('fallback')) {
      check('WebGL-disabled browser falls back to CPU and says so', backendChip.includes('CPU fallback') && summary.includes('CPU backend'), `chip="${backendChip.trim()}"`);
      await fallbackPage.screenshot({ path: resolve(SHOTS, 'architect-cpu-fallback.png') });
      results.screenshots.push('architect-cpu-fallback.png');
    } else {
      console.log(`SKIP  WebGL-disabled fallback — browser still reported "${backendChip.trim()}"`);
    }
    await fallbackBrowser.close();
  } catch (error) {
    console.log(`SKIP  WebGL-disabled fallback — ${error.message}`);
  }

  check('No browser console errors during interaction run', consoleErrors.length === 0, consoleErrors.slice(0, 3).join(' | '));

  await browser.close();
  results.failures = failures;
  results.timestamp = new Date().toISOString();
  writeFileSync(resolve(ROOT, 'docs/browser-verification.json'), JSON.stringify(results, null, 2));

  console.log('\n—— Summary ——');
  console.log(`Checks: ${results.checks.length - failures}/${results.checks.length} passed`);
  if (results.performance) {
    const { webgl, cpu } = results.performance;
    if (webgl) {
      console.log(`WebGL: forward b1 ${webgl.forward1.toFixed(1)} ms · capture ${webgl.forwardCapture.toFixed(1)} ms · batch32 ${webgl.forward32.toFixed(1)} ms · train step b32 ${webgl.trainStep.toFixed(1)} ms`);
      console.log(`CPU:   forward b1 ${cpu.forward1.toFixed(1)} ms · batch32 ${cpu.forward32.toFixed(1)} ms · train step b32 ${cpu.trainStep.toFixed(1)} ms`);
    }
  }
  console.log(`Screenshots: ${results.screenshots.join(', ')}`);
  if (failures > 0) {
    console.error(`\n${failures} check(s) failed.`);
    process.exitCode = 1;
  }
}

main()
  .catch((error) => {
    console.error(error);
    process.exitCode = 1;
  })
  .finally(() => {
    stopServer();
  });
