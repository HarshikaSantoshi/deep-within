# Deep Within — Handoff & Technical Plan

> **Deep learning, made visible.**
> Continuity document for engineers (human or AI) picking this project up.
> Product requirements live in [`DEEP_WITHIN_SPEC.md`](./DEEP_WITHIN_SPEC.md).
> This file records what exists, what was decided, why, and what comes next.

---

## 1. Status snapshot

**Phase 0 (Foundation) — complete. Phase 1 (Tensor engine & layer registry) — complete.
Phases 2–6B implemented. Phases 7A and 7B are complete as one local release candidate.** The release gate passed. See §15.7 for review links and outstanding hardware and deployment checks. No deployment has been made.

What exists now:

| Area | Location | State |
|------|----------|-------|
| Product spec | `DEEP_WITHIN_SPEC.md` | All requirements consolidated |
| Handoff / plan | `HANDOFF.md` | This document |
| Build scaffold | `package.json`, `vite.config.ts`, `tsconfig.json`, `eslint.config.js`, `index.html` | `dev`, `build`, `typecheck`, `lint`, `test`, `test:coverage`, `verify:browser` |
| App shell | `src/App.tsx`, `src/main.tsx`, routes | Landing + Architect + Microscope + Experiment + Implement workspaces; theme boot script |
| Design tokens | `src/styles/tokens.css`, `src/styles/base.css`, `src/design/tokens.ts` | Light + dark themes, typography, motion, canvas colormap mirrors |
| Shared types | `src/types/*.ts` | Zod schema-first types for layers, architectures, projects, weights, engine, datasets, training, codegen, experiments, viz |
| Tensor engine | `src/engine/*` | PRNG, seeded initializers, padding math, receptive fields, shape inference, layer registry (all 13 layers), WeightStore, ModelRuntime (forward, snapshots, loss/gradients, inspection), resource guards, weights export |
| State | `src/state/*` | `projectStore` (architecture, selection, persistence), `runtimeStore` (live ModelRuntime, report, snapshots) |
| Architect UI | `src/features/architect/*` | Palette, TensorStack, LayerCard/Inspector, StatusBar, IssueBanner, kernel editing, inputs, import/export |
| Microscope UI | `src/features/microscope/*` | `traceMath.ts` (pure trace arithmetic), `ConvTrace` (maps, patch/kernel/products grids, summation, playback), `MicroscopeWorkspace` shell, `LayerTrace` and `layerTraceMath.ts` for Phase 3B, `/microscope` route |
| Experiment | `src/features/experiment/`, `src/training/`, `public/data/` | Bundled, local and XOR datasets, Architect training, A/B trials, gradient and update inspection, inference, transfer and complete model export |
| Implement | `src/features/implement/`, `src/codegen/` | Python generator, layer mapping, copy, Python download, architecture and weights JSON |
| Library | `src/experiments/`, `src/features/experiments/`, `src/state/guide.ts` | Eight guided experiments at `/experiments` with separate temporary projects and training sessions |
| Release | `src/features/landing/`, `Spatial.tsx`, `public/`, `vercel.json` | Live demo, spatial playback, responsive workspaces, MIT license and static host configuration |
| Tests | `src/**/*.test.ts(x)` | 360 tests passed in 37 files. See §15.7 for the release gate. |
| Browser verification | `scripts/verify-browser.mjs` | **48/48 checks pass**; results in `docs/browser-verification.json` (Phase 2 run — not re-run for Phase 3A) |
| Screenshots | `docs/screenshots/` | Desktop light/dark/kernels, landing, mobile, CPU fallback |

Phase 5 — see [framework verification](docs/FRAMEWORK_PARITY.md) and [engineering notes](docs/ENGINEERING_NOTES.md). The v1 reference lives under verification/framework-parity/v1. Keep v1 read-only. Require independent review and a new numbered baseline for any semantic or tolerance change.

Historical Phase 4 gate (Windows, 2026-12-27) — full typecheck and Vite production build passed. Vite flagged a 922 kB shared chunk. Full lint had zero errors and one Fast Refresh warning. Moved the percentage helper to the format module and focused lint passed. Full Vitest ran 338 tests, 337 passed and one landing copy assertion failed. Restored the decorative placeholders disclosure and all four App tests passed on the focused rerun.
Browser: `npm run verify:browser` (48/48, Phase 2 run) with WebGL (SwiftShader
in headless Chrome) vs CPU parity ≤ 5e-7 and real Architect interactions.
**Review the release candidate locally** at http://127.0.0.1:5188/. See §15.7. No commits, pushes or deployments. This workspace has no Git metadata.

---

## 2. Commands

```bash
npm install            # install dependencies
npm run dev            # Vite dev server (http://localhost:5173)
npm run build          # tsc --noEmit && vite build
npm run preview        # serve production build
npm run typecheck      # tsc --noEmit (strict, noUncheckedIndexedAccess)
npm run lint           # ESLint 10 flat config (typescript-eslint, react-hooks)
npm test               # Vitest run (jsdom)
npm run test:watch     # Vitest watch
npm run test:coverage  # Vitest + v8 coverage
npm run verify:browser # Playwright/Chrome end-to-end Architect checks (needs dev server)
```

---

## 3. Dependencies (installed and pinned in `package-lock.json`)

**Runtime**

| Package | Why |
|---------|-----|
| `react` 19, `react-dom` 19 | UI |
| `@tensorflow/tfjs` 4.22 | Real tensor computation, WebGL + CPU backends, `tf.layers` used only as a parity oracle in tests |
| `zod` 4 | Schema-first shared types; runtime validation for JSON import, persistence, codegen options |
| `zustand` 5 | Small external store for cross-workspace synchronized state |
| `react-router-dom` 7 | Landing / workspace / experiments routes |
| `@dnd-kit/core` + `sortable` + `utilities` | Accessible layer reordering in Architect |
| `highlight.js` 11 | Python syntax highlighting in Implement |
| `@fontsource-variable/inter`, `fraunces`, `jetbrains-mono` | Self-hosted typography (no external font requests) |

**Dev:** `vite` 7, `@vitejs/plugin-react` 5, `typescript` 5.9 (strict; kept on
5.x because `typescript-eslint` 8 does not yet support TS 7), `vitest` 5,
`@vitest/coverage-v8` 5, `jsdom` 27, `@testing-library/react` 16,
`@testing-library/jest-dom` 8, `@testing-library/user-event` 14,
`eslint` 10, `@eslint/js` 10, `typescript-eslint` 8,
`eslint-plugin-react-hooks`, `eslint-plugin-react-refresh`, `globals`.

**Deliberately not used**

- No charting library: charts/curves/diagrams are custom SVG/canvas so they
  match the laboratory aesthetic and show real values precisely.
- No CSS framework: tokens + component CSS keep the design bespoke and the
  bundle lean.
- No backend, auth, analytics, paid APIs or LLM SDKs.

---

## 4. Proposed architecture

```
src/
  main.tsx, App.tsx            App shell (Phase 2 replaces placeholder)
  styles/                      tokens.css (themes) + base.css (reset, a11y)
  design/tokens.ts             Canvas colormap mirrors + sampleColormap()

  types/                       Schema-first shared contracts (Phase 0 ✔)
    layers.ts                  zod layer configs + LayerNode discriminated union
    architecture.ts            Architecture + ArchitectureFile
    project.ts                 localStorage project schema/keys
    weights.ts                 WeightOrigin, ParameterSnapshot, WeightsFile
    engine.ts                  ShapeReport, LayerInference, RF, resource limits
    dataset.ts                 DatasetId, manifest schema, DatasetBundle
    training.ts                TrainingConfig, metrics, status, summaries
    codegen.ts                 CodegenOptions, GeneratedFile, CodegenResult
    experiments.ts             ExperimentId, ExperimentDefinition
    viz.ts                     TensorSnapshot, FeatureMapPreview

  engine/                      (Phase 1 ✔) — pure TS + TF.js, no React
    index.ts                   Public API barrel
    errors.ts                  EngineError + stable error codes
    prng.ts                    hashSeed, mulberry32, createRandom (Box–Muller)
    initializers.ts            Glorot/He/LeCun/random normal + fan scales
    padding.ts                 TF-style same/valid math (single source of truth)
    receptiveField.ts          RF transitions + pixel bounds
    shapeInference.ts          inferArchitecture(): ShapeReport (pure, sync)
    registry/
      types.ts                 LayerDefinition contract, ParamSpec, ForwardContext
      input.ts, conv.ts, activations.ts, pooling.ts, normalization.ts, head.ts
      index.ts                 LAYER_DEFINITIONS + typed dispatch helpers
    weights.ts                 WeightStore (variables + provenance), buildWeightsFile
    runtime.ts                 ModelRuntime: forward, snapshots, lossAndGradients,
                               inspectGradients, exportWeights, dispose
    resources.ts               estimateResources + checkResourceLimits
    fingerprint.ts             stable structural fingerprint
    testUtils.ts               Test-only layer/architecture factories
    reference/                 Test-only: cpuReference.ts, parity.test.ts,
                               gradients.test.ts
    *.test.ts                  prng, padding, initializers, receptiveField,
                               shapeInference, weights, resources, runtime

  training/ (Phase 4)          Trainer, optimizer lifecycle, local datasets, drawing and model export
  datasets/ (Phase 4)          Planned: MNIST loader, synthetic sets, drawing

  codegen/                     (Phase 5) — pure functions
    common.ts, pytorch.ts, keras.ts, validate.ts, index.ts

  state/                       (Phase 2) zustand stores: project, runtime,
                               training, UI/selection, theme
  features/
    landing/
    architect/                 (Phase 2)
    microscope/                (Phase 3A) traceMath.ts (pure conv arithmetic),
                               ConvTrace.tsx, TraceMap.tsx, TraceGrid.tsx,
                               colors.ts, MicroscopeWorkspace.tsx + CSS
    experiment/                Training, monitoring, drawing, transfer
    implement/                 Code browser, layer links and JSON exchange
    experiments/               Phase 6B gallery and guides
  components/
    ui/                        Buttons, sliders, tabs, toggles, dialogs, code
    viz/                       TensorStack, FeatureMapCanvas, KernelGrid, ...
  experiments/                 (Phase 6B) 8 curated preset definitions
  lib/                         formatting, math, hooks (reduced motion, etc.)
  test/setup.ts                jest-dom + cleanup
scripts/                       (Phase 4+) fetch-mnist.mjs, verify-codegen.py
public/data/                   MNIST, Fashion-MNIST and CIFAR-10 subsets, labels and manifests
```

**Data flow (single source of truth):**

```
Architecture (zod-validated, persisted, exportable)
   │
   ├─▶ shapeInference.inferArchitecture()  ──▶ ShapeReport (pure)
   │        used by: Architect UI, params, resource guard, codegen
   │
   ├─▶ ModelRuntime (WeightStore + tf.Variables, seeded init)
   │        │
   │        ├─ forward(input, mode, capture) ─▶ real tensors
   │        │        ├─▶ snapshots ─▶ TensorStack / feature maps
   │        │        └─▶ traces    ─▶ Microscope
   │        │
   │        ├─ TrainingController ─▶ real metrics, gradients, weight updates,
   │        │                         snapshots, provenance (trained)
   │        └─ exportWeights() ─▶ WeightsFile (separate from architecture)
   │
   └─▶ codegen.generateCode(architecture, report, options) ─▶ PyTorch / Keras
```

**Cross-workspace synchronization** — Zustand projectStore holds the active architecture, seed and layer selection. Architect, Microscope and Implement use runtimeStore with per-route runtime ownership. On disposal, manual and transferred parameters are preserved as plain JS data and restored on a matching structural fingerprint. The Experiment trainer owns a separate compact or Architect CNN. Explicit transfer copies a snapshot to the inspection workspaces. The router owns navigation and themeStore owns the theme.

---

## 5. Core technical decisions

### 5.1 Canonical conventions

- **Layout:** NHWC (channels last) everywhere internally — matches TF.js and
  Keras. Spatial shape `[H, W, C]`, flat shape `[features]`, dtype `float32`.
- **Inputs:** `H × W × C` with `C ∈ {1, 3}`; pixel values normalized to `[0, 1]`.
- **Padding:** TensorFlow/Keras `same` semantics: `out = ceil(in / stride)`,
  `totalPad = max((out - 1) * stride + k - in, 0)`, `padBefore = floor(totalPad / 2)`,
  extra row/column at the **bottom/right**. `valid`: `out = floor((in - k) / stride) + 1`.
  PyTorch codegen emits explicit `F.pad` with these computed literals.
- **Flatten:** row-major over NHWC (`h` outer, `c` inner). PyTorch codegen
  emits `x.permute(0, 2, 3, 1).reshape(x.size(0), -1)` at the Flatten layer so
  the flat order matches the engine and Keras exactly.
- **Weight layouts (engine):**
  - Conv2D kernel `[kh, kw, inC, outC]` (TF.js native), bias `[outC]`
  - Dense kernel `[inFeatures, units]`, bias `[units]`
  - BatchNorm: `gamma [C]`, `beta [C]`, `movingMean [C]`, `movingVariance [C]`
  - PyTorch codegen transposes conv kernels to `[outC, inC, kh, kw]` and dense
    kernels to `[units, inFeatures]`.
- **Topology:** sequential stack; first layer must be `input`; exactly one
  input layer. Branching is expressed only through Experiment A/B compare.

### 5.2 Manual graph engine, not `tf.layers`

We execute layers ourselves with `tf.*` ops and own the `tf.Variable`s. Reasons:
per-layer intermediate capture, editable kernels, CPU-seeded deterministic
initialization, per-parameter provenance, custom BatchNorm/Dropout semantics,
gradient inspection and reliable disposal. `tf.layers` is used **only** in
parity tests as an independent reference implementation.

### 5.3 Seeded initialization and reproducibility

- Own PRNG (`sfc32` / `mulberry32`) + FNV-1a `hashSeed(arch.seed, layerId, paramName)`.
  Deriving each parameter's seed from its layer id means inserting/reordering
  layers does not reshuffle other layers' initialized weights.
- Weights are generated in JS `Float32Array`s (uniform, Box–Muller normal) and
  uploaded with `tf.tensor` — deterministic across CPU/WebGL.
- Dropout masks are generated from a seeded CPU PRNG keyed by
  `(runSeed, step, layerId, callIndex)`, uploaded as tensors — deterministic.
- Dataset shuffles use the same PRNG keyed by `(config.seed, epoch)`.
- Caveat: WebGL reductions are not bit-exact across GPUs/browsers. "Reproducible"
  means identical seeds → identical initialization and masks; training
  trajectories may differ at float rounding level. Tests run on the CPU backend.

### 5.4 Training & loss semantics

- Optimizers map to `tf.train.{sgd, momentum, adam, rmsprop}`. Slot variables
  are created by TF.js and must be disposed/cleaned when the run ends.
- **Fused softmax cross-entropy:** loss is always computed with
  `tf.losses.softmaxCrossEntropy(oneHot(labels), logits)`. If the architecture
  ends with a `softmax` layer, that layer is *fused into the loss* during
  training (its separate forward is skipped; predictions for accuracy are
  `argmax` of logits). If the last layer is not softmax, its output is treated
  as logits. This avoids double-softmax and is numerically stable.
  - Keras preserves a final Softmax for inference and uses its input for fused logits loss.
  - PyTorch codegen: model exposes probabilities (`forward`) for fidelity and
    logits (`forward_logits`) for training with `nn.CrossEntropyLoss`; inference
    applies softmax. Codegen tests assert both paths agree with the engine.
- **BatchNorm:** channel axis (last). Train mode normalizes with batch moments
  over `(batch, H, W)` (or `batch` for flat inputs) and updates moving stats
  with Keras convention (`moving = moving * momentum + batchStat * (1 - momentum)`).
  Eval mode uses moving stats. Pinned by parity tests in Phase 1 (§5.9):
  biased variance, momentum decays the old statistic, batch size 1 flat →
  output equals beta, moving variance → momentum.
- **Average pooling `same`:** padded cells are excluded from the divisor.
  Because TF.js's `avgPool` gradient is wrong for `same` at borders (§5.9), the
  engine implements it with explicit zero padding and a valid-count mask pool;
  gradients are finite-difference verified.
- **Dropout:** inverted dropout (`x * mask / (1 - rate)`) in train mode;
  identity in eval mode. Real mask captured for Microscope.
- **Metrics:** batch loss/accuracy are read from real tensors; epoch loss is
  the sample-weighted mean of batch losses; validation runs in eval mode over
  the fixed validation split. A/B runs use the same manifest splits, the same
  sample order (seed + epoch), and explicit independent settings. Runs execute
  sequentially to bound GPU memory. Timings measure training batch work.
  FLOPs/MACs are labelled theoretical estimates.
- **Lifecycle:** `idle → running ⇄ paused → stopping → stopped | completed | error`.
  Pause/stop are checked between batches (and during pause the gate promise
  resolves with abort). TF.js ops themselves are not cancellable mid-kernel.
  Experiment owns a separate run in an app-scoped session. Route unmount pauses the run. Reset and app teardown dispose the trainer. End-of-run cleanup disposes optimizer slots.

### 5.5 Weight provenance

`WeightOrigin = 'initialized' | 'manual' | 'trained'`, tracked per parameter in
the WeightStore. Seeded init → `initialized`; any kernel/weight edit →
`manual`; any real optimizer update → `trained`. "Reinitialize" resets to
`initialized`. Architecture JSON never contains weights; `WeightsFile`
(`deep-within.weights`) stores flat values in canonical layouts plus origin,
shape, trainable flag and an architecture fingerprint.

### 5.6 State, persistence, import/export

- **Implemented persistence is a single key** `deep-within.project.v1`
  (`src/state/persistence.ts`, zod-validated). This is a **deliberate
  simplification** of the multi-project model sketched in
  `src/types/project.ts` (`deep-within.projects.v1` + `deep-within.active-project.v1`);
  only one active project is stored. Theme remains `deep-within.theme`.
  Autosave is debounced; quota errors are surfaced, never fatal. Weights are
  never auto-persisted.
- Import validates with `architectureFileSchema` then runs shape inference;
  errors are shown per layer. Schema version is explicit for future migrations.
- Theme: inline boot script in `index.html` sets `data-theme` before paint
  (stored preference, else `prefers-color-scheme`). Tokens switch via
  `:root[data-theme='dark']`. Canvas palettes mirror tokens in
  `src/design/tokens.ts`; a test asserts every TS stop exists in `tokens.css`.

### 5.7 Performance & bundle

- `@tensorflow/tfjs` is heavy; import it lazily (dynamic `import()` behind
  engine initialization) so the landing page and static UI don't block on it.
  The four workspaces are lazy routes. Experiment session state uses type-only trainer imports.
- Use canvas 2D for pixel grids (crisp, DPR-aware), SVG for curves/diagrams,
  CSS/DOM for layout and text. Animate with CSS/WAAPI; respect reduced motion.
- Snapshot policy: extract `Float32Array`s from real tensors only for visible
  layers / throttled training snapshots; dispose TF tensors immediately after
  extraction. During training never retain full activation graphs.

### 5.8 Engine API (implemented in Phase 1)

Everything is exported from `src/engine/index.ts`. Errors are `EngineError`
instances with a stable `code` (`INVALID_ARCHITECTURE`, `RESOURCE_LIMIT`,
`DISPOSED`, `INPUT_DTYPE`, `INPUT_RANK`, `INPUT_SHAPE_MISMATCH`, `SAMPLE_INDEX`,
`UNKNOWN_CAPTURE_LAYER`, `MISSING_PARAM`, `INVALID_PARAM_VALUES`,
`INVALID_SNAPSHOT`, `LOSS_REQUIRES_FLAT_OUTPUT`, `INVALID_LABELS`,
`NO_TRAINABLE_PARAMS`, `FORWARD_FAILED`) and optional `issues: ShapeIssue[]`.

| Workspace | API |
|-----------|-----|
| Architect | `inferArchitecture(arch)` → `ShapeReport` (per-layer shapes, params, RF, issues); `estimateResources` / `checkResourceLimits`; `new ModelRuntime(arch)`; `runtime.forward(input, { mode, capture, sampleIndex, rngSeed, updateMovingStats })` → `{ output, snapshots, summary, dispose() }`; `runtime.weights.setValues / reinitializeParam / reinitializeAll / getValues / snapshot / applySnapshot / getOrigin`; `runtime.exportWeights()` |
| Microscope | `forward(..., { capture: 'all' | [layerIds], mode: 'eval' | 'train', rngSeed, updateMovingStats: false })`; `TensorSnapshot { layerId, shape, data: Float32Array, min, max }` per sample (batch dimension excluded). Train-mode passes expose real BN batch statistics and dropout masks without mutating moving stats when `updateMovingStats: false` |
| Experiment | `runtime.lossAndGradients(input, labels, options)` → `{ loss, accuracy, gradients, gradsByName, summary, dispose() }`; `runtime.inspectGradients(input, labels, options)` → `GradientInspection` (real loss/accuracy + per-param norm/mean/meanAbs/maxAbs, no mutation); `checkResourceLimits(arch, report, { batchSize, training })`; `weights.markTrained(layerId, name)`; `buildWeightsFile` / `exportWeights()` |
| Implement | `ShapeReport` + `LAYER_DEFINITIONS` metadata; `fingerprintArchitecture(arch)`; `runtime.exportWeights(exportedAt?)` → schema-valid `WeightsFile` |

Runtime semantics that callers must rely on:

- **Input** is always a rank-4 float32 NHWC tensor `[batch, H, W, C]` matching
  the input layer. **Output ownership** transfers to the caller:
  `ForwardResult.dispose()` / `LossAndGradientsResult.dispose()` releases only
  engine-owned tensors (a pass-through stack's output is cloned so it never
  aliases the caller's input).
- `forward()` disposes all intermediates before returning; only the output
  tensor and JS snapshots survive. `capture` defaults to `'none'`; `'all'`
  includes the input layer; an id list must reference existing layers.
- `lossAndGradients()` executes the forward pass **inside** the
  `tf.variableGrads` callback (TF.js tape requirement), fuses a trailing
  `softmax` layer into `softmaxCrossEntropy`, and returns kept loss/accuracy/
  gradient tensors. `gradsByName` is keyed by variable name and can be passed
  straight to `tf.train.Optimizer.applyGradients` in Phase 4. Default mode is
  `'train'`; `updateMovingStats` defaults to `mode === 'train'`.
- `inspectGradients()` forces `updateMovingStats: false` unless overridden and
  disposes everything before returning plain numbers.
- **Train-mode forward** updates BN moving statistics by default and marks them
  `trained` (gamma/beta stay untouched; optimizer steps mark them via
  `markTrained`). Pass `updateMovingStats: false` for non-mutating inspection.
- **Dropout masks** are deterministic per `(rngSeed, layerId)`; when `rngSeed`
  is omitted in train mode, the runtime derives one from
  `(architecture.seed, 'forward', trainForwardCounter++)`. Eval mode is identity.
- **Variable names** carry a per-store prefix (`s{storeId}_p{n}_{layer}_{param}`)
  because TF.js registers variable names globally while alive (needed for
  simultaneous A/B runtimes).
- `new ModelRuntime(arch)` enforces shape validity and inference resource
  limits (batch 1). Training must pre-check with
  `checkResourceLimits(..., { batchSize, training: true })`.

### 5.9 TF.js 4.22 semantic findings (pinned by tests)

1. **`tf.conv2d` strides are `[strideH, strideW]` (or a number).** Passing a
   4-element `[1, sH, sW, 1]` array silently ignores the height stride (a
   6×6 input with 3×3 kernel and `[1,2,2,1]` valid returns `[1,4,2,1]`). The
   engine always passes 2 elements. With 2-element strides, `tf.conv2d` `same`
   matches `padding.ts`, the CPU reference and `tf.layers.conv2d` exactly for
   odd/even kernels, strides 1–3, asymmetric padding and stride-2 same.
2. **Pooling forward semantics.** `tf.maxPool` / `tf.avgPool` `same` match
   TF/Keras: `out = ceil(in / stride)`, extra padding bottom/right, average
   pooling **excludes padded cells** from the divisor (3×3 ones, 2×2, stride 2,
   same → all 1). Verified against `tf.layers` pooling and the CPU reference.
3. **`tf.avgPool` gradient is wrong for `same` padding.** TF.js's avgPoolGrad
   ignores the reduced border divisor (3×3 input, 2×2, stride 2, same:
   analytic gradient is 0.25 everywhere; the true gradient is 0.25/0.5/1.0 at
   the borders). The engine therefore implements average pooling with `same`
   padding as explicit zero-pad → valid `avgPool` × window area ÷ valid-count
   mask pool, whose gradient is exact. Finite-difference tests through
   conv → avgPool (`same` and `valid`) verify this. `maxPool` `same` and
   `conv2d` `same` gradients are correct in TF.js.
4. **BatchNorm parity.** Normalization and the moving-variance update use the
   **biased** variance; `momentum` decays the old statistic
   (`moving = momentum * old + (1 - momentum) * batch`); 2D reduces over batch,
   4D over `(batch, H, W)`; batch size 1 flat → output equals beta and
   `movingVariance → momentum`; eval uses moving statistics. `tfjs-layers`
   4.22 throws in `BatchNormalization` training mode when `center` or `scale`
   is false (eval works); the engine supports all four combinations and those
   cases are verified against the CPU reference (train) and `tf.layers` (eval).
5. **Softmax / loss.** `tf.oneHot` defaults to `int32` — the engine passes
   `'float32'` explicitly. `tf.losses.softmaxCrossEntropy` defaults to the mean
   over the batch. Fused loss on logits is stable for extreme logits
   (`[1000, 1001, 1002, 1003]` → finite, sums to 1) and equals probability-space
   cross-entropy.
6. **Autodiff mechanics.** `tf.variableGrads` runs its callback inside
   `tidy('forward')`: the forward pass must execute inside the callback, and
   any tensor needed afterwards (accuracy) must be `tf.keep`'d. Gradients only
   connect to variables used inside the callback.
7. **Variables.** `tf.variable(tf.tensor(...))` copies the initial data —
   dispose the source tensor right after creation (exactly one live tensor per
   variable). Variable names are globally registered while alive.
8. **Pass-through ownership.** Identity stacks (dropout in eval, rate 0) return
   the input tensor; `forward()` clones it so `dispose()` never releases
   caller-owned tensors.
9. **Finite-difference caveat.** Central differences are invalid across
   ReLU/LeakyReLU kinks; gradient tests use seeds/inputs with no pre-activation
   within `eps` of 0 (the composite CNN uses input seed 112). This is how the
   `avgPool` gradient bug above was caught.

---

## 6. Shape inference, parameter counts & receptive fields

Pure, synchronous, TF.js-free (fast, testable, usable before backend init).

**Output shapes & params**

| Layer | Output | Trainable params | Non-trainable |
|-------|--------|------------------|---------------|
| Input | `[H,W,C]` | 0 | 0 |
| Conv2D | `[outH,outW,F]` via padding math | `kh*kw*inC*F (+F if bias)` | 0 |
| ReLU / LeakyReLU / Sigmoid / Tanh | same | 0 | 0 |
| MaxPool / AvgPool | `[outH,outW,C]` via padding math | 0 | 0 |
| BatchNorm | same | `C*(scale?1:0) + C*(center?1:0)` | `2C` (moving mean/var) |
| Dropout | same | 0 | 0 |
| Flatten | `[H*W*C]` | 0 | 0 |
| Dense | `[units]` (requires rank-1 input) | `in*units (+units if bias)` | 0 |
| Softmax | same (warn if not last) | 0 | 0 |

**Validation rules (non-exhaustive):** first layer must be `input`; no other
`input` layers; Conv/Pool require rank-3 (spatial) input; kernel/pool must fit
input under `valid`; Flatten requires rank-3; Dense requires rank-1; Softmax
requires rank-1; Dropout rate bounds enforced by schema; warnings for Softmax
not last, Dense-heavy stacks, input side > resource limit. Inference stops at
the first error and reports `ShapeIssue { code, severity, layerId, message }`.

**Receptive field transitions** (per spatial axis; `j` jump, `r` size, `c` center):

```
conv/pool (kernel k, stride s, padBefore p0):
  r' = r + (k - 1) * j
  j' = j * s
  c' = c + ((k - 1) / 2 - p0) * j
activations, dropout, batchnorm: unchanged
flatten / dense: scope becomes 'global' (depends on the entire input)
input: scope 'spatial', r = 1, j = 1, c = 0
```

`same` padding can be asymmetric (`padBefore = floor(total/2)`); the RF center
formula uses `padBefore`. RF is verified in tests against a brute-force
dependency tracer (mark which input pixels influence a given output pixel).

**Resource guard (`DEFAULT_RESOURCE_LIMITS`):** ≤ 32 layers, ≤ 2M total params,
≤ 4M elements per sample, activation budget ≤ 256 MB per batch
(`elements × batchSize × 4`), batch ≤ 128, input side ≤ 256, channels/filters
≤ 256 for training. Schema bounds are wider than runtime guard rails; the guard
runs before inference/training and blocks or warns with the estimate shown.

---

## 7. Layer registry contract (implemented)

One registry entry per layer type (`src/engine/registry/*`) ties together
everything that must stay consistent. Implemented contract:

```ts
interface LayerDefinition<K extends LayerType> {
  type: K;
  label: string;
  category: 'input' | 'convolution' | 'activation' | 'pooling'
          | 'regularization' | 'shape' | 'dense' | 'output';
  infer(inputShape: TensorShape, config: LayerConfig<K>, ctx: InferContext): {
    outputShape: TensorShape;
    receptiveField: ReceptiveFieldInfo;
  };
  paramSpecs(inputShape: TensorShape, config: LayerConfig<K>): ParamSpec[];
  forward(x: tf.Tensor, config: LayerConfig<K>, ctx: ForwardContext): tf.Tensor;
}
// InferContext: { inputSpatial: [H, W]; receptiveField: incoming RF }
// ForwardContext: { mode, layerId, random, updateMovingStats, getParam(name) }
// ParamSpec: { name, kind, shape, trainable, init: kernel | bias | constant }
// infer() throws LayerInferenceError(code, message) → ShapeIssue
```

Layer defaults (palette presets) and the Microscope trace hooks (`trace`) and
codegen metadata/emitters are Phase 2/3/5 extensions of the same registry —
they should not duplicate the math implemented here. `paramSpecs` is the single
source for parameter counts (shape inference sums them), variable creation and
weight export. Codegen must read the same normalized metadata (paddings,
strides, shapes) so engine and generated Python cannot drift.

Implemented per-layer notes:

- `conv2d` uses `tf.conv2d(x, kernel, [sH, sW], padding)` with kernel
  `[kh, kw, inC, filters]` and broadcasts bias `[1, 1, 1, filters]`.
- `avgPool2d` uses explicit zero-pad + valid sum/count mask pooling for `same`
  (see §5.9 item 3); `maxPool2d` uses `tf.maxPool`.
- `batchNorm` uses `tf.moments` (train) or moving stats (eval), `tf.rsqrt`,
  optional gamma/beta, and updates moving stats inside `tf.tidy` assigns.
- `dropout` draws its mask from `ctx.random` (seeded per layer/forward).
- `flatten` reshapes `[N, H, W, C] → [N, H*W*C]` (row-major NHWC).
- `dense` uses `tf.matMul(x, kernel)` with kernel `[inFeatures, units]`.
- `softmax` applies `tf.softmax(x, -1)`; training fuses a trailing softmax into
  the loss (`runtime.lossAndGradients`).

---

## 8. Training lifecycle (Phase 4)

```
prepare(dataset, config, architecture, report)
  ├─ validate config, resource guard, ShapeReport.ok
  ├─ load dataset splits from manifest (cached) + deterministic subsample
  ├─ build ModelRuntime (seeded weights) + optimizer
  └─ emit 'ready'
run()
  for epoch in 1..epochs:
    for each batch in seededShuffle(train, seed, epoch):
      await pauseGate / abort check
      scope: forward(train) → logits → fused loss + accuracy
             tf.variableGrads(loss) → optimizer.applyGradients(grads)
             mark updated params 'trained'; read scalars; dispose intermediates
      emit step metrics (throttled UI updates)
      optional gradient/weight snapshot (throttled, disposed after extraction)
    evaluate validation split (eval mode, no grads, tidy per batch)
    emit epoch metrics; update charts, kernel evolution, activation snapshots
  final test evaluation; status completed
stop(): abort gate, dispose optimizer slots and gradients, retain model for prediction
reset()/app teardown: dispose trainer variables and clear session results
```

- `tf.engine().startScope()/endScope()` or `tf.tidy` around each batch; variables
  are created outside scopes. Every `ExecutionResult`/snapshot is explicitly
  disposable. Tests assert `tf.memory().numTensors` returns to baseline after
  dispose (allowing for engine baselines) across repeated steps and cancellations.
- React StrictMode double-invokes effects: runtime creation/disposal must be
  idempotent and guarded by a run token.
- Dataset splits are fixed by the manifest (`splitSeed`); `trainSubsetFraction`
  deterministically takes a prefix of the shuffled train pool.

---

## 9. Visualization system

- **Feature maps:** `FeatureMapPreview` from real tensor channel data; per-map
  min/max normalization with a visible legend showing real min/max; nearest
  display sampling when the map exceeds display resolution, labelled
  "sampled". No invented pixels, no smoothing that implies detail.
- **Tensor stack:** exploded spatial stack of layers; selected layer expands to
  a channel grid of real previews; connectors show tensor shapes. Flow
  animation follows the real execution order; measured timings (when shown) come
  from the forward pass.
- **Kernel editor:** diverging colormap normalized by max |w|; numeric entry
  and steppers; edits mark parameter `manual` and trigger a re-run.
- **Microscope traces** (all computed from real tensors for a chosen layer,
  channel/unit and output position; playback steps through the real arithmetic).
  Conv2D is implemented in Phase 3A (`src/features/microscope`: maps with
  patch/RF/output overlays, patch/kernel/products grids, sum bars, Δ vs engine,
  step/playback); the remaining layer traces below are Phase 3B:
  - Conv: padded input patch (padding cells flagged), kernel weights, elementwise
    products, partial sums, bias, output; RF rectangle on the input; sliding
    kernel animation driven by real positions.
  - Activations: formula curve + actual before/after values.
  - Pooling: window values with padding flags, selected max + argmax, or sum /
    divisor / mean for average pooling.
  - BatchNorm: batch mean/variance (train) or moving stats (eval), normalized
    values, gamma/beta, output; clearly labelled which statistics were used.
  - Dropout: actual mask and scaling from a train-mode pass; eval mode shows
    identity with an explicit note.
  - Flatten: index mapping both directions for a selected position.
  - Dense: input vector, weight row, products, bias, sum for a selected unit.
  - Softmax: logits, exp, normalizer, probabilities.
- Trace requests run in **eval mode by default** (deterministic); BN batch
  statistics and dropout masks require a labelled train-mode pass.
- Rendering: canvas 2D for grids, SVG for curves/axes, DOM for text so values
  are selectable and accessible. DPR-aware sizing; animations disabled under
  `prefers-reduced-motion`.

---

## 10. Code generation (Phase 5)

The following describes the original example path. See §15.4 for the applied dataset and trained-checkpoint workflow.

`src/codegen/generate.ts` exposes `generateCode(architecture, report, options, settings?)`. It checks the schema, rejects invalid or stale inference, and derives each target from the actual layer list and registry parameter specs. The Python snippets are imported as raw text at build time. Only the generated .py is needed to run Python. No Python process runs in the app.

- Both targets define `build_model(weights=None)`. Initialization reproduces the engine's per-parameter seeds, Mulberry32, Box–Muller and fan scaling, including untruncated normals. The optional path accepts a compatible Deep Within weights JSON, validated for fingerprint, seed, keys, shapes and finite values. No trained values are embedded.
- PyTorch 2 uses NCHW, transposes HWIO kernels to OIHW and dense matrices to output × input. Explicit padding from padding.ts handles asymmetric edges. Max pooling pads with negative infinity. Average pooling divides by the pooled count of valid cells. Flatten restores NHWC order. ChannelNorm implements population variance, moving-statistic decay and independent scale/center switches, including batches of one. The builder returns an eval model. Use train() for updates.
- TensorFlow 2.16+ / Keras 3 uses a channels-last functional model, native SAME pooling and BatchNormalization, and assigns the same canonical tensors. Pass training=True for batch statistics and dropout.
- Model mode preserves the exact stack. For trainable ten-output classifiers, training uses pre-softmax logits if present, otherwise the last output as logits. PyTorch exposes forward_logits and Keras builds a shared graph ending at the last Softmax input. A non-classifier or parameter-free stack receives a clearly disclosed separate training readout for MNIST, with spatial global averaging where needed. Its base model remains independently accessible.
- Training mode includes MNIST loading, preprocessing, seeded epoch shuffling, optimizer, training, validation, held-out test, checkpoint and inference. Use `--data public/data` from this project for offline training. Without the files, Python downloads the original IDX files from the CVDF mirror and reconstructs the subset. The browser never relies on that download. Raw white-on-black grayscale bytes are divided by 255, padded to 32×32 when applicable or nearest-resized for other shapes, then replicated for RGB. Saves digits.pt (model and head state) or digits.keras (logits classifier). These native checkpoints and browser JSON are different formats.
- Implement uses the active Architect stack and seed, plus Experiment training controls. Send an Experiment run to Architect or Microscope before generating code for those weights. Architecture import/export and weights import/export are independent. Import the architecture first to start fresh, then apply matching parameters. JSON weights restore provenance and BN statistics but exclude optimizer state. Import does not overwrite Experiment’s independent session.
- Use `npm run verify:codegen` for full optional Python verification or `npm run verify:codegen -- --forward-only` for inference. Set DW_PYTHON to choose the interpreter. See [FRAMEWORK_PARITY.md](docs/FRAMEWORK_PARITY.md) for exact instructions. The test writes temporary code, weights and TF.js CPU fixtures, executes scripts/verify-codegen.py using installed frameworks, checks outputs, runs training entry points and cleans up. The standard test run needs no Python.

---

## 11. Verification strategy & current coverage

Historical Phase 3B verification: **332 tests in 30 files** (Node/CPU)
plus **48 browser checks** from the Phase 2 run of `npm run verify:browser`
(not re-run for Phase 3A). Every engine suite asserts `tf.memory().numTensors`
returns to its baseline at the end.

| Suite | File | What it proves |
|-------|------|----------------|
| PRNG | `src/engine/prng.test.ts` | determinism, range, normal mean/std, int bounds, hash sensitivity |
| Padding | `padding.test.ts` | same/valid tables, asymmetric cases, sweep identities (in 1–14 × k 1–6 × s 1–5), invalid args |
| Initializers | `initializers.test.ts` | scale formulas, uniform bounds, normal spread, determinism, seed independence |
| Receptive fields | `receptiveField.test.ts` | transition formulas, LeNet values, pixel bounds, brute-force dependency tracer over 8 chains × every layer/border |
| Shape inference | `shapeInference.test.ts` | LeNet-5 shapes/params (61,706) and RFs, BN center/scale combos, all 13 layers, softmax warning, 10 invalid-architecture cases |
| Weights | `weights.test.ts` | param order/shapes/flags, seed determinism & layer independence, BN init, manual/trained/initialized provenance, reinit, atomic snapshot apply, fingerprint, schema-valid export, lifecycle |
| Resources | `resources.test.ts` | estimates (activation / im2col / optimizer / working set), all limit rejections with layer ids, im2col warning, custom limits |
| Runtime | `runtime.test.ts` | input validation, every error code, disposal, snapshot capture per sample + copy semantics, train/eval BN updates, dropout determinism, real loss/accuracy vs CPU reference, softmax fusion, label validation, gradient inspection, memory stability over repeated runs, shape-inference/runtime agreement |
| TF.js parity | `reference/parity.test.ts` | conv matrix (8 cases incl. asymmetric/even/strided) vs `tf.layers` + CPU ref; pooling matrix (16 cases); activations; flatten ordering; dense; softmax stability; BN train/eval (5 full-parity + 3 center/scale cases); dropout; full 11-layer chain in train & eval |
| Gradients | `reference/gradients.test.ts` | central finite differences for every layer type, BN train/eval/flat, dropout fixed mask, softmax fused, avgPool same/valid & maxPool through conv, trailing-softmax fusion equivalence, end-to-end CNN (conv → relu → avgpool → dense → tanh → dense → softmax) |
| Store / persistence | `src/state/*.test.ts` | architecture replace/rename/selection, persistence round-trip |
| Component | `src/features/architect/*.test.tsx` | LayerPalette, LayerCard, LayerInspector, IssueBanner, StatusBar (labels, callbacks, import/export, reinit enablement) |
| Conv trace math | `src/features/microscope/traceMath.test.ts` | patch/window origin conventions (input-tensor coords, negative at borders), asymmetric same-padding flagging, per-channel sums, clamping/validation, position↔step and input-click→output resolution helpers, **full engine parity**: every output pixel × filter × channel of three architectures (same+stride2, valid no-bias, second conv tracing first conv activations) re-derived from snapshots vs engine output within 1e-3; tensor count returns to baseline |
| Conv trace UI | `src/features/microscope/ConvTrace.test.tsx` | real-tensor rendering (patch/kernel/products from a live forward pass), engine-match pill, channel/filter switching, step/scrub/playback controls, summation bar selection, kernel edit → `WeightStore.setValues`, empty state without output snapshot |
| Microscope shell | `src/features/microscope/MicroscopeWorkspace.test.tsx` | route shell, layer picker, TopBar link, layer switching, flatten mapping, preview modes, trace appears after the async forward pass, selection shared with `projectStore` |
| Browser E2E | `scripts/verify-browser.mjs` | WebGL↔CPU parity, real UI interactions, screenshots (see below) |

Tolerances: `tf.layers` parity ≤ 1e-4 (full chain 5e-4), CPU reference ≤ 1e-3,
finite differences abs 4e-3 + rel 2.5% with `eps = 2e-3`, conv-trace
computed-vs-engine ≤ `1e-3 + 1e-3·|engine|`. Browser WebGL↔CPU
parity ≤ 1e-5 (observed ≤ 5e-7).

### Phase 2 browser verification (`npm run verify:browser`)

Requires a dev server on port 5173 (`npm run dev -- --port 5173 --strictPort`).
Writes `docs/browser-verification.json` and screenshots under `docs/screenshots/`.

**Results (2026-12-26): 48/48 passed.**

| Area | Checks | Notes |
|------|--------|-------|
| WebGL backend | Active, no fallback | Headless Chrome uses ANGLE/SwiftShader (software) |
| WebGL vs CPU parity | Forward, train-mode, gradients | max \|Δ\| ≤ 4.8e-7 across all three |
| Memory | dispose → baseline; unmount → 0 live tensors | |
| Performance | Software WebGL train step beats CPU | 560 ms vs 11.2 s (b32); absolute GPU budgets skipped for software renderer |
| Architect UI | 10 cards, 11,642 params, WebGL chip, output present, 30/30 canvases | |
| Kernel editing | Manual origin, output change, reinit → seeded | |
| Validation | Invalid Dense pauses; remove restores | |
| Palette / reorder | Add, duplicate, delete, keyboard dnd (transitions frozen during test), inspector move-up | Keyboard drag freezes CSS transitions because dnd-kit measures mid-transition rects |
| Inputs | Samples, upload, grayscale↔RGB, real geometry (32×24) | |
| Presets | LeNet-5 61,706 · Digit MLP 50,890 · Edge Lab · Starter restore | |
| Import/export | Schema-valid export; import restores; bad file alerts | |
| Theme / mobile / CPU / fallback | Dark toggle; 0px mobile overflow; `?backend=cpu`; WebGL-disabled → "CPU fallback" | |
| Console | No errors during interaction run | |

**Screenshots:** `architect-desktop-light.png`, `architect-desktop-kernels.png`,
`architect-desktop-dark.png`, `landing-desktop.png`, `architect-mobile-light.png`,
`architect-mobile-light-full.png`, `architect-cpu-fallback.png`.

**WebGL findings for later phases:**

- Headless CI Chrome reports a software renderer (SwiftShader). WebGL still
  works and is numerically on par with CPU (~1e-7), but absolute ms budgets
  must be skipped or labelled software-only.
- Software WebGL train step is ~20× faster than CPU TF.js for the starter CNN
  (im2col path benefits); real GPUs will be faster still.
- `?backend=cpu` and WebGL-disabled fallback both surface correctly in the UI.

**Measured performance (Phase 1, CPU backend, Node 24, desktop CPU):**

| Operation | Time |
|-----------|------|
| `inferArchitecture(LeNet-5)` | ~2.7 ms |
| Construct LeNet-5 runtime incl. CPU-seeded init (10 variables) | ~14 ms |
| LeNet-5 forward, eval, batch 1 (with/without `capture: 'all'`) | ~6–8 ms |
| LeNet-5 forward, eval, batch 32 | ~119 ms |
| LeNet-5 `lossAndGradients`, batch 32 | ~3.7 s |
| Small MNIST CNN forward, batch 32 | ~85 ms |
| Small MNIST CNN `lossAndGradients`, batch 32 | ~2.0–2.1 s |

Backward passes on the CPU backend dominate and are slow (TF.js CPU conv
gradients). The browser will use WebGL by default; **WebGL training speed and
correctness must be benchmarked in Phase 2/4** (and a CPU fallback should show
a clear warning). Gradient checks are intentionally tiny (CPU + FD cost).

**Remaining verification**

- Per-phase tests and browser results through Phase 5 are in §15.2–15.3. Phase 3B and 4 human reviews passed.
- Phase 6A.2 regression coverage is in §15.5. Phase 6B coverage is in §15.6.
- Phase 7A and 7B release verification and remaining manual checks are in §15.7.

---

## 12. Risks & mitigations

### Mathematical correctness

| Risk | Detail | Mitigation |
|------|--------|------------|
| Avg-pool `same` divisor | TF/Keras exclude padded cells while PyTorch `AvgPool2d` defaults to `count_include_pad=True`; asymmetric padding compounds it. **TF.js `avgPoolGrad` is wrong for `same` at borders** (§5.9) | Engine: explicit zero-pad → valid avgPool × area ÷ valid-count mask pool (FD-verified). PyTorch codegen must mirror this (explicit pad + divisor mask / `count_include_pad=False` helper, not raw `AvgPool2d`) |
| Same-padding asymmetry | Stride > 1 or even kernels put extra pad bottom/right; PyTorch `padding='same'` only supports stride 1 | Canonical `padding.ts` math; engine uses TF.js ops; codegen emits explicit literal `F.pad`; max-pool pads with `-inf` |
| Flatten order | Engine/Keras flatten NHWC; PyTorch NCHW flatten differs | Explicit `permute(0,2,3,1).reshape` in PyTorch codegen; index-mapping tests; weight transposes tested |
| BatchNorm semantics | Train vs eval stats, biased variance, momentum direction, batch size 1, 2D vs 4D inputs. `tfjs-layers` 4.22 throws in BN training mode when `center`/`scale` is false | Pinned by parity + CPU-reference tests for all four center/scale combos; explicit mode labelling in UI/traces; fused `tf.moments` + moving updates |
| TF.js API quirks | `tf.conv2d` 4-element strides silently misread; `avgPool` same grad bug; `oneHot` default int32; `variableGrads` tidies the forward pass; global variable-name registry | Documented in §5.9 and locked by tests; engine never relies on the buggy paths |
| Double softmax | Applying softmax layer then softmax-CE is wrong and unstable | Trailing softmax fused into loss; logits-based loss; codegen `from_logits` handled; tests compare loss to manual stable computation |
| Max-pool gradient ties | Frameworks route ties slightly differently | Low impact; documented; parity tests note it; no correctness claim on tie gradients |
| RF edge cases | Padding shifts RF center; flatten/dense become global | Formula + brute-force tracer tests; asymmetric padding tested |
| Receptive field vs validation | RF for invalid stacks must be `null`, not guessed | Inference stops at first error; RF only attached to inferred layers |
| Float display vs float32 | JS reads are float32; displayed rounding may hide tiny values | Tabular formatting with explicit precision; tests compare in float32 tolerances |
| WebGL nondeterminism | GPU reductions vary at ulp level | Seeded init/masks on CPU; tests on CPU backend; reproducibility claims scoped accordingly |
| Initializer drift | Adding a layer must not reshuffle others | Per-parameter seed hash from `(arch.seed, layerId, paramName)` |
| Codegen drift | Engine and templates diverge over time | Registry-driven metadata, shared `padding.ts`, semantic assertions, optional Python parity script |

### Browser memory & performance

- **Activations:** float32 = 4 bytes/element. `elementsPerSample × batchSize × 4`
  can explode (e.g., 128×128×64 at batch 32 ≈ 134 MB for one activation).
  Guard with `maxActivationBytesPerBatch`; show estimates before training;
  default batch 32; cap input side at 256.
- **Conv im2col:** TF.js WebGL conv2d may materialize im2col
  (`batch × outH × outW × kh × kw × inC` floats) — often the true peak. Keep
  kernels/inputs modest, prefer stride/pooling to shrink maps early, and warn
  for large early convs. Consider a conservative heuristic multiplier in the
  resource estimate.
- **Tensors/leaks:** every forward/training batch must dispose intermediates;
  inspection clones only selected layers; snapshots are copied to
  `Float32Array` and tensors disposed immediately; tests assert stable tensor
  counts. Watch React StrictMode double effects and stale async runs.
- **Training loop responsiveness:** yield between batches (macrotask/rAF) so
  pause/stop/UI stay responsive. WebGL kernels are not cancellable mid-op; CPU
  backend blocks the main thread (warn on fallback). A Web Worker for training
  is a possible later optimization, not planned for v1.
- **Measured Phase 1 baseline (CPU backend, Node):** LeNet-5 forward batch 1
  ≈ 6–8 ms, batch 32 ≈ 119 ms; `lossAndGradients` batch 32 ≈ 3.7 s (LeNet-5)
  and ≈ 2.0 s (small MNIST CNN) — backward conv on CPU is the bottleneck.
  Treat these as the worst-case fallback; WebGL must be benchmarked in the
  browser (Phase 2/4) before choosing default batch sizes for Experiment.
- **A/B compare** runs sequentially. Each optimizer is disposed after its trial. The two independent inference runtimes and bounded histories stay available until reset.
- **Bundle:** lazy-load TF.js; keep visualizations custom and light; fonts are
  unicode-range subsets served from the bundle.
- **Persistence:** localStorage is small; architectures only (weights exported
  manually). Handle quota errors.

### Dataset requirements

- **MNIST subset (bundled, offline):** source is the official IDX distribution
  (`train-images-idx3-ubyte.gz`, etc., mirrors e.g.
  `https://storage.googleapis.com/cvdf-datasets/mnist/`). Download **once at dev
  time** via `scripts/fetch-mnist.mjs` (not at runtime). Target bundle: 7,000
  samples — 5,000 train / 1,000 val / 1,000 test — fixed split permutation
  stored in the manifest (`splitSeed`), labels 0–9, 28×28×1. Store row-major uint8 pixels as gzip bytes, compact labels JSON and a manifest with SHA-256 digests, source, counts and attribution. Decode with DecompressionStream and normalize by 255.
- **LeNet-5 adaptation:** 28×28 inputs zero-padded to 32×32×1 for the faithful
  experiment; codegen mirrors this in both frameworks.
- **Drawn digits:** 280×280 transparent canvas → ink alpha → crop to ink bounding box → scale
  longest side to 20 px preserving aspect → paste into 28×28 centered by
  center of mass → white-on-black → `/255`. Documented and shared
  with inference code; consistent with MNIST-style preprocessing.
- **Synthetic XOR patches** uses a 16×16 grayscale source, two binary patches and seeded noise with 560/120/120 stratified splits. See §15.5.
- **Built-in image samples:** procedurally generated in-app (gradients,
  checkerboards, rings, geometric compositions, color bars, glyphs) — no
  third-party licensing. RGB samples exercise 3-channel paths.
- **Uploads:** PNG/JPEG/WebP via file input or drop; decode with
  `createImageBitmap(blob, { imageOrientation: 'from-image' })`; resize to the
  input layer with area averaging; grayscale via Rec. 709 luma; normalize to
  `[0, 1]`; reject/flag oversized files and decode failures.
- The bundled MNIST subset is ready. Regeneration needs Node and curl.

---

## 13. Phased implementation plan

**Phase 0 — Foundation (done)**
Spec, handoff, scaffold, deps, shared types, tokens, test infra, placeholder
shell. Exit: build/lint/typecheck/tests green. ✔

**Phase 1 — Tensor engine & verification core (done ✔)**
Implemented: PRNG/initializers, padding math, shape inference, receptive fields,
registry for all 13 layers, WeightStore (provenance + snapshots), ModelRuntime
(forward, snapshots, loss/gradients, gradient inspection, weights export),
resource estimator/guards. Verified with 196 tests: pure math, parity vs
`tf.layers`, independent CPU reference, finite-difference gradients, memory
stability, invalid architectures and resource-limit rejection. TF.js semantic
findings and the engine API are recorded in §5.8–§5.9.
*Exit met:* all layers execute with real tensors; parity and gradient tests pass
on CPU; no tensor leaks; `ShapeReport` covers validation cases.

**Phase 2 — App shell + Architect (implementation complete, pending visual approval ✔)**
Implemented: router/theme/stores/persistence (single key `deep-within.project.v1`);
workspace layout; layer palette; add, reorder (dnd-kit), duplicate, configure,
remove; live validation + param summary; exploded tensor stack with real
feature-map previews; image inputs (upload, built-in samples, grayscale/RGB);
kernel editing; intermediate inspection; architecture JSON import/export;
autosave. Component tests + `verify:browser` (48/48) green.
*Exit met (automated):* build → validate → run → inspect → persist → export
works end-to-end; previews derive from real tensors; desktop + mobile layouts
verified; WebGL↔CPU parity holds. **Human visual approval outstanding.**

**Phase 3 — Microscope**
*Phase 3A — Conv2D trace (implementation + human-review refinements complete ✔, pending visual approval)*:
`/microscope` route, layer picker shared with Architect, sliding-window trace
over a real forward pass — input/output maps with patch/RF/output overlays,
patch + editable kernel + elementwise-product grids, per-channel sum bars,
bias/engine/computed readouts with Δ match pill, equation strip,
padding/stride/RF notes, step/play/pause playback, click-to-select on maps.
Pure arithmetic in `traceMath.ts` (TF-free) is pinned to engine tensors by
full-pixel parity tests.
*Phase 3B — implemented and approved, including BatchNorm and Dropout.*
*Exit:* every supported layer is inspectable with real values and playback;
trace tests compare against engine tensors.

**Phase 4 — Experiment** Human review passed for the core workflow, including learning curves, BatchNorm and dropout inspection, and trained-weight transfer. Session retention is addressed in Phase 5. The remaining original scope is mandatory.

**Phase 5 — Implement and session continuity** See §15.3 for implementation and verification. Human review passed, including session retention.

**Phase 6A.1 — Local image classification**

Human review approved. See §15.4 for custom CNN training, the three bundled sources, folder and ZIP import, trained-model bundles and dataset-aware Python.

**Phase 6A.2 — Controlled comparison and training dynamics**

Human review passed. See §15.5.

- Keep the compact preset and custom Architect training. Add deterministic synthetic XOR patches.
- Run controlled sequential A/B trials on identical splits, subsets, sample orders and seeds with explicit hyperparameter controls. Preserve both results. Compare measured metrics and timings with parameter counts and clearly labeled computational estimates. Test fairness, cleanup and cancellation.
- Show per-parameter gradients and before/after updates with signed scales, norms, selectable steps and optimizer trajectories. Improve training dynamics, activation views and kernel evolution across layers, channels, filters and epochs. Keep real tensors and bounded history.
- Exit when a custom network can be trained, compared, inspected and exported with matching parameters and reproducible controls.

**Phase 6B — All eight curated interactive experiments**

Implemented. See §15.6. Each gallery entry opens an editable preset with the appropriate data, settings, guided questions, workspace links and real computed outcomes. Follow DEEP_WITHIN_SPEC.md §3 for all interactions.

1. **From Pixels to Edges** — editable Sobel, Gaussian and sharpening kernels on grayscale samples.
2. **Why Nonlinearity Matters** — compare linear stacks and activations on deterministic XOR patches or MNIST.
3. **The Pooling Tradeoff** — compare max, mean and strided variants with input shifts and compute estimates.
4. **Inside LeNet-5** — pad MNIST to 32×32, preserve tanh and average pooling, label every modern adaptation, inspect, train and draw.
5. **Learning to See** — train and inspect a digit classifier end to end.
6. **When Networks Overfit** — vary capacity, training subset size, dropout and normalization while watching the validation gap.
7. **Following the Gradient** — step through actual gradients, optimizer updates and weight changes.
8. **Build Your Own CNN** — editable minimal sandbox with a guided path across all four workspaces.

**Phase 7A — Visualizations**

Implemented with Phase 7B. The following is the original review checklist. See §15.7 for results.

- Retain Architect’s Tensor view. Add a Spatial Network view with upright dimensional feature-map stacks, real activation textures, selectable layers and animated data flow synchronized to execution.
- Add richer mathematical animations for every layer type, including activation, pooling, flatten, dense and softmax. Improve BatchNorm comparisons across distributions, normalization stages, affine transforms and batch versus moving statistics.
- Refine Experiment visuals, including learning curves, kernel evolution, training dynamics, prediction and comparison views.
- Build the live landing visualization from real pixels through feature maps to computed predictions. Preserve honest scales, labels and reduced-motion alternatives.

**Phase 7B — Final QA and release verification**

- Add numerical x and y axes with tick labels, units and readable ranges to training, validation, A/B, gradient and update charts. Distinguish epochs, optimizer steps and irregularly sampled checkpoints. Label accuracy percentages, loss, counts and signed scales. Keep paired axes comparable. Check narrow layouts in both themes.
- Carry forward the deferred UX review from §15.5. Check chart legibility, prediction and comparison layout, synchronized kernels and training dynamics, control discoverability, guide navigation and scrolling on long runs, mobile inspection and touch editing. Retain the outstanding manual dataset checks for Fashion-MNIST, folders/ZIP, normalization, uploads, invalid data and classifier heads, and resource limits.

Finish responsive design and touch editing, accessibility (keyboard, screen readers, focus, contrast and reduced motion), light/dark themes, performance and memory budgets, real GPU and CPU fallback checks, cross-browser coverage, error recovery, persistence, Python parity and export verification. Audit every original spec §8 item and run the full release gate. No automatic publishing.

---

## 14. Phase 2 completion notes

Phase 2 automated verification was complete at Phase 2 close (§11): 270
unit/component tests and 48 browser checks pass; screenshots are in
`docs/screenshots/`. (The suite stands at 303 tests after Phase 3A refinements.)

Notable Phase 2 implementation notes:

1. TF.js and the engine are loaded behind runtime initialization (route-level
   lazy loading) so the landing page stays light.
2. `runtimeStore` rebuilds `ModelRuntime` on architecture fingerprint change and
   disposes the previous runtime; effects are guarded for StrictMode.
3. TensorStack / feature maps use `forward(..., { capture })` snapshots copied
   to `Float32Array`; components never hold TF tensors in state.
4. Kernel edits call `weights.setValues` (marks `manual`) and re-run; reinit
   uses `reinitializeParam` / `reinitializeAll`.
5. `ShapeReport.issues` surface in `IssueBanner` and per-layer cards; invalid
   stacks pause execution until fixed.
6. Persistence is single-key `deep-within.project.v1` (§5.6) — simplified from
   the multi-project sketch; revisit only if multi-project is required.
7. `npm run verify:browser` is the WebGL smoke benchmark (forward + train +
   gradients vs CPU, timings). Absolute GPU budgets are skipped when the
   renderer is software (SwiftShader).

**Next:** human visual approval of Phase 2 → Phase 3A was implemented on top
(see §15).

---

## 15. Phase 3A completion notes (Microscope · Conv2D trace)

Phase 3A adds the `/microscope` route and the interactive Conv2D trace.
Verified 2026-12-27: typecheck, lint and **303/303 tests in 28 files** green
(initial Phase 3A: 295; +8 for the human-review refinements below); the browser
regression suite was intentionally not re-run (scope excluded it).

Implementation notes:

1. **Pure math first.** `src/features/microscope/traceMath.ts` is TF-free (it
   imports `computeSpatialPadding` from `engine/padding`, never the engine
   barrel) and owns all trace arithmetic: window origin, patch cells with
   padding flags, per-channel sums, bias/computed/engine/delta, position↔step
   and input-click→output resolution. `buildConv2DTrace` throws on any
   snapshot/config mismatch instead of guessing; the UI renders an empty state.
2. **Coordinate convention (bug fixed during implementation):** `patchOrigin`
   returns the window origin in **input-tensor coordinates** (`windowY =
   outY·sh − padTop`, negative at top/left borders); each cell's
   `inputY = windowY + ky` and `paddedY = inputY + padTop ≥ 0`. An earlier
   double-subtraction of `padTop` was caught by the asymmetric same-padding
   test (5×5/k4/s2 → pad T1 L1 B2 R2).
3. **Honesty over simulation.** The trace re-derives the selected output
   pixel from patch × kernel + bias and compares it with the engine's own
   snapshot; the UI always shows both values and a Δ match pill
   (tolerance `1e-3 + 1e-3·|engine|`). Editing a kernel without a re-forward
   makes the pill flip to "differs" — never fudged.
4. **State reuse.** Selection lives in `useProjectStore.selectedLayerId`
   (shared with Architect); runtime/weights via `runtimeStore` (`weightsEpoch`
   triggers re-reads + `useArchitectExecution` re-forward); shapes/RF via
   `useShapeReport`. `?backend=cpu|webgl` is supported like Architect.
5. **Self-contained CSS.** `.scope-*` styles live in
   `MicroscopeWorkspace.css`; Architect's stylesheet is NOT imported on this
   route (it only loads with the Architect chunk). Type badges are re-rendered
   with `categoryClass()` + local colors.
6. **Windows filename collision:** `ConvTrace.tsx` (component) vs the math
   module — the math file is `traceMath.ts` because case-insensitive FS cannot
   host `convTrace.ts` next to `ConvTrace.tsx`.
7. **Kernel edits** follow the WeightEditor pattern:
   `weights.setValues` + `bumpWeights()`; `ParamNumberField` cells colored with
   the diverging weight colormap. `FeatureMapCanvas`/`InputTensorCanvas` now
   import `viz.css` themselves so `.map-canvas` styles ship with any chunk.
8. **Playback** is a row-major interval over `outH·outW` with a
   0.5×/1×/2×/4× speed select dividing the 550 ms base interval; manual
   step/scrub actions pause first; reduced-motion disables the overlay
   transition via CSS only (no JS motion hook).
9. **Test timeout:** `testTimeout` raised to 10 s in `vite.config.ts` — the
   suite now spins up several real TF.js runtimes in parallel jsdom workers and
   the default 5 s caused a load-related false failure in `StatusBar.test.tsx`.

Human-review refinements (after the first `/microscope` visual pass):

10. **Compact desktop trace.** Feature maps are capped at 200px on desktop
    (280px centered on mobile) and header/controls/panel chrome was tightened;
    maps, patch, kernel, products and summation now all fit together at
    1366×768 (panels end at y≈699) with the equation strip visible, and full
    page at 1440×900. Verified with no horizontal overflow at 1440×900,
    1366×768 and 390×844.
11. **Playback speed.** Controls expose Playback speed 0.5×/1×/2×/4×; the
    interval is derived from the base 550 ms value.
12. **Clearer overlays + numerical legends.** Patch/RF/output outlines use a
    clamped dim-outside path plus a surface halo; `ColorLegend` renders
    theme-matched ramps with min/mid/max numeric ticks under both maps, the
    patch, kernel weights and signed products.
13. **Untrained provenance.** `src/lib/weightTraining.ts` summarizes weight
    origins into `none | untrained | partial | trained`. The Microscope header
    badge, trace notes and Architect OutputPanel (subtitle, chip and note) state
    that weights are untrained and that outputs are real forward-pass results,
    not learned predictions.

## 15.1 Phase 3B completion notes

- LayerTrace uses captured inputs and outputs for input inspection, four activation curves, max and average pooling, BatchNorm, dropout, flatten, dense and last-axis softmax. Numeric controls and playback use zero-based tensor indices. Dense playback advances terms for the chosen unit. Large tables show the current block of 12 rows.
- useArchitectExecution captures engine layerDetails for Microscope. Eval is the default. Train-mode preview uses one sample and the architecture seed with moving-stat updates disabled. The mask repeats for the same seed. Dense kernels, biases and BatchNorm affine parameters come from the runtime.
- Local review at /microscope — step through the starter layers, select a flatten pixel and change dense units. Add BatchNorm and dropout in Architect, then toggle Train-mode preview to compare moving versus batch statistics and identity versus masked output. Check both themes and narrow widths. No browser run this phase.
- The production build warned about the FeatureMapCanvas chunk (~933 kB minified). jsdom lacks canvas rendering, so automated tests cover interactions and arithmetic but cannot confirm map appearance.

## 15.2 Phase 4 — Experiment

- Open /experiment. The independent preset is 28×28×1 → eight valid 5×5 filters at stride 2 → ReLU → 2×2 max pool → flatten → ten logits. Cross-entropy takes logits. The drawing pad applies softmax once. Training uses ModelRuntime.lossAndGradients and TF.js SGD, momentum (0.9), RMSProp or Adam. Only updated parameters are marked trained.
- scripts/fetch-mnist.mjs rebuilds public/data from the CVDF IDX mirror. Fixed Fisher–Yates split seed 4217 selects disjoint 5,000/1,000 samples from the training pool and 1,000 from the official test pool. The loader checks manifest, sizes, labels and SHA-256 when Web Crypto is available. Gzip preserves exact bytes without canvas color conversions. No third-party runtime fetch.
- A smaller train size selects a fixed prefix. The run seed initializes parameters and controls epoch order. Settings persist at deep-within.mnist.v1 on start. Metrics are sample-weighted including partial batches. Charts sample the within-epoch running mean and plot full validation per epoch. The final test set is scored after the last epoch. Kernel changes use exact HWIO slices. ReLU snapshots use the same validation image and filter throughout.
- Review with 250 samples and two epochs first. Pause, resume, stop and reset. Compare before/current kernels. Draw a digit or predict the validation example. Ink alpha gives a light foreground, cropped to fit 20×20 and centered by mass in 28×28. Predictions identify the optimizer step. Navigation now pauses an active run. Reset clears local results and releases tensors. Settings remain.
- After stop/completion, sending to Architect or Microscope replaces the active project architecture and input. Export the current architecture first if needed. The snapshot is held in memory and restored only for the matching architecture fingerprint across inspection routes. Weight values are excluded from architecture JSON and lost on reload or structural change.
- Focused Chrome results using scripts/verify-experiment.mjs against the local dev server on port 5188. CPU, seed 42, Adam 0.005, batch 32, 250 training samples and two epochs yielded validation loss 1.940 → 1.412 and 66.3% test accuracy. This small smoke run is not a performance target. The initial drawing check targeted an offscreen canvas. After scrolling it into view, a WebGL run with --stop verified pause/resume/stop, drawing, probabilities, mobile width, transfer to Architect and trained Microscope parity. No full-size or physical GPU benchmark.
- Controlled A/B comparisons and full gradient views are mandatory in Phase 6A. The latest convolution gradient norm is live. Training uses the main thread with yields between batches. Test cancellation and disposal for all four optimizers in src/training/trainer.test.ts.

## 15.3 Phase 5 — Implement and Experiment session retention

- Visit /implement and choose PyTorch or TensorFlow/Keras and model-only or training mode. Select a layer for its generated operation, output shape and parameter counts. Copy or download Python separately from architecture and weights. See §10 for semantics and the parity command.
- App owns one in-memory Experiment session. Navigation pauses the existing training loop without discarding optimizer slots. Return to resume. A completed or stopped trainer keeps its learned values for predictions together with metrics, settings and before/current frames. Reset disposes the trainer and clears run results. The dataset and settings can be reused. Reloading the tab ends the session. Transfer uses independent CPU snapshots so a workspace edit cannot mutate a retained run.
- Focused Chrome test passed via `node scripts/verify-implement.mjs http://127.0.0.1:5188` against Vite. It covered navigation pause/resume, stopped and completed run restoration, predictions, settings, trained transfer, code highlighting, copy versus download with normalized Windows line endings, rejected mismatched weights, exact parameter round trip and mobile width.
- Full Phase 5 gate passed typecheck, 343 tests across 32 files and production build (921 kB shared chunk warning). Full lint flagged a line-highlighting loop. Rewrote the loop and focused lint passed.
- The additional regression request introduced a frozen fixture test after the full gate. The new dedicated command passed in forward-only mode, exactly matching all 40 original maxima. The initial six training script runs and predictions are archived from their original output. No repeat training for documentation. The optional full command uses the same generated script entry points. Current reports are written under coverage, outside the immutable reference. See [FRAMEWORK_PARITY.md](docs/FRAMEWORK_PARITY.md).
- Actual local Python check on Python 3.12 with PyTorch 2.2.1 CPU, TensorFlow 2.16.1 and Keras 3.0.4. All 40 eval comparisons passed (5 stacks × 2 targets × 2 modes × seeded/transferred). Maximum absolute error 8.344650268554688e-7 against TF.js CPU, tolerance 2e-5 absolute and relative. Cases include Compact CNN, asymmetric mixed RGB stack with BatchNorm and dropout, spatial softmax, identity input and flat normalization. Two cases transferred values after a real SGD step. Six one-epoch training entry points used 12 real training samples each plus full validation and test splits, saved checkpoints and ran predictions.
- This verifies representative forward results. No claim of identical optimizer updates, stochastic masks, long training trajectories, arbitrary hardware or all possible configurations. Python used the local data path. The mirror fallback and native checkpoint reload were not exercised. The installed TensorFlow emitted protobuf MessageFactory diagnostics at import, but actual execution completed. No dependencies installed.

## 15.4 Phase 6A.1 — Local classification and trained-model export

**Human review passed.** See §15.5 for deferred manual checks. No commits, pushes or deployments. No packages added.

### Data and training

- Experiment starts with MNIST. Apply dataset rebuilds the preview and split. MNIST and Fashion-MNIST have 5,000 / 1,000 / 1,000 rows. CIFAR-10 has 2,500 / 500 / 500. The browser uses static subsets and preserves the official holdouts. It repartitions the bundled training pool by class with the split seed. This changes MNIST membership from the Phase 4 fixed validation slice. Source references, compressed byte digests and sample counts live in public/data. The optional maintainer script `node scripts/fetch-classification.mjs` recreates Fashion-MNIST and CIFAR-10 using curl and pinned source checksums.
- The parent folder or ZIP must contain 2–100 class directories with at least three images each. Common outer directories are stripped. Lexicographically sorted class names determine the zero-based mapping. Hidden entries are ignored. Each class is shuffled independently, rounded holdout counts reserve at least one example for each split, then each split is shuffled. Relative paths appear in the downloaded manifest. Images stay local and are excluded from the model ZIP.
- Limits are 4,096 entries, 3,000 images, 8 MiB per image, 12 MP and 8,192 pixels per side, 128 MiB image payload and 128 MiB prepared float32 data. ZIP32 store or deflate only, 96 MiB archive cap, bounded decompression and CRC checks. Use modern browsers with directory inputs, createImageBitmap and DecompressionStream. PNG, JPEG and WebP are decoded one at a time. Browser and Pillow color handling and lossy decoding may differ slightly.
- Resize to 1–256 pixels per side with pixel-center nearest sampling, black alpha compositing and Rec. 709 grayscale or RGB. Normalize to [0,1], [−1,1] or per-channel population statistics computed on the full training partition before subset selection. SD below 1e−6 uses unit scale. Inference uploads use the same transform. Drawing adds the original MNIST centering step. The preview reverses normalization for display. Inspection transfers the actual normalized validation tensor.
- Choose Compact CNN or Current Architect. Only the preset adapts to shape and classes. The independent trainer clones the architecture and accepts seed initialization or a matching saved snapshot. It checks input, trainable parameters, flat class scores, loss compatibility, engine limits and a 384 MiB working estimate. Terminal Softmax is skipped for categorical cross-entropy and applied exactly once for prediction. Intermediate Softmax and bounded sigmoid/tanh classifier outputs are rejected. Split seed controls membership, architecture seed initializes parameters and run seed controls minibatch order and dropout. Subsets use a fixed prefix of the shuffled training partition.
- Navigating away pauses an active run. The applied dataset, model, optimizer, charts and prediction capability stay in memory. Reset disposes the run and keeps the applied dataset and settings. Reload loses local data and live weights. Send to Architect or Microscope explicitly replaces the shared project. Open trained model in Implement reads the retained run directly and leaves the project alone.

### Export and reproduction

- Stop after at least one optimizer step or finish. Export trained weights writes model.weights.json. Download complete model writes a ZIP with architecture and learned weights, four Python scripts, classes, preprocessing, split manifest, settings, observed metrics and README. Stopped runs have no fabricated test scores. In Implement import architecture first, then matching weights. Plain weights lack dataset context. Apply matching data for training and check the class mapping.
- The generated trained scripts require model.weights.json beside the script. Keep splits.json there too for training. Pass `--data public/data` for bundled sources or `--data PATH` for the original class-folder root after extracting any ZIP. Built-in files are checked against their SHA-256 digests. Custom files must be preserved by the user. Their paths and labels are recorded, their contents are not hashed. Use Python with NumPy, Pillow for local images, and PyTorch 2 or TensorFlow 2.16+ with Keras 3. Native Python checkpoints use a fresh optimizer. Forward parity does not imply identical gradients or training trajectories.
- With no applied dataset, initialized Architect exports retain the original Phase 5 MNIST example and disclosed readout. An applied dataset requires a compatible classifier for training. Model-only export remains available for arbitrary valid stacks, with a warning when the dataset does not fit.

### Verification

- `npm run verify:codegen` passed the existing frozen 40 forward comparisons and six training executions. The v1 reference, checksums and tolerances are unchanged. The same command now runs src/training/classification.test.ts and scripts/verify-classification.py on resized CIFAR-10 RGB logits and a local three-class RGB Softmax CNN with BatchNorm and Dropout. Both frameworks loaded the learned JSON, compared test preprocessing (absolute 1e−6) and probabilities (absolute and relative 1e−5), and ran both training scripts. These extra live comparisons use temporary files and are separate from v1. Use `-- --forward-only` to skip Python training. Frontend tests need no Python.
- The frontend tests compare predictions exactly before and after importing the actual bundle entries into a second TF.js runtime and check disposal. With Vite running on port 5188, `node scripts/verify-implement.mjs` and `node scripts/verify-classification.mjs` passed headless Chrome. Pass a different base URL as the first argument if necessary. The classification check uses the existing Python and Pillow to make temporary PNG and deflate fixtures. It covers both new built-ins, folder and ZIP, upload inference, downloads, retention, Architect checkpoint training and mobile overflow.
- Typecheck, lint and production build passed. Vite still warns about the shared 921.45 kB chunk. The first full test run found one obsolete schema assertion that CIFAR-10 was unsupported. Replaced it with acceptance checks for all four sources and rejection of CIFAR-100. Focused lint and the full test suite then passed, 347 tests across 33 files.



## 15.5 Phase 6A.2 — Training dynamics and controlled comparisons

**Human review passed.** No dependencies, commits, pushes or deployments.

### How to review

1. Open **Single experiment**, apply XOR patches for a quick seeded task or select another dataset, and train. Switch to **A/B comparison** at the top without resetting. The comparison opens directly with shared seed and sample controls and two independent trial configurations. The default pair uses the compact preset with different optimizers.
2. For an architecture comparison, copy the current Architect stack into A. Edit the project in Architect, then return and copy the new stack into B. Each snapshot is independent. Try a different activation, pooling operator, depth, Dropout or BatchNorm. Expand both configurations and check the reported differences. Match all controls except the factor of interest.
3. Run A then B. Check loss and accuracy curves, measured training time, parameter count, activation gradient profile and held-out metrics. Inspect either result after training to switch predictions, dynamics, transfer and exports. Navigating away pauses the current run. Stop skips the queued trial. Reset in A/B disposes both trial results and retains comparison drafts. Return to Single experiment and check that the original predictions and metrics remain available.
4. Choose a captured step in **Backward flow**. Follow the logits derivative toward the input. Select a layer to inspect its signed histogram. Switch to parameter gradients, pick a tensor and scalar, then compare its measured change with the optimizer rule. Choose a convolution, channel, filter and earlier capture to compare the kernel and validation response.

### Human review corrections

- The old comparison setup disappeared whenever a single trainer existed. The two keyboard-accessible tabs now have distinct session stores. Switching pauses the outgoing trainer. First entry to A/B shares the applied dataset and settings, then each tab can apply its own data. Both panels remain mounted while in Experiment. Implement reads the active tab’s selected model. Reset is scoped to one tab. App teardown disposes both sessions. Retaining both modes can keep up to three runtimes and their bounded histories in memory.
- Open **Dataset information & credits** in the applied dataset preview for the source citation, description, terms and link where available. The project README credits the three bundled datasets and exported model READMEs credit the selected source.
- Removed daily-build branding from the landing page, shared workspace header and spec. The production README also omits it.
- Focused Chrome verification via `node scripts/verify-dynamics.mjs` confirmed collapsible attribution, training and inspecting both trials after a completed single run, keyboard switching, mobile width and unchanged single metrics and predictions after comparison reset.
- Review fixes passed 20 focused tests across App, training dynamics, classification export and code generation. Typecheck and the local preview build passed. The rebuilt HTML and JavaScript contain no daily-build branding. Vite still warns about the shared 922 kB chunk. Focused lint flagged a default optimizer assignment during render. The revised plan factory sets the optimizer at construction and the file passed lint on recheck. Stop here for review.

### Measurement semantics

- The optional activation observer in src/engine/runtime.ts inserts identity operations with custom reverse callbacks. On sampled steps, valueAndGrads includes the input and all trainable variables so the tape reaches the pixels. Other steps retain variableGrads. Both use the original mean cross-entropy, a single training forward and the real stochastic mask and BatchNorm updates. A terminal Softmax is fused. The first reverse signal is ∂L/∂logits, with no invented gradient for a separate probability output. Input gradients never reach the optimizer.
- Activation statistics use the entire batch at each boundary. Parameter statistics use each actual trainable gradient, excluding moving statistics. The signed histogram spans ±max absolute value in 25 equal-width bins. RMS is L₂ divided by the square root of element count. A 1,000-fold RMS change relative to logits is a diagnostic heuristic. Exact zeros are separate. Neither a single step nor a layer-size change alone establishes instability.
- Each parameter checkpoint copies pre-update values, gradients and post-update values. Δ is the observed subtraction. Adam also copies current m and v via TF.js getWeights. Its slot variables belong to the optimizer, while the temporary iteration scalar is disposed after each read. The displayed bias correction uses the actual optimizer step and backend epsilon. Small differences from the measured update can arise from float32 accumulation and rounding.
- src/training/trace.ts stores plain statistics and typed arrays. The trainer samples the first step, periodic steps, the last planned step and epoch ends on short runs. At most 16 captures and 48 MiB of retained parameter and map arrays per trial. Eviction favors keeping the first step when space permits. A stopped run may have newer weights than its last sampled step. Exports read the selected live runtime. A/B histories are separate and are not serialized into model bundles.
- Kernel pairs and map pairs each use a shared signed range. Weight differences use their own labeled range. The map is the convolution output for the first validation image in evaluation mode. All output filters are retained with spatial sampling at the indicated stride. Upstream parameters and moving statistics can influence the response. Training probes have no moving-stat updates or dropout side effects.
- Both trials share the same prepared data object, seeded training prefix, epoch permutations and run seed. Each trial has its own optimizer, architecture copy and runtime. Initialization uses the shared seed on both copies without changing the project. When the first captures are retained the comparison checks exact initial trainable values by layer ID, name and shape. Unmatched layers use their configured initializers. Batch-size changes affect grouping, stochastic masks and mean-loss gradient scale. Training time includes captured batch work and excludes evaluation, scheduled yields and pauses. Sequential warm-up and browser load affect comparisons.
- XOR patches contain 800 generated 16×16 images with two binary patches and independent seeded pixel noise. The class is the exclusive OR of the two bits. Browser and generated Python use the same Mulberry32 streams keyed by split seed XOR sample index. Preserve splits.json. No source images are required for this dataset.

### Verification and follow-up

- src/training/dynamics.test.ts covers the reverse tape, actual parameter-gradient equivalence with and without observation, analytical input gradients, multistep SGD and Adam, timing-independent A/B controls, cancellation, disposal, histogram counts, capture retention and seeded XOR samples.
- `node scripts/verify-dynamics.mjs` passed in headless Chrome using the local Vite server on port 5188. This focused XOR smoke check covered both trials, matching tensors, backward navigation, both scalar inspectors, filter selection and 390px page width.
- Final gate passed typecheck, lint, 353 tests across 34 files, Vite production build and `npm run verify:codegen`. The first build exposed an eager training dependency from the session store. Moved trial startup to src/training/compare.ts behind the lazy Experiment route. Focused lint, all six dynamics tests and the typechecked production rebuild passed. The entry bundle returned from 1,304 kB to 376.36 kB. Vite still warns about the separate 922.47 kB shared chunk.
- The frozen v1 baseline and tolerances are unchanged. All 40 comparisons and six original Python training executions passed, as did the two additional classification fixtures and their four Python training executions. Maximum probability error across those additional checks was 2.24e−8. The installed TensorFlow still emits protobuf MessageFactory import diagnostics. No gradient or training trajectory parity claim across frameworks. Python regeneration of the new XOR source was not independently compared in these suites.
- Phase 6A.1 human review approved MNIST, CIFAR-10 grayscale and RGB, session retention and trained exports. **Deferred manual dataset checks** include Fashion-MNIST, custom folder and ZIP discovery, class mapping, split and normalization previews, incompatible inputs and heads, inference uploads, malformed files and resource limits. Prior automated checks do not replace those reviews.
- **UX work retained for Phase 7A and 7B** includes Spatial Network alongside Tensor view, richer layer animations and BatchNorm distribution comparisons, the live landing visualization, and Experiment refinements for curve legibility, synchronized kernel and training views, prediction and comparison layout. Review control discoverability and scrolling on long runs, mobile inspection and touch editing, keyboard and screen reader behavior, color contrast, reduced motion, real-GPU costs and cross-browser behavior.

## 15.6 Phase 6B — Guided experiment library

**Phase 6A.2 passed human review. Phase 6B implemented.** No new dependencies, commits, pushes or deployments.

### Entry points and review

Use **Library** in the workspace navigation or the links on the landing page. The route is `/experiments`. Preview the steps on a card or launch directly. In the live workspace, use the numbered steps or **Next step** to navigate, mark **Explored** yourself and hide the guide when you need the whole workspace. The checklist records user choices. It does not infer understanding from a score.

| Guide | Suggested manual check |
|---|---|
| From Pixels to Edges | Switch the single grayscale 3×3 filter between Sobel X/Y, Gaussian and Sharpen. Edit a coefficient in Architect. Check the signed sum, extrema and Microscope trace. |
| Why Nonlinearity Matters | Compare affine layers with a matched hidden ReLU on seeded XOR patches. Try the MNIST option on the card. Compare the held-out accuracy difference in percentage points only after both trials finish. |
| The Pooling Tradeoff | Compare max, mean and stride-two convolution on the same blocks image. Shift right one pixel with a black left edge. The readout compares real corresponding outputs by mean absolute difference. The first convolution multiply-add count is a shape estimate. Try different pool settings manually or train on MNIST. |
| Inside LeNet-5 | Check 28×28 MNIST with a two-pixel zero border, average pooling, tanh and 400 flattened entries. The guide identifies full connectivity in C3, fixed pooling, Dense C5, pixel scaling, activation and classifier adaptations. Check the drawing pad and exported preprocessing. |
| Learning to See | Pause, predict, compare signed kernel and activation pairs across checkpoints, then draw digits and transfer learned values to Microscope. |
| When Networks Overfit | Compare a 256-unit hidden layer with and without dropout on 50 training samples. Inspect training minus validation accuracy, the mask and the effect of increasing the sample count. |
| Following the Gradient | Compare SGD and Adam on five batches of ten. Match a scalar index at step one and inspect the actual moments and update. Try a different learning rate. |
| Build Your Own CNN | Edit the small four-filter classifier, inspect a patch, train the current Architect stack, then check the trained source in Implement and download the model. |

### Ownership and safety

- `src/experiments/lessons.ts` builds presets from the existing layer factories, LeNet preset and compact classifier. `src/experiments/launch.ts` stages the data and fresh Experiment tabs before changing state. Failed or canceled loading leaves the previous guide intact. The existing shape engine, runtime, dataset pipeline, trainer, comparison controller, charts and exporters do the work.
- `src/state/guide.ts` tracks one temporary guide, the personal project, selection, inspection weights and input. App keeps the personal training tabs paused and separate. Guide edits bypass project autosave and saved MNIST training defaults. A pending autosave writes its captured personal project. **Library & exit** returns to the library. **Return to my project** restores the personal state. Replacing, restarting or ending a guide asks before discarding its edits and runs. Download any guide results to keep before accepting. Only one guide is retained and guide progress does not survive reload.
- `src/features/experiments/GuideBar.tsx` reads existing workspace snapshots and training progress. It never generates scores from preset expectations. Architect edits affect the live stack. Use **Copy Architect** to refresh an independent comparison plan after changing the project. A trained run must be explicitly transferred to inspect those parameters in Architect or Microscope.
- The MNIST border option is part of the dataset recipe. It resizes to 28×28, pads two black pixels per edge, then applies the selected normalization. The same geometry applies to the validation preview, uploads, centered drawings, bundled preprocessing metadata and Python. Existing default resize behavior and the v1 parity reference are preserved.

### Verification

- The focused Chrome walkthrough `node scripts/verify-guides.mjs` passed with local Vite on port 5188. It checked eight library cards, live kernels, cancellation, the one-pixel shift and pooling variants, a real short XOR comparison, the padded LeNet walkthrough across workspaces, mobile library width and exit.
- `src/experiments/lessons.test.ts` checks all eight preset definitions plus the MNIST alternative, real filter responses, project restoration, small training and evaluation batches for every training variant, predictions, gradient captures, disposal and Python generation. The tests are functional checks. They do not establish model quality or replace manual review of full training runs.
- Final gate passed typecheck, lint, all 358 tests across 35 files, the Vite production build and `npm run verify:codegen` with the frozen 40-case v1 baseline and additional custom and RGB cases. Python LeNet preprocessing matched NumPy padding exactly. The installed TensorFlow/protobuf combination still printed nonfatal `MessageFactory.GetPrototype` diagnostics. Review the 970.53 kB minified shared TopBar chunk flagged by Vite during Phase 7B performance work.


## 15.7 Phase 7A and 7B — Release candidate

The combined release milestone is implemented locally. No packages were added. No commit, push or deployment was made. For local review use `npm run dev -- --host 127.0.0.1 --port 5188`. Production assets are in `dist/`.

### Review paths

| Local URL | What to check |
|---|---|
| http://127.0.0.1:5188/ | Select another digit, inspect the stacks and predictions and pause the flow. On a phone swipe across the layers. The opening demonstration uses a dark canvas in either theme. |
| http://127.0.0.1:5188/architect?view=spatial | Replay the recorded pass, step between stacks and select an activation. Check the linked inspector. Switch to Tensor for drag and keyboard layer editing. |
| http://127.0.0.1:5188/microscope | Select a layer, scrub and play individual terms. For BatchNorm compare evaluation and train-mode preview with the same channel. |
| http://127.0.0.1:5188/experiment | Jump to training, predictions, learning curves or gradients and kernels. Check both single and A/B results. Inspect a retained update and compare its position against the captured values table. |
| http://127.0.0.1:5188/implement | Check both Python targets, source indicators, downloads and horizontal code scrolling. |
| http://127.0.0.1:5188/experiments | All eight editable guides remain available. Check the temporary project and return controls before leaving a guide. |

### Scientific and visual decisions

- `scripts/train-landing.mjs` produced `public/data/demo.json` using the existing compact trainer on CPU. Seed 4217, first 1,500 training examples, Adam, learning rate 0.008, batch size 32, two epochs. One digit per class is taken from the separate test split. The 32-image evaluation slices used during asset preparation are not an accuracy benchmark. No user model or training session is replaced.
- `src/features/landing/demo.ts` loads the checkpoint on demand, performs real evaluation with the engine, computes softmax from logits and disposes the input, pass and runtime. The page retains JS snapshots only. Changing the digit starts a fresh pass. Curved lines and the staged calculation highlights illustrate order, not timing or measured edge strengths.
- `Planes.tsx` shares the existing nearest-sampled channel renderer between the landing and Architect. Upright layers show up to five leading channels or 96 vector entries, normalized independently. Constant maps use the midpoint. Spacing and physical plane dimensions are schematic. Spatial replay uses the current execution snapshots in layer order. Selection reveals up to twelve channel tiles or the expanded vector preview and links to Microscope.
- Microscope stages the actual scalar operations alongside the existing animated patch, curve, mask, index, product and probability views. BatchNorm histograms use common bin edges and counts for input, standardized values and actual affine outputs. The trace explains which statistics were used. Map arrow keys complement the numeric controls.
- Training charts have numeric step or epoch ticks, cross-entropy or percentage scales and distinct validation strokes. Paired trials share scales. Gradient distributions show counts and signed boundaries. Update plots place retained captures at actual step coordinates, with zero centered and an accessible values table. Kernel and gradient inspectors share the selected frame. Section links, wrapping controls, stacked phone layouts, theme contrast, visible focus, skip navigation, loading feedback, route error recovery and reduced motion cover the deferred UX pass.
- The README covers operation, data ownership, hosting, attribution and optional verification. MIT covers project code only. `scripts/social-preview.mjs` renders the real landing pass at 1200 × 630 in Chrome. `vercel.json` maps each workspace URL to the SPA, leaving static data, icon and preview paths intact. Set SITE_URL at build time for a custom domain. Production source maps are disabled.

### Release verification

- Strict typecheck and ESLint passed. All 360 tests across 37 files passed with two workers, including disposal and real landing predictions, chart coordinates and the existing scientific suite. jsdom lacks native canvas support, so rendered canvas interactions were checked in Chrome. Vite production build passed. Entry 381.87 kB, runtime 911.59 kB (239.73 kB gzip), shared TopBar 57.93 kB. Vite warns about the lazy TensorFlow runtime exceeding 500 kB.
- Chrome checks passed with the local Vite server. `scripts/verify-release.mjs` exercised live digit changes, reduced motion, spatial replay, shared selection, Tensor mode, theme, mobile navigation, Microscope, Keras generation and Fashion-MNIST preview. The first run timed out on an exact text selector for Source. The accessible combobox selector passed on the focused retry. `scripts/verify-guides.mjs` and `scripts/verify-dynamics.mjs` passed, including short XOR runs, A/B, Adam and SGD inspection, guide cancellation and restoration, mobile widths and padded LeNet. No full-length dataset sweep.
- `npm run verify:codegen` passed all nine verification tests, including all 40 frozen v1 forward comparisons and six original training script executions. `coverage/framework-parity/latest.json` holds the run output. No fixtures or tolerances changed.

### Remaining review limits

- Headless Chromium with software WebGL and CPU is not a physical GPU, mobile Safari or Firefox test. Physical touch, assistive technology, color contrast under unusual OS settings, hardware performance and prolonged training still warrant hands-on review. No formal accessibility certification.
- Fashion-MNIST loading and preview were checked. Full manual custom folder and ZIP discovery, class/split and normalization inspection, inference upload, corrupt images, incompatible heads and resource-limit scenarios remain for hardware review. Automated coverage from earlier milestones still applies. The frozen suite does not certify gradient parity, training trajectories or all user dataset combinations.
- No production domain was supplied. Vercel routing and preview cards have not been exercised on a live deployment. Keep the dataset credit disclosures and review original redistribution terms before public hosting.

## 16. Limitations of the current release candidate

- See §15.7 for the latest manual review limits.
- Microscope preview uses a batch of one. Flat BatchNorm therefore has zero batch variance per feature in train mode.
- One temporary guide is kept in memory at a time. Export guide results before ending the guide or reloading.
- Persistence stores **one project** under `deep-within.project.v1` (not a
  multi-project library); see §5.6.
- Browser verification runs in headless Chrome with **SwiftShader (software
  WebGL)**: numerical parity is solid, but absolute GPU ms budgets are not
  representative of real hardware. Real-GPU performance remains hardware dependent.
- Keyboard layer reorder in automated tests freezes CSS transitions for the
  duration of the drag (dnd-kit measures DOM rects that otherwise update
  mid-transition); real users still get animated transitions.
- Average pooling with `same` padding uses extra mask ops (pad, two valid
  avgPools, mul/div) to obtain correct gradients; the mask could be cached by
  shape later if profiling shows it matters.
- Dropout masks are generated in a JS loop over the tensor size (seeded CPU
  PRNG). Fine for small models; may need a faster path for very large
  activations.
- Max-pool gradients follow TF.js tie routing; finite-difference tests avoid
  ties, and no correctness claim is made for exact ties.
- Training accepts compatible sequential classifiers and uses one active optimizer at a time.
- `inspectGradients` / `lossAndGradients` require a flat class output; spatial
  outputs throw `LOSS_REQUIRES_FLAT_OUTPUT`.
- Topologies are sequential only (no skip connections / branching); inputs are
  1- or 3-channel images. Softmax on a spatial tensor is allowed (last axis)
  with a `SOFTMAX_NOT_LAST` warning if it is not the final layer.
- MNIST uses the bundled subset only.
- Python code cannot be executed in the browser; runtime verification of
  generated code is an optional dev-side script, not an in-app guarantee.
- WebGL training is not bit-deterministic across devices; reproducibility is
  scoped to seeds, initialization, masks and splits.
- Pause/stop granularity is between batches; a single large kernel cannot be
  interrupted. Heavy training on mobile may be slow or resource-limited.
- ESLint is pinned to v10 with TypeScript 5.9; upgrading to TypeScript 7 should
  wait for `typescript-eslint` support. Fonts bundle all unicode-range subsets
  referenced by Fontsource CSS (browsers fetch only the needed subsets).

---

## 17. Assumptions & decisions to revisit with the user

- **MNIST subset size** 5k/1k/1k (7k total) is an assumption balancing quality
  and bundle size; easy to change in the manifest/script.
- **Sequential architectures only** for v1; A/B compare covers comparisons.
- **Channels 1 or 3 only** for inputs (no 4-channel/RGBA or arbitrary vectors).
- **Typography:** Fraunces (display) + Inter (UI) + JetBrains Mono (math/code),
  self-hosted via Fontsource.
- **Theme default** follows system preference; explicit toggle persists in
  `localStorage`.
- **Trailing-softmax fusion** rule for training loss (see §5.4) is a deliberate
  semantic choice; revisit if codegen parity reveals a cleaner cross-framework
  mapping.
