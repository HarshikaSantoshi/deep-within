# Deep Within — Product Specification

> *Deep learning, made visible.*
> An interactive visual deep learning laboratory focused on computer vision and CNNs.

This document consolidates every requirement provided for Deep Within. It is the
source of truth for product scope. Implementation status and technical plans live
in `HANDOFF.md`.

---

## 1. Product summary

Deep Within lets users visually construct neural networks, inspect actual tensor
transformations, understand layer mathematics, train models, compare architectures
and export usable Python code. It is a browser-local scientific instrument, not a
dashboard or a toy.

**Hard constraints**

- React + Vite + TypeScript + TensorFlow.js.
- All computation is browser-local.
- No backend, authentication, paid APIs or LLMs.
- **Scientific honesty is non-negotiable.** Never fabricate activations, metrics,
  experimental results or conclusions. Every visualization and number must come
  from real computation on real tensors. Theoretical estimates (e.g. FLOPs) must
  be labelled as estimates; illustrative motion must never imply fake timings.

**Core principles**

1. Real forward execution through a real TensorFlow.js graph — no pre-rendered
   feature maps, no canned outputs.
2. Show the mathematics, not just the result: values, equations, and intuition
   stay synchronized with the live architecture.
3. Every workspace shares one live architecture, one set of tensors, one source
   of truth.
4. Honest provenance: weights are always identifiable as *initialized*,
   *manually configured* or *trained*.
5. Seeded, reproducible computation wherever the browser allows it.

---

## 2. Workspaces

Four workspaces, all synchronized with the same architecture and tensors.

### 2.1 Workspace 1 — Architect

*Construct the network and see the shape of thought.*

- **Layer operations:** Input, Conv2D (configurable padding, strides, kernel
  size, filters, bias), ReLU, Leaky ReLU, Sigmoid, Tanh, Max Pooling, Average
  Pooling, Batch Normalization, Dropout, Flatten, Dense, Softmax.
- **Layer actions:** add, drag, reorder, configure, duplicate and remove layers.
- **Shape intelligence:** actual tensor dimensions after every layer, trainable
  and non-trainable parameter counts, receptive fields, and live shape
  validation (clear, localized errors for incompatible stacks).
- **Visualization:** beautiful exploded tensor stacks with real feature-map
  previews and animated data flow. Expandable layer stacks; selected layer
  expands to reveal real feature maps.
- **Inputs:** uploaded images, built-in sample images, grayscale (1 channel) and
  RGB (3 channels).
- **Execution:** real forward execution through the current architecture;
  editable kernels (edit individual kernel weights and re-run); seeded
  initialization; inspection of every intermediate tensor.
- **Rule:** never fabricate activations. If a value is displayed, it was computed.

### 2.2 Workspace 2 — Microscope

*Interactive mathematical inspection of every supported layer, synchronized with
the actual architecture and tensors.*

- **Convolution:** animated sliding kernels, editable weights, receptive-field
  highlighting on the input, elementwise products, summation and bias.
- **Padding & stride:** visual explanation of output size and which input
  pixels are used, including asymmetric "same" padding.
- **Activations:** activation curves with the current value and before/after
  values for a selected element.
- **Pooling:** pooling windows with the values considered, the selected maximum
  or the averaged values (and divisor semantics).
- **Batch normalization:** input distribution, normalization math, learned
  scale/shift, and output values.
- **Dropout:** the actual dropout mask for the current pass and scaling.
- **Flatten:** index mapping from spatial (h, w, c) to flat index and back.
- **Dense:** weighted sum + bias for selected units, with per-term values.
- **Softmax:** logits, exponentials, normalization and resulting probabilities.
- **Pedagogy:** numerical values, equations, intuitive explanations and
  step-by-step playback. Visually engaging and interactive — never a static
  textbook. Every layer type above must be inspectable.

### 2.3 Workspace 3 — Experiment

*Real browser-based image classification on bundled or local data.*

- **Training** uses a compact preset or any compatible Architect CNN on the selected dataset. Check shape, classes, loss and resource requirements without changing the project. Retain runs across workspace navigation.
- **Configuration:** epochs, learning rate, optimizer, batch size.
- **Live monitoring:** loss, training/validation accuracy, learned kernel
  evolution, activation changes, gradient inspection and weight updates.
- **Interactive inference:** inspect split examples, upload images or draw MNIST digits and inspect labeled predictions
  (probabilities from the live model).
- **A/B comparison:** compare two architectures using consistent data splits and
  identical training settings; show parameter counts, performance and
  computational tradeoffs.
- **Lifecycle controls:** pause/stop where feasible, reproducible seeds,
  resource limits and tensor disposal. Clearly distinguish initialized, manually
  configured and trained weights.
- **Rule:** no simulated training metrics. Loss and accuracy are computed from
  real forward passes and real optimizer steps.

### 2.4 Workspace 4 — Implement

*Generate accurate Python code synchronized with the visual architecture.*

- **Targets:** PyTorch and TensorFlow/Keras.
- **Modes:** model-only and complete training script.
- **Complete scripts include:** imports, preprocessing, tensor layouts, dataset
  loading, training, evaluation and inference.
- **Correctness:** handle padding, flatten dimensions and framework-specific
  semantics correctly (layout conversions NHWC↔NCHW, weight transposes,
  asymmetric same-padding, average-pool divisors, batch-norm modes, softmax /
  loss pairing).
- **UX:** syntax highlighting, copy and download.
- **Exports:** clearly distinguish architecture export from trained-weight
  export. Experiment also provides direct learned-weight and complete model downloads. Include both frameworks, architecture, learned parameters, classes, preprocessing, split manifest, settings, metrics and usage instructions. Python uses the applied dataset and recorded split.
- **Validation:** validate generated code against supported layer configurations
  and reject/warn on anything unsupported or inconsistent.
- **Persistence:** local project persistence and architecture JSON
  import/export.

---

## 3. Curated experiments

Each experiment opens a working, editable architecture with appropriate inputs,
explanations and guided interactions. Users can modify parameters and immediately
observe consequences. **Avoid hardcoded conclusions or fabricated experimental
results** — narrative text frames questions and explains mechanisms; outcomes are
whatever the user's real run produces.

| # | Experiment | Intent | Inputs / data | Guided interactions |
|---|-----------|--------|---------------|---------------------|
| 1 | **From Pixels to Edges** | Convolution as feature detection: Sobel, Gaussian, sharpening | Built-in sample image (grayscale) | Inspect/edit 3×3 kernels, see real feature maps, try smoothing vs edge detection |
| 2 | **Why Nonlinearity Matters** | Stacked linear maps collapse; activations enable non-linear decision boundaries | Synthetic non-linearly-separable image dataset (e.g. XOR quadrant patches) + MNIST option | Train with/without activations via A/B compare; inspect activation curves; real accuracy gap if any |
| 3 | **The Pooling Tradeoff** | Spatial resolution vs invariance vs compute | Built-in image / feature maps; optional small training run | Compare max/avg/stride variants, pool sizes and strides; watch feature maps shrink; shift input to observe sensitivity |
| 4 | **Inside LeNet-5** | The classic CNN, faithfully reconstructed | MNIST (padded to 32×32) | Walk the layers in Microscope; train it; draw digits. **Any adaptation is labelled explicitly** (e.g. C5 as Dense(120), C3 fully connected, modern softmax/cross-entropy vs original RBF; original tanh + average pooling kept where faithful) |
| 5 | **Learning to See** | Train a digit classifier end-to-end | MNIST subset, drawing canvas | Configure training, watch kernels evolve, draw digits, inspect predictions |
| 6 | **When Networks Overfit** | Train/validation gap, capacity and regularization | MNIST subset with adjustable training-set size | Train high-capacity model on a small subset, watch the gap, then add dropout/BN or more data and re-run |
| 7 | **Following the Gradient** | What a gradient is and how one step changes weights | MNIST mini-batch | Inspect per-parameter gradients, norms and weight updates step by step; change optimizer/LR and observe real trajectories |
| 8 | **Build Your Own CNN** | Open-ended sandbox | MNIST or uploaded/sample images | Start from a minimal editable architecture; guided checklist through Architect → Microscope → Experiment → Implement |

Experiment definitions are presets (architecture + input preset + dataset +
training config + narrative/guides), not separate engines.

---

## 4. Design & experience

### 4.1 Aesthetic

A **premium interactive scientific laboratory**, not a generic dashboard.

- **Light theme:** warm ivory, graphite, indigo and teal.
- **Dark theme:** deep midnight, luminous feature maps and restrained accents.
- Beautiful typography (editorial display face, precise UI face, tabular/mono
  face for mathematics and code).
- Spatial tensor diagrams, animated computation, expandable layer stacks,
  mathematical illustrations, synchronized inspectors.
- Scientific visualizations feel like instruments: scales, legends, units,
  indices, honest normalization notes.

### 4.2 Landing page

- Engaging interactive landing page demonstrating the journey:
  **pixels → feature maps → predictions** using real computed data.

### 4.3 Layout & interaction

- Desktop-first workspace with thoughtful mobile **inspection and editing**.
- Accessible controls (keyboard operable, labels, focus states, sufficient
  contrast, semantic structure, ARIA where needed).
- Respect `prefers-reduced-motion`; animation is enhancement, never required to
  understand state.
- Responsive layouts across desktop, tablet and mobile.
- Smooth performance: no jank during animation, editing or training UI updates.

### 4.4 Scientific integrity in visuals

- All scientific visualizations represent real computed data.
- Feature-map previews are rendered from actual tensor values (documented
  per-map normalization when used for color).
- Downsampling for display is labelled; no invented detail.

---

## 5. Inputs & datasets

- **Architect inputs:** uploaded images (PNG/JPEG/WebP), built-in samples,
  grayscale and RGB. Uploads are decoded and resized to the input layer shape.
- **Built-in samples:** shipped with the app; procedurally generated or
  self-authored to avoid licensing issues.
- **Handwritten digits:** lightweight MNIST subset, bundled as a static asset
  (no runtime network dependency, no backend). See `HANDOFF.md` §Dataset
  requirements for the extraction pipeline, size targets and attribution.
- **Other classification sources** include bundled Fashion-MNIST and CIFAR-10 plus user class folders and ZIPs. Discover labels, preview images, configure dimensions, grayscale or RGB and normalization, and use seeded stratified splits with independent test data. Enforce resource limits and keep processing local.
- **Synthetic datasets** for experiments such as *Why Nonlinearity Matters*
  (generated deterministically in-browser from a seed).
- **Drawn digits:** 280×280 canvas input downsampled to 28×28 with
  MNIST-compatible preprocessing (centering, inversion, normalization) that is
  documented and shared with training preprocessing.

---

## 6. Persistence & export

- **Local project persistence:** architectures, names, seeds and settings saved
  locally (browser storage) with schema versioning and migration.
- **Architecture JSON import/export:** versioned, validated on import; excludes
  trained weights.
- **Code export:** download `.py` files; copy to clipboard.
- **Weights export:** separate from architecture export; includes weight values
  with provenance metadata, never silently merged with architecture JSON.

---

## 7. Supported layer set (v1)

| Layer | Key configuration |
|-------|-------------------|
| Input | height, width, channels (1 or 3) |
| Conv2D | filters, kernel size, strides, padding (`valid`/`same`), bias, initializer |
| ReLU | — |
| Leaky ReLU | alpha (negative slope) |
| Sigmoid | — |
| Tanh | — |
| Max Pooling 2D | pool size, strides, padding (`valid`/`same`) |
| Average Pooling 2D | pool size, strides, padding (`valid`/`same`) |
| Batch Normalization | momentum, epsilon, scale/center (channel axis) |
| Dropout | rate (inverted dropout) |
| Flatten | NHWC row-major order |
| Dense | units, bias, initializer |
| Softmax | last axis |

Topologies are sequential stacks (one input, one output). Branching comparisons
are handled by the A/B Experiment workspace, not by skip connections. Dilation,
grouped/depthwise convolution, global pooling and residual connections are not
part of v1.

---

## 8. Technical requirements checklist

- [ ] Real TF.js forward execution for all layers; seeded init; editable kernels.
- [ ] Pure shape inference + validation + parameter counts + receptive fields.
- [ ] Intermediate tensor inspection for every layer; no fabricated values.
- [ ] Microscope for every layer with values, equations, explanations, playback.
- [ ] Real training: epochs, LR, optimizer, batch size; pause/stop; seeds;
      tensor disposal; resource limits; gradient inspection; weight provenance.
- [ ] Draw-a-digit inference and A/B architecture comparison on identical splits.
- [ ] PyTorch + Keras codegen (model / full training script), validated.
- [ ] Syntax highlighting, copy, download; architecture vs weights export.
- [ ] Local persistence + JSON import/export.
- [ ] Eight curated experiments as editable presets with guides.
- [ ] Landing page (pixels → feature maps → predictions) using real data.
- [ ] Light/dark themes per design direction; accessible; reduced motion;
      responsive; performant.
- [ ] No backend, auth, paid APIs, LLMs, or simulated metrics.

---

## 9. Out of scope

- User accounts, cloud sync, sharing backends.
- Arbitrary DAG architectures (skip connections, multi-input).
- Remote dataset hosting and server-side training.
- Native mobile apps.
- Server-side code execution or Python validation in the browser.
