# Framework parity · baseline v1

**40 of 40 forward comparisons passed.** The largest absolute difference from TensorFlow.js CPU was **8.344650268554688e−7** on the transferred compact CNN in both Keras modes. The PyTorch maximum was **3.5762786865234375e−7**. All six training entry points completed one epoch, validation, held-out evaluation, checkpoint writing and inference.

This is an evaluation-mode forward comparison of actual generated Python running on CPU. Training-mode files also expose an inference model. Testing that model does **not** verify cross-framework gradients, optimizer state, dropout masks, training trajectories or convergence. The six short runs check executability. Their accuracies are not estimates of the trained product’s quality.

## Reproduce from the project root

Phase 6A.1 adds a separate live classification check to the same command. It uses Pillow for PNG fixtures and needs no changes to v1. The two additional networks use RGB CIFAR-10 with ten logits and a three-class local dataset with terminal Softmax. Each is trained in TF.js, exported, reloaded and compared with both generated frameworks. The preprocessing tolerance is 1e−6 absolute. The probability tolerances are 1e−5 absolute and relative. The full command also runs four additional Python training entry points. These temporary checks have no write access requirement for the frozen reference and do not count toward the 40-case matrix.

Ordinary frontend work uses the existing npm toolchain. `npm test` runs the frozen TensorFlow.js regression and generator checks without importing Python. Python verification is opt-in. The commands do not install packages. The examples assume the project’s npm dependencies are already installed.

The original Windows environment used Node 24.22.0, TensorFlow.js 4.22.0 CPU, CPython 3.12.10, NumPy 1.26.3, torch 2.2.1+cpu, TensorFlow 2.16.1 and Keras 3.0.4. The installed protobuf 7.37.0 produced MessageFactory/GetPrototype import diagnostics. Both frameworks still ran successfully. This records the observed environment, not a recommendation to install incompatible protobuf versions.

1. Use an existing Python environment with NumPy, PyTorch, TensorFlow and Keras. The default executable is `python`. In PowerShell set `$env:DW_PYTHON = (Get-Command python).Source` or supply the absolute path to the preferred environment’s python.exe. On POSIX use `export DW_PYTHON=/path/to/python`.
2. Run the following commands as needed.

```sh
# Frontend tests and frozen CPU replay only
npm test -- src/codegen/generate.test.ts

# Cross-framework forward matrix only
npm run verify:codegen -- --forward-only

# Full regression including six v1 and four classification training scripts
npm run verify:codegen
```

The dedicated command runs the focused Vitest suite and Python verifier. It needs the bundled public/data/mnist.bin and labels.json for training. No external MNIST download is needed. It compares CPU tensors, writes the latest report to `coverage/framework-parity/latest.json` and returns a nonzero status on failure. Check exit status, the passed flag and run mode before reading a report. Scratch modules and native checkpoints are temporary. The versioned baseline is never a destination.

## Evidence and change policy

- [v1 fixtures](../verification/framework-parity/v1/fixtures.json) contain five complete architecture definitions, explicit NHWC input shapes and float32 values, architecture and input seeds, initialized and transferred weight files with provenance, and both expected TF.js output arrays. Index numbers below are zero-based.
- [Original execution log](../verification/framework-parity/v1/execution.txt) preserves the framework output lines from the first successful run, including all 40 maxima and six predictions with printed probabilities. [Machine-readable v1 results](../verification/framework-parity/v1/results.json) retain full printed precision, versions, tolerances and training metrics. [Original Python verifier](../verification/framework-parity/v1/verify-original.py) records the initial method.
- The original harness deleted temporary arrays on exit. The saved fixture arrays were regenerated with the same deterministic TF.js fixture code and fixed metadata timestamps. The original measured maxima and training summaries came from the original execution log. The separate [forward replay](../verification/framework-parity/v1/forward-replay.json) retains the per-element Python outputs from testing the permanent harness. All 40 maximum errors in that replay exactly matched the original log. The original training summaries were retained without rerunning the six training jobs.
- [Regression test](../src/codegen/generate.test.ts) pins SHA-256 digests of v1 inputs, outputs, result metadata and the original log/verifier with CRLF normalized to LF. It independently checks current TF.js seeded parameters and forward values before Python execution. [Python verifier](../scripts/verify-codegen.py) compares both targets directly with archived expected arrays. A coordinated change to the two implementations cannot silently regenerate the reference.
- **Never edit v1 to make a test pass, widen tolerances, or refresh expected arrays in place.** Investigate mismatches by case, parameter origin, layout and first differing operation. Preserve old results. A deliberate semantic change needs a new numbered baseline, separate review, independent evidence, an explanation of any tolerance change and side-by-side old/new results. No update mode is provided. Review changes to pins, comparator code, counts and command wiring as changes to the verification contract.

## Method and numerical rule

For each fixture, TensorFlow.js CPU supplied one shared batch of three float32 samples via `tf.randomUniform(shape, -1, 1, 'float32', 123)`. The verifier now reads the saved numbers directly. Case 0 uses architecture seed 42. Cases 1–4 use 1234. Each model runs once from seeded initialization and once from the saved browser-format JSON. Cases 0 and 1 used one TF.js SGD step at learning rate 0.01 with labels [1, 3, 6] and RNG seed 5, including moving-stat updates where applicable. In cases 2 and 4 each parameter element at flat index j was incremented by 0.03 × (1 + j mod 5). Case 3 tests identity and an empty weight file, so its two states coincide.

The matrix covers five stacks × two frameworks × two export modes × two weight states. Both modes are generated from the same architecture. PyTorch runs in eval mode under no_grad. Keras receives training=False. The verifier converts spatial PyTorch outputs back to NHWC before comparing every element and requires equal shapes and finite values.

For reference r and measured value a, the fixed acceptance rule is **|a − r| ≤ 0.00002 + 0.00002 × |r|**. The absolute term covers tiny values and the relative term allows float32 reduction order differences at larger magnitudes. These are the original test thresholds. Reported maxima are measurements, not new thresholds. Exact equality to a historical maximum is not required on a different machine.

## Tested architectures and layer coverage

All 13 supported layer types occur in this matrix. Tensor dimensions omit the batch axis here. The fixture JSON is authoritative for every flag, identifier and numeric value.

| Case | Input → output | Operations and purpose |
|---|---|---|
| 0 | 28×28×1 → 10 | Compact MNIST CNN. Conv 5×5, 8 filters, valid stride 2, ReLU, max pool 2×2 stride 2, flatten, biased dense logits. |
| 1 | 8×9×3 → 10 | Bias-free 3×4 conv, 4 filters, stride 2 SAME. Spatial BN without centering, leaky ReLU 0.13, average pool 3×2 SAME stride 2, tanh, max pool 2×2 SAME stride 2, flatten, bias-free dense 14, flat BN without scale, sigmoid, dropout 0.3, ReLU, dense 10, softmax. |
| 2 | 7×6×1 → 3×3×3 | Valid 2×2 conv with 3 filters, average pool 3×3 SAME stride 2, full BN, spatial softmax. Exercises last-axis probabilities and separate training readout. |
| 3 | 3×4×1 → 3×4×1 | Input only. No parameters or layers that transform values. |
| 4 | 4×5×1 → 10 | Flatten, dense 10, flat BN with neither scale nor center. Checks moving statistics without affine parameters. |

## Translation details

- **Layout.** TF.js and Keras keep NHWC and convolution kernels [H,W,in,out]. PyTorch receives NCHW and [out,in,H,W] via permutations (0,3,1,2) and (3,2,0,1). Dense matrices move from [in,out] to [out,in]. A spatial output returns through (0,2,3,1). PyTorch also restores NHWC immediately before flatten, preserving the browser index (row × width + column) × channels + channel.
- **Padding.** SAME output is ceil(input / stride). Total padding is max(0, (output − 1) × stride + kernel − input). Floor half goes before the input, the remainder after. Case 1 uses PyTorch (left,right,top,bottom) = (1,2,0,1). Max pooling pads with negative infinity. Padded mean pooling divides window sums by a pooled valid-pixel mask. Keras uses native SAME semantics.
- **Initialization.** Each parameter receives its engine-derived seed. Python reproduces Mulberry32 and untruncated Box–Muller sampling in canonical storage order, then converts layouts. Glorot uniform limits are ±√(6/(fanIn+fanOut)), Glorot normal σ = √(2/(fanIn+fanOut)), He uniform limits ±√(6/fanIn), He normal σ = √(2/fanIn), LeCun normal σ = √(1/fanIn), random normal σ = 0.05. Convolution fans include the kernel area. Bias can be zero or random normal. The matrix covers six kernel distributions, without exhaustively testing bias variants.
- **Normalization.** Channel moments reduce over batch and spatial axes, or batch alone for vectors. Population variance, configured ε and optional γ/β implement γ(x−μ)/√(variance+ε)+β. Running statistics update as decay × old + (1−decay) × batch. PyTorch uses a custom ChannelNorm to retain these semantics. Eval uses transferred moving statistics and disables inverted dropout. Spatial softmax is axis 1 in NCHW and last axis in NHWC.
- **Loss.** A trailing softmax stays in the exported inference model. Training on classifiers consumes the pre-softmax logits through PyTorch CrossEntropyLoss or TensorFlow sparse softmax cross-entropy. Without final softmax the output serves as logits. Incompatible feature extractors keep the base graph and use an explicitly labeled additional training readout.

## All 40 original comparisons

Maximum absolute error across all samples and output components, rounded here for display. Full precision is in results.json.

| # | Case | Framework | Script | Parameters | Max absolute error | Result |
|---:|---:|---|---|---|---:|---|
| 1 | 0 | keras | model | seeded | 7.15255737e-7 | Pass |
| 2 | 0 | keras | model | transferred | 8.34465027e-7 | Pass |
| 3 | 0 | keras | training | seeded | 7.15255737e-7 | Pass |
| 4 | 0 | keras | training | transferred | 8.34465027e-7 | Pass |
| 5 | 0 | pytorch | model | seeded | 3.57627869e-7 | Pass |
| 6 | 0 | pytorch | model | transferred | 3.57627869e-7 | Pass |
| 7 | 0 | pytorch | training | seeded | 3.57627869e-7 | Pass |
| 8 | 0 | pytorch | training | transferred | 3.57627869e-7 | Pass |
| 9 | 1 | keras | model | seeded | 1.49011612e-8 | Pass |
| 10 | 1 | keras | model | transferred | 2.98023224e-8 | Pass |
| 11 | 1 | keras | training | seeded | 1.49011612e-8 | Pass |
| 12 | 1 | keras | training | transferred | 2.98023224e-8 | Pass |
| 13 | 1 | pytorch | model | seeded | 1.49011612e-8 | Pass |
| 14 | 1 | pytorch | model | transferred | 2.98023224e-8 | Pass |
| 15 | 1 | pytorch | training | seeded | 1.49011612e-8 | Pass |
| 16 | 1 | pytorch | training | transferred | 2.98023224e-8 | Pass |
| 17 | 2 | keras | model | seeded | 2.98023224e-8 | Pass |
| 18 | 2 | keras | model | transferred | 5.96046448e-8 | Pass |
| 19 | 2 | keras | training | seeded | 2.98023224e-8 | Pass |
| 20 | 2 | keras | training | transferred | 5.96046448e-8 | Pass |
| 21 | 2 | pytorch | model | seeded | 2.98023224e-8 | Pass |
| 22 | 2 | pytorch | model | transferred | 2.98023224e-8 | Pass |
| 23 | 2 | pytorch | training | seeded | 2.98023224e-8 | Pass |
| 24 | 2 | pytorch | training | transferred | 2.98023224e-8 | Pass |
| 25 | 3 | keras | model | seeded | 0.00000000e+0 | Pass |
| 26 | 3 | keras | model | transferred | 0.00000000e+0 | Pass |
| 27 | 3 | keras | training | seeded | 0.00000000e+0 | Pass |
| 28 | 3 | keras | training | transferred | 0.00000000e+0 | Pass |
| 29 | 3 | pytorch | model | seeded | 0.00000000e+0 | Pass |
| 30 | 3 | pytorch | model | transferred | 0.00000000e+0 | Pass |
| 31 | 3 | pytorch | training | seeded | 0.00000000e+0 | Pass |
| 32 | 3 | pytorch | training | transferred | 0.00000000e+0 | Pass |
| 33 | 4 | keras | model | seeded | 2.38418579e-7 | Pass |
| 34 | 4 | keras | model | transferred | 1.78813934e-7 | Pass |
| 35 | 4 | keras | training | seeded | 2.38418579e-7 | Pass |
| 36 | 4 | keras | training | transferred | 1.78813934e-7 | Pass |
| 37 | 4 | pytorch | model | seeded | 1.19209290e-7 | Pass |
| 38 | 4 | pytorch | model | transferred | 2.38418579e-7 | Pass |
| 39 | 4 | pytorch | training | seeded | 1.19209290e-7 | Pass |
| 40 | 4 | pytorch | training | transferred | 2.38418579e-7 | Pass |

## Six original training entry points

Each script started from the corresponding transferred fixture. The harness used `--epochs 1 --samples 12 --batch-size 32`, Adam with learning rate 0.005 and the local MNIST files. Each ran one partial training batch, all 1,000 validation samples and all 1,000 test samples. Inputs use /255, centered zero padding for 32×32, nearest resize for other non-28 shapes and grayscale replication for RGB. Case 2 uses a separate global-average and ten-class readout. PyTorch wrote digits.pt and Keras wrote digits.keras. Checkpoint existence was verified, reload was not. The example prediction used the first test digit.

| Case | Framework | Train loss / accuracy | Validation loss / accuracy | Test loss / accuracy | Predicted / true | Checkpoint |
|---:|---|---|---|---|---|---|
| 0 | keras | 2.6431670 / 8.33% | 2.6187852 / 7.80% | 2.6171449 / 7.00% | 6 / 7 | Saved |
| 0 | pytorch | 2.6431673 / 8.33% | 2.6188049 / 7.80% | 2.6171551 / 7.00% | 6 / 7 | Saved |
| 1 | keras | 3.1490567 / 0.00% | 2.5358556 / 8.40% | 2.5265302 / 8.90% | 4 / 7 | Saved |
| 1 | pytorch | 2.8851955 / 8.33% | 2.5364338 / 8.40% | 2.5270752 / 8.90% | 4 / 7 | Saved |
| 2 | keras | 2.2964315 / 16.67% | 2.3118771 / 10.90% | 2.3118030 / 10.80% | 0 / 7 | Saved |
| 2 | pytorch | 2.2662926 / 0.00% | 2.3746083 / 9.00% | 2.3640118 / 9.00% | 3 / 7 | Saved |

The small runs exercised preprocessing, optimizer execution, train/eval switching and prediction. The Python data-download fallback, GPU equivalence, exact training masks, long runs and checkpoint reloading remain outside this baseline. See [engineering notes](ENGINEERING_NOTES.md) for the separate TF.js finite-difference and browser checks.
