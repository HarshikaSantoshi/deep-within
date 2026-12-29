# Engineering notes · Deep Within

These notes preserve implementation observations for a later case study. The engine findings below concern the tested TensorFlow.js 4.22.0 implementation. They are not guarantees about later releases. [HANDOFF §5.9](../HANDOFF.md) records the earlier investigations. [Framework parity](FRAMEWORK_PARITY.md) records a separate CPU experiment with generated Python.

## A forward result can hide a backward error

A useful minimal test is a 3×3 image of ones pooled with a 2×2 window, stride 2 and SAME padding. TensorFlow.js and the independent reference both returned four ones. The window populations, however, are 4, 2, 2 and 1. For the sum of the four outputs the expected derivative with respect to the input is

```text
1/4  1/4  1/2
1/4  1/4  1/2
1/2  1/2  1
```

The earlier investigation found the native SAME average-pool gradient used 1/4 everywhere. The bottom-right input therefore received one quarter of its expected derivative. The engine now explicitly pads the data and a mask of ones, uses VALID pooling on each, converts the means to sums and divides by the valid count. The mask is independent of model parameters. The resulting gradient includes the correct local divisor. PyTorch export uses the same sum/count construction. The Microscope displays the valid cells and divisor.

Evidence: [pooling implementation](../src/engine/registry/pooling.ts), [independent reference](../src/engine/reference/cpuReference.ts), [finite differences](../src/engine/reference/gradients.test.ts), [forward parity](../src/engine/reference/parity.test.ts). Avoid finite differences across ReLU or leaky-ReLU kinks and exact max-pool ties. The earlier composite test used input seed 112 to keep the perturbations away from kinks. Hold stochastic masks fixed between the two perturbations. Finite differences here concern the browser engine only.

## Dimensions can agree while values disagree

- **Stride signature.** In the historical probe, a 6×6 input, valid 3×3 filter and four-element stride [1,2,2,1] produced [1,4,2,1] in tf.conv2d. Height advanced by one. Passing [2,2] gives the intended 2×2 spatial output. The registry sends two elements.
- **Asymmetric SAME.** Compute output with ceiling division. Put the odd extra cell on the bottom or right. Reuse [padding.ts](../src/engine/padding.ts) in shape inference, receptive fields, window tracing and code generation. Testing even filters and non-square inputs reveals swaps that a square odd filter can conceal.
- **Flatten.** For a 2×2×2 activation, the first two flattened entries must be channels 0 and 1 at (0,0). A naive contiguous NCHW flatten would instead take two columns from channel 0. Both produce eight features and accept the same dense matrix dimensions. The generated PyTorch model permutes to NHWC first. Identical weights and inputs expose a permutation error even when all shape checks pass.
- **Max pooling.** Explicit zero padding could incorrectly win against negative inputs. The generated PyTorch path uses negative infinity. The Microscope indicates the first winning value on ties. This display rule alone does not establish gradient routing.

## Normalization, stochastic operations and losses

The [normalization registry](../src/engine/registry/normalization.ts) uses population variance. For each feature of a flat batch of one, batch variance is zero. The normalized value is zero, and the affine output equals beta if centering is enabled. Starting with moving variance 1, one such training pass leaves moving variance equal to the configured momentum. These are useful sanity checks for old-statistic versus new-statistic momentum conventions.

The earlier tfjs-layers 4.22 training probe threw with center or scale disabled. The engine implements the four affine switch combinations directly. Compare train mode with the independent CPU math and eval mode with the layer API. The Microscope captures the actual moments and inverted dropout multipliers during a seeded preview with updates disabled. A zero output alone cannot identify a dropped unit because its input could already be zero. See [detail tests](../src/engine/layerDetails.test.ts) and [trace parity](../src/features/microscope/layerTraceMath.test.ts).

The engine explicitly constructs float32 one-hot labels. For a trailing Softmax it feeds the preceding logits into fused cross-entropy. Softmax remains visible during inference. Applying it twice can produce plausible-looking probabilities but changes both loss and gradients. The tests include logits of order 1000, where subtracting the maximum before exponentiation matters. Accuracy is based on the class argmax.

## Tensor ownership across a long-lived app

| Boundary | What can go wrong | Decision and check |
|---|---|---|
| Autodiff callback | A forward pass computed before variableGrads loses the needed tape. Temporary accuracy can disappear. | Run the forward path inside the callback and explicitly retain values that must escape. Release loss, accuracy and gradients after the step. |
| Variable creation | TF.js globally registers live variable names. Temporary initializer tensors can outlive their purpose. | Give each store distinct variable names, release the source after variable creation and dispose the store idempotently. |
| Identity output | A pass-through layer can alias the caller’s input. | Clone an aliased output so releasing ForwardResult preserves the caller’s tensor. |
| Optimizer disposal | The 4.22 momentum implementation cleans up its own slots but skips the inherited SGD scalar. | Dispose the inherited scalar too. Revisit this version-specific workaround on upgrades. Test tensor counts before and after cancellation for all four optimizers. |
| Navigation | Disposing the trainer in route cleanup erased a completed run. Keeping the entire inspection runtime live risks stale edits and leaks. | One app-owned Experiment session pauses a live run and retains a single trainer. Completed runs release optimizer slots while keeping prediction weights. Reset or app teardown releases the trainer. Inspection routes exchange detached JS snapshots keyed by architecture fingerprint. |
| Persistence | An architecture alone cannot reconstruct edited or learned values. | Separate architecture and parameter files. Validate all entries before assigning any, including shapes, roles, finiteness and nonnegative moving variance. Retain the recorded origins. |

Relevant code: [runtime](../src/engine/runtime.ts), [weights](../src/engine/weights.ts), [training](../src/training/trainer.ts), [trainer tests](../src/training/trainer.test.ts), [session](../src/state/experimentSession.ts), [browser workflow](../scripts/verify-implement.mjs).

## Measurements worth retaining

- The [earlier browser report](browser-verification.json) covered 48 checks. The handoff records a maximum absolute CPU versus software-WebGL difference of at most 4.8×10⁻⁷ across forward, train-mode and gradient checks. Chrome used ANGLE/SwiftShader. The recorded starter batch-32 training step was about 560 ms on software WebGL versus 11.2 seconds on the CPU backend. These measurements do not predict hardware GPU speed. The earlier unmount-to-zero check predated intentional Experiment retention. Test full teardown separately from changing tabs.
- The earlier Node CPU timings in HANDOFF §11 for a small MNIST network were about 85 ms for a batch-32 forward and 2.0–2.1 s with gradients. For LeNet-5 the corresponding measurements were about 119 ms and 3.7 s. Different workloads and backends should remain separate in any plot.
- The Phase 4 Chrome CPU smoke run used 250 train samples, seed 42, Adam 0.005, batch 32 and two epochs. Validation loss fell from 1.940 to 1.412 and held-out accuracy was 66.3%. This was a workflow check. The Phase 5 Python smoke runs used only 12 training samples each and different starting values. Comparing these as a framework benchmark would be misleading.

For a future case study, preserve the distinction between independent reference math, numerical differentiation, CPU versus WebGL checks, exported-model inference and end-to-end training smoke tests. Each establishes a different claim. Physical GPU performance, cross-framework parameter gradients, optimizer-step agreement and repeated-seed training variance would require separate experiments.