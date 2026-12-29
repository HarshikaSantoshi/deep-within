# Deep Within

**Deep learning, made visible.**

![A live forward pass through the MNIST demonstration model](public/social-preview.png)

Deep Within is an interactive computer vision laboratory. Build a convolutional network, inspect its tensors, train a classifier and export Python that follows the same layout and loss conventions. Computation runs on the device with TensorFlow.js. The app uses static assets and needs no account, API key or server-side training.

## Start locally

Use Node.js 22.12+ or 24 and npm. From the repository root run

```sh
npm ci
npm run dev
```

Open the URL printed by Vite, normally [localhost:5173](http://localhost:5173). A modern browser with WebGL is recommended. The CPU fallback works best with small training subsets. Try `/architect?backend=cpu` to request it explicitly.

## Explore

| Route | What to try |
| --- | --- |
| `/` | Choose a held-out digit. Click a layer to follow the live activations and softmax prediction. |
| `/architect` | Add layers, change the input, edit a kernel and explore the Tensor and Spatial Network views. Use the drag handle or focus it and press Space, arrow keys and Space to reorder. |
| `/microscope` | Choose a layer. Scrub through the arithmetic or switch to train-mode preview for BatchNorm and dropout. |
| `/experiment` | Train a compact classifier or a compatible Architect stack. Inspect gradients, update rules and kernel checkpoints. Predict from samples, uploads or drawn digits. |
| `/implement` | Select the parameter source and generate PyTorch or TensorFlow/Keras models or training scripts. Export the architecture and weights separately. |
| `/experiments` | Launch any of eight guided investigations, from edge detection to building your own CNN. |

The landing model was trained with the same trainer on 1,500 bundled MNIST training images for two epochs. The demo uses the first example per class from the separate test split. Input pixels, architecture and learned weights are bundled, while feature maps and probabilities are computed at runtime. This small model can misclassify digits. The animation illustrates execution order. Per-plane color scales emphasize spatial patterns and cannot be used to compare magnitudes across channels.

## Keep your work

Open **Library** at `/experiments` for eight guided experiments. Launch a preset, use the numbered steps to move between workspaces, and change the network or training settings to test a prediction. The guide uses a temporary project. Choose **Library & exit** and **Return to my project** to restore your own work. Download guide models before replacing a guide or reloading the page.

In Experiment, choose **Single experiment** or **A/B comparison**. Switching modes pauses training and keeps each mode’s results in memory. The comparison starts with the single experiment’s applied dataset on first entry. Later dataset changes and resets apply to the selected mode only. Download trained weights or the complete model before reloading.

The browser stores one personal architecture locally. Download both architecture and weight files to preserve a model. The complete Experiment ZIP includes the scripts, settings, class mapping, preprocessing recipe, metrics and split manifest. Images are excluded. Keep the source images in their original relative paths and follow the included README to reproduce the split.

For custom datasets, select a parent folder or ZIP with one directory per class and at least three PNG, JPEG or WebP images per class. The importer supports 2–100 classes and up to 3,000 images, subject to decode, archive and working memory limits. Use small inputs and batches on phones. Device and backend rounding can change training results even with matched seeds.

## Build and verify

```sh
npm run typecheck
npm run lint
npm test -- --maxWorkers=2
npm run build
npm run preview
```

For optional browser verification, install Chrome on the machine and pass a running Vite URL to each script, for example

```sh
node scripts/verify-release.mjs http://localhost:5173
node scripts/verify-guides.mjs http://localhost:5173
node scripts/verify-dynamics.mjs http://localhost:5173
```

Optional `npm run verify:codegen` executes the [frozen framework suite](docs/FRAMEWORK_PARITY.md). Its Python frameworks are separate from frontend development. It checks forward parity and script execution. Training trajectories and gradients are not certified across frameworks.

## Static hosting

Serve the generated `dist/` at the origin root. The included `vercel.json` configures Vite, the build output and direct navigation to every workspace. On other static hosts rewrite the five application paths to `index.html` and serve `/assets` and `/data` directly. Set `SITE_URL` to the canonical HTTPS origin at build time for absolute social image URLs. Vercel production and deployment host variables are used when available.

Maintainers can regenerate the demonstration checkpoint with `node scripts/train-landing.mjs` and the 1200 × 630 preview with `node scripts/social-preview.mjs http://localhost:5173` while Vite runs. These commands overwrite only the respective demo assets.

## Dataset information & credits

- **MNIST** — Yann LeCun, Corinna Cortes and Christopher J.C. Burges, *The MNIST database of handwritten digits*. Derived from NIST data. The subset uses the [CVDF distribution](https://storage.googleapis.com/cvdf-datasets/mnist/).
- **[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)** — Han Xiao, Kashif Rasul and Roland Vollgraf, Zalando Research, 2017.
- **[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)** — Alex Krizhevsky, Vinod Nair and Geoffrey Hinton.

The app bundles subsets and keeps official test examples separate. See the original distributions for terms and `public/data` for the source manifests. XOR patches are generated locally from the split seed. Custom images are supplied by the user and remain on the device.

See [HANDOFF.md](HANDOFF.md) for engineering notes and [framework parity](docs/FRAMEWORK_PARITY.md) for optional Python verification.

## License

The application code is available under the [MIT License](LICENSE). Dataset, font and library licenses remain with their respective authors.
