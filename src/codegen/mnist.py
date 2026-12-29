def mnist(directory):
    """Use Deep Within's local data/ files or reconstruct the same subset from IDX."""
    import gzip
    from pathlib import Path
    from urllib.request import urlopen

    root = Path(directory)
    if (root / "mnist.bin").exists():
        images = np.frombuffer(gzip.decompress((root / "mnist.bin").read_bytes()), np.uint8).reshape(7000, 28, 28)
        labels = np.array(json.loads((root / "labels.json").read_text()), dtype=np.int64)
    else:
        base = "https://storage.googleapis.com/cvdf-datasets/mnist/"

        def read(name, offset):
            with urlopen(base + name, timeout=90) as response:
                return np.frombuffer(gzip.decompress(response.read()), np.uint8, offset=offset)

        state = 4217
        xs, ys = [], []
        for prefix, n, take in [("train", 60000, 6000), ("t10k", 10000, 1000)]:
            idx = list(range(n))
            for i in range(n - 1, 0, -1):
                state = (1664525 * state + 1013904223) & 0xffffffff
                j = (state * (i + 1)) >> 32
                idx[i], idx[j] = idx[j], idx[i]
            xs.append(read(prefix + "-images-idx3-ubyte.gz", 16).reshape(n, 28, 28)[idx[:take]])
            ys.append(read(prefix + "-labels-idx1-ubyte.gz", 8)[idx[:take]])
        images, labels = np.concatenate(xs), np.concatenate(ys).astype(np.int64)
    if labels.shape != (7000,) or labels.min() < 0 or labels.max() > 9:
        raise ValueError("Expected 7000 digit labels")
    return images, labels


def preprocess(images):
    """Raw grayscale uint8 batches, white ink on black. Preserve the 32px MNIST border."""
    h, w, c = INPUT_SHAPE
    x = np.asarray(images, dtype=np.float32).reshape(-1, 28, 28, 1) / 255.0
    if (h, w) == (32, 32):
        x = np.pad(x, ((0, 0), (2, 2), (2, 2), (0, 0)))
    elif (h, w) != (28, 28):
        rows = ((np.arange(h) + 0.5) * 28 / h).astype(int)
        cols = ((np.arange(w) + 0.5) * 28 / w).astype(int)
        x = x[:, rows[:, None], cols, :]
    return np.repeat(x, c, axis=-1) if c == 3 else x


def batches(images, labels, start, stop, size, seed=None):
    order = list(range(start, stop))
    if seed is not None:
        rand = uniforms(seed)
        for i in range(len(order) - 1, 0, -1):
            j = int(next(rand) * (i + 1))
            order[i], order[j] = order[j], order[i]
    for i in range(0, len(order), size):
        ids = order[i:i+size]
        yield preprocess(images[ids]), labels[ids]
