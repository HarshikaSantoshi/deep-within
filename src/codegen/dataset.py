def dataset(directory):
    import gzip
    import hashlib
    root = Path(directory).resolve()
    doc = json.loads(Path(__file__).with_name("splits.json").read_text(encoding="utf-8"))
    if doc["id"] != DATASET or doc["classes"] != CLASSES or doc["seed"] != SPLIT_SEED:
        raise ValueError("Wrong dataset, class mapping or split seed")
    parts = [doc["splits"][k] for k in ("train", "val", "test")]
    if [len(p) for p in parts] != COUNTS:
        raise ValueError("Unexpected split sizes")
    rows = sum(parts, [])
    ids = [row["index"] for row in rows]
    if sorted(ids) != list(range(len(rows))):
        raise ValueError("Missing or overlapping split entries")
    labels = np.array([row["label"] for row in rows], dtype=np.int64)
    if min(labels) < 0 or max(labels) >= len(CLASSES):
        raise ValueError("Unknown class")
    if DATASET == "xor-patches":
        def image(index):
            rng = uniforms(SPLIT_SEED ^ index)
            x = np.array([int(64 * next(rng)) for _ in range(256)], np.uint8).reshape(16, 16)
            x[2:7, 2:7] += 192 * (index & 1)
            x[9:14, 9:14] += 192 * ((index >> 1) & 1)
            return x[..., None]
        return np.stack([image(i) for i in ids]), labels
    if DATASET == "custom":
        paths = []
        for row in rows:
            path = (root / row["path"]).resolve()
            if (path.relative_to(root).parts[0] != CLASSES[row["label"]]
                    or not path.is_file() or path.stat().st_size > 8388608):
                raise ValueError("Check local image and class folder: " + str(path))
            paths.append(path)
        return np.array(paths, dtype=object), labels

    def read(role):
        entry = next(f for f in FILES if f["role"] == role)
        raw = (root / entry["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("Wrong dataset file: " + entry["path"])
        return raw

    if not np.array_equal(np.array(json.loads(read("labels")))[ids], labels):
        raise ValueError("Manifest labels disagree with source")
    images = np.frombuffer(gzip.decompress(read("images")), np.uint8)
    return images.reshape(-1, *SOURCE_SHAPE)[ids], labels
