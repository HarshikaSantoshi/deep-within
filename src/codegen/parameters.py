# Deep Within uses per-parameter Mulberry32 streams in NHWC storage order.
def uniforms(seed):
    mask = 0xffffffff
    while True:
        seed = (seed + 0x6d2b79f5) & mask
        t = ((seed ^ (seed >> 15)) * (seed | 1)) & mask
        t ^= (t + (t ^ (t >> 7)) * (t | 61)) & mask
        yield (t ^ (t >> 14)) / 4294967296


def initialize(shape, seed, kind, scale):
    if kind == "constant":
        return np.full(shape, scale, dtype=np.float32)
    size = math.prod(shape)
    rng = uniforms(seed)
    if kind == "uniform":
        values = -scale + 2 * scale * np.fromiter(rng, dtype=np.float64, count=size)
    else:
        # Untruncated Box–Muller pairs, including the spare for odd counts.
        values = np.empty(size + size % 2)
        for i in range(0, size, 2):
            u = next(rng)
            while u <= 2.220446049250313e-16:
                u = next(rng)
            angle = 2 * math.pi * next(rng)
            r = math.sqrt(-2 * math.log(u))
            values[i:i+2] = (r * math.cos(angle) * scale, r * math.sin(angle) * scale)
    return values[:size].astype(np.float32).reshape(shape)


def parameters(path=None):
    if path is None:
        return {key: initialize(*spec) for key, spec in SPECS.items()}
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if (doc["kind"] != "deep-within.weights" or doc["schemaVersion"] != 1
            or doc["architectureFingerprint"] != FINGERPRINT or doc["architectureSeed"] != SEED):
        raise ValueError("Incompatible Deep Within weights")
    arrays = {}
    for p in doc["parameters"]:
        key = p["layerId"] + "/" + p["name"]
        if key not in SPECS or key in arrays or p["shape"] != SPECS[key][0]:
            raise ValueError("Unexpected parameter or shape: " + key)
        v = np.asarray(p["values"], dtype=np.float32)
        if not np.isfinite(v).all() or (p["name"] == "movingVariance" and (v < 0).any()):
            raise ValueError("Invalid values: " + key)
        arrays[key] = v.reshape(p["shape"])
    if arrays.keys() != SPECS.keys():
        raise ValueError("Missing parameters")
    return arrays
