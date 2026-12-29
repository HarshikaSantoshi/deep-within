"""Additional live trained-model checks. No writes to the frozen Phase 5 reference."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

root = Path(sys.argv[1]).resolve()
source = Path("public/data").resolve()
os.chdir(root)
expected = json.loads(Path("expected.json").read_text())
doc = json.loads(Path("splits.json").read_text(encoding="utf-8"))
custom = doc["id"] == "custom"
if custom:
    source = root / "images"
    for split in doc["splits"].values():
        for row in split:
            path = source / row["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            pixels = ((np.arange(9*7*3)*7 + row["index"]*13) % 256).astype(np.uint8)
            Image.fromarray(pixels.reshape(9, 7, 3)).save(path)


def load(target, mode):
    name = f"deep_within_{target}_{mode}"
    spec = importlib.util.spec_from_file_location(name, root / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


for target in ("pytorch", "keras"):
    training = load(target, "training")
    model = load(target, "model")
    images, labels = training.dataset(source)
    first = sum(training.COUNTS[:2])
    assert labels[first] == doc["splits"]["test"][0]["label"]
    x = images[first]
    np.testing.assert_allclose(training.preprocess([x]).flatten(), expected["pixels"], atol=1e-6, rtol=0)
    scores = model.predict_image(model.build_model(), x)
    assert list(scores) == doc["classes"]
    values = list(scores.values())
    np.testing.assert_allclose(values, expected["expected"], atol=1e-5, rtol=1e-5)
    print(doc["id"], target, "max probability error", np.max(np.abs(np.subtract(values, expected["expected"]))))
    if os.environ.get("DW_FORWARD_ONLY") != "1":
        sys.argv = ["training", "--data", str(source)]
        training.main()
