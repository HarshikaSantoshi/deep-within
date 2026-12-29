"""Invoked by DW_PYTHON=python vitest run src/codegen/generate.test.ts."""
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import numpy as np
import torch
import tensorflow as tf
import keras

torch.set_num_threads(1)
print("PyTorch", torch.__version__, "TensorFlow", tf.__version__, "Keras", keras.__version__)
root = Path(sys.argv[1])
data = Path("public/data").resolve()
for path in sorted(root.glob("*.py")):
    index, framework, mode = path.stem.split("_")
    fixture = json.loads((root / (index + ".json")).read_text())
    x = np.asarray(fixture["input"], np.float32).reshape(fixture["shape"])
    mod = runpy.run_path(str(path))
    for label in ["seeded", "transferred"]:
        weights = root / (index + ".weights.json") if label == "transferred" else None
        model = mod["build_model"](weights)
        if framework == "pytorch":
            with torch.no_grad():
                output = model(torch.from_numpy(x).permute(0, 3, 1, 2))
                if output.ndim == 4:
                    output = output.permute(0, 2, 3, 1)
                actual = output.numpy()
        else:
            actual = model(x, training=False).numpy()
        target = fixture[label]
        expected = np.array(target["values"]).reshape(target["shape"])
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
        print(path.stem, label, float(np.abs(actual - expected).max()), flush=True)
    if index in ("0", "1", "2") and mode == "training":
        # Run each entry point including optimizer, evaluation, checkpoint and prediction.
        sys.argv = [str(path), "--data", str(data), "--epochs", "1", "--samples", "12",
                    "--batch-size", "32", "--weights", str(weights)]
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as temp:
            try:
                os.chdir(temp)
                mod["main"]()
                assert Path("digits.pt" if framework == "pytorch" else "digits.keras").is_file()
            finally:
                os.chdir(previous)
