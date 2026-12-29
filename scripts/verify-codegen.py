"""Run via npm run verify:codegen. Never writes inside the v1 baseline."""
import contextlib
import io
import json
import platform
import os
from pathlib import Path
import runpy
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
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
reference = json.loads(Path("verification/framework-parity/v1/results.json").read_text())
tolerance = {"atol": 2e-5, "rtol": 2e-5}
if any(reference[k] != v for k, v in tolerance.items()):
    raise ValueError("v1 tolerance changed")
forward_only = os.environ.get("DW_FORWARD_ONLY") == "1"
report = {
    "baseline": "v1", **tolerance, "forwardOnly": forward_only,
    "python": platform.python_version(), "tensorflow": tf.__version__,
    "keras": keras.__version__, "torch": torch.__version__, "numpy": np.__version__,
    "results": [], "training": []
}
destination = Path("coverage/framework-parity/latest.json").resolve()
destination.parent.mkdir(parents=True, exist_ok=True)


def save():
    destination.write_text(json.dumps(report, indent=2), encoding="utf8")


save()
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
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise ValueError(f"{path.stem} invalid output shape or values")
        error = float(np.abs(actual - expected).max())
        key = dict(index=int(index), framework=framework, mode=mode, weights=label)
        original = next(row for row in reference["results"] if all(row[k] == v for k, v in key.items()))
        report["results"].append({**key, "shape": list(actual.shape), "actual": actual.flatten().tolist(),
                                  "maxAbsoluteError": error, "v1MaxAbsoluteError": original["maxAbsoluteError"]})
        save()
        print(path.stem, label, error, "v1", original["maxAbsoluteError"], flush=True)
        np.testing.assert_allclose(actual, expected, equal_nan=False, **tolerance)
    if not forward_only and index in ("0", "1", "2") and mode == "training":
        # Run each entry point including optimizer, evaluation, checkpoint and prediction.
        sys.argv = [str(path), "--data", str(data), "--epochs", "1", "--samples", "12",
                    "--batch-size", "32", "--weights", str(weights)]
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as temp:
            try:
                os.chdir(temp)
                log = io.StringIO()
                with contextlib.redirect_stdout(log):
                    mod["main"]()
                checkpoint = Path("digits.pt" if framework == "pytorch" else "digits.keras")
                if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
                    raise RuntimeError("Missing training checkpoint")
                report["training"].append({"script": path.name, "stdout": log.getvalue()})
                save()
                print(log.getvalue())
            finally:
                os.chdir(previous)

if len(report["results"]) != 40 or len(report["training"]) != (0 if forward_only else 6):
    raise RuntimeError("Incomplete parity matrix")
report["passed"] = True
save()
print("Current results:", destination)
