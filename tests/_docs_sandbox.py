"""The files a docs reader is assumed to have, built small enough to run.

The recipes name the reader's own artifacts (``models/classify.onnx``,
``artifacts/risk.pkl``, ``calib/000.npy``...). The examples guard runs every
block in a directory prepared by :func:`populate`, so an example that names a
file is executed against a real one instead of being skipped.
"""

from __future__ import annotations

import json
from pathlib import Path

CLASSIFIERS: tuple[str, ...] = (
    "models/classify.onnx",
    "models/classify.int8.onnx",
    "models/n.onnx",
    "models/s.onnx",
    "models/m.onnx",
    "dist/logreg/logreg.onnx",
    "dist/mlp/mlp.onnx",
    "dist/forest/forest.onnx",
)
"""Image classifiers the pages name, all the same three-channel graph."""

EXPORTS: tuple[str, ...] = (
    "exports/distilbert",
    "exports/minha-arquitetura",
    "exports/my-architecture",
)
"""Directories the pages describe as the output of ``optimum-cli export``."""


def write_image_model(path: Path, *, side: int | None) -> None:
    """Write a pooling plus dense graph over ``images`` (batch, 3, H, W).

    Args:
        path (Path): Where to write the ``.onnx`` file.
        side (int | None): Fixed height and width, or ``None`` for the
            symbolic ``height`` and ``width`` of a detector.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    weights = np.random.default_rng(0).standard_normal((3, 4)).astype(np.float32)
    height, width = (side, side) if side is not None else ("height", "width")
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["images"], ["pooled"]),
            helper.make_node("Flatten", ["pooled"], ["flat"]),
            helper.make_node("MatMul", ["flat", "W"], ["logits"]),
        ],
        "image",
        [
            helper.make_tensor_value_info(
                "images", TensorProto.FLOAT, ["batch", 3, height, width]
            )
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 4])],
        [numpy_helper.from_array(weights, "W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


def populate(root: Path) -> None:
    """Create every file the pages assume, under ``root``.

    Args:
        root (Path): An empty directory the examples will run in.
    """
    import joblib
    import numpy as np
    from sklearn.datasets import load_iris
    from sklearn.ensemble import RandomForestClassifier

    for name in CLASSIFIERS:
        write_image_model(root / name, side=8)
    write_image_model(root / "models/detect.onnx", side=None)

    batch = np.random.default_rng(1).standard_normal((1, 3, 8, 8)).astype(np.float32)
    for directory in ("samples", "calib", "artifacts"):
        (root / directory).mkdir()
    np.save(root / "samples/real_batch.npy", batch)
    for index in range(128):
        np.save(root / f"calib/{index:03d}.npy", batch)

    for name in EXPORTS:
        write_image_model(root / name / "model.onnx", side=8)
        config = {
            "model_type": "distilbert" if name.endswith("distilbert") else "custom",
            "num_attention_heads": 12,
            "hidden_size": 768,
        }
        (root / name / "config.json").write_text(json.dumps(config), encoding="utf-8")

    features, target = load_iris(return_X_y=True)
    model = RandomForestClassifier(n_estimators=8, random_state=0)
    model.fit(features, target)
    joblib.dump(model, root / "artifacts/risk.pkl")
    joblib.dump({"champion": model, "challenger": model}, root / "bundle.pkl")
