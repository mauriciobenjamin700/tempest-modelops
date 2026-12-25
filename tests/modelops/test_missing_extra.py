"""A missing dependency names the extra of this package and the SDK's.

Who uses ``tempest_fastapi_sdk.modelops`` declared ``[modelops-onnx]``, not
``tempest-modelops[onnx]``, and may never have heard of this package.
"""

from __future__ import annotations

import re
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest

from tempest_modelops import (
    PredictionMetrics,
    compact,
    export,
    monitoring,
    pickled,
    quantize,
    sklearn,
    static,
)
from tempest_modelops._extras import SDK_EXTRAS, install_hint

ROOT: Path = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("missing", "call", "requirement", "sdk_extra"),
    [
        ("onnx", static._require_onnx, "tempest-modelops[onnx]", "modelops-onnx"),
        (
            "onnxruntime",
            static._require_onnxruntime,
            "tempest-modelops[onnx]",
            "modelops-onnx",
        ),
        (
            "onnxruntime",
            quantize._require_onnx_quantization,
            "tempest-modelops[onnx]",
            "modelops-onnx",
        ),
        (
            "onnxruntime",
            quantize._require_ort_transformers,
            "tempest-modelops[onnx]",
            "modelops-onnx",
        ),
        (
            "onnxruntime",
            export._require_ort_converter,
            "tempest-modelops[onnx]",
            "modelops-onnx",
        ),
        (
            "skl2onnx",
            sklearn._require_skl2onnx,
            "tempest-modelops[sklearn]",
            "modelops-sklearn",
        ),
        (
            "numpy",
            sklearn._require_numpy,
            "tempest-modelops[sklearn]",
            "modelops-sklearn",
        ),
        (
            "joblib",
            lambda: pickled.load_sklearn_artifact(__file__),
            "tempest-modelops[sklearn]",
            "modelops-sklearn",
        ),
        ("numpy", compact._require_numpy, "tempest-modelops[modelops]", "modelops"),
        ("numpy", monitoring._require_numpy, "tempest-modelops[modelops]", "modelops"),
        (
            "prometheus_client",
            PredictionMetrics,
            "tempest-modelops[prometheus]",
            "prometheus",
        ),
        ("torch", static._require_torch, "tempest-agents[local]", "genai"),
        (
            "bitsandbytes",
            quantize._require_transformers,
            "tempest-agents[local,quant]",
            "genai,genai-quant",
        ),
    ],
)
def test_the_message_names_both_packages(
    missing: str,
    call: Callable[[], object],
    requirement: str,
    sdk_extra: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in [name for name in sys.modules if name.split(".", 1)[0] == missing]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(ImportError) as caught:
        call()
    message = str(caught.value)
    assert f"pip install {requirement} " in message
    assert f"(tempest-fastapi-sdk[{sdk_extra}] brings it too)" in message


def test_every_extra_has_its_name_in_the_sdk() -> None:
    """An extra added to the package cannot be left without the SDK's name."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = project["project"]["optional-dependencies"]
    ours = {name for name in SDK_EXTRAS if name.startswith("tempest-modelops[")}
    assert ours == {f"tempest-modelops[{extra}]" for extra in extras}


def test_no_module_writes_the_command_by_hand() -> None:
    """A message that skips ``install_hint`` names this package alone."""
    by_hand = re.compile(r"pip install tempest-")
    assert by_hand.search(install_hint("tempest-modelops[onnx]"))
    offenders = [
        path.name
        for path in sorted((ROOT / "tempest_modelops").rglob("*.py"))
        if by_hand.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
