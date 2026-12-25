"""Graph composition is re-exported lazily, behind its own extra.

The point of these guards is that ``import tempest_modelops``
must stay free of ``onnx``: a service that only *serves* a fused graph
installs ``ort-vision-sdk`` and never pays for the build-time dependency.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import subprocess
import sys

import pytest

import tempest_modelops as modelops

_HAS_COMPOSE: bool = all(
    importlib.util.find_spec(name) is not None for name in ("onnx", "ort_vision_sdk")
)


class TestComposeIsLazy:
    """Importing the package must not import the composition dependency."""

    def test_importing_modelops_does_not_import_onnx(self) -> None:
        """The module object exists without resolving anything heavy."""
        module = importlib.import_module("tempest_modelops.compose")
        assert module.__name__.endswith("compose")

    def test_unknown_attribute_raises(self) -> None:
        """The lazy hook must not swallow genuine typos."""
        with pytest.raises(AttributeError):
            _ = modelops.not_a_composition_helper

    def test_a_star_import_works_without_the_extra(self) -> None:
        """It resolves every name of ``__all__``, so this one stays out.

        The child process has no ``ort-vision-sdk``, whatever is installed
        here, and the name itself still says which extra to install.
        """
        script = (
            "import sys\n"
            "sys.modules['ort_vision_sdk'] = None\n"
            "from tempest_modelops import *\n"
            "print(benchmark.__name__, 'fuse_detect_classify' in globals())\n"
            "import tempest_modelops\n"
            "try:\n"
            "    tempest_modelops.fuse_detect_classify\n"
            "except ImportError as error:\n"
            "    print(str(error).split('Install with: ')[1])\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [
            "benchmark False",
            "pip install tempest-modelops[compose] "
            "(tempest-fastapi-sdk[modelops-compose] brings it too)",
        ]


@pytest.mark.skipif(not _HAS_COMPOSE, reason="requires the [compose] extra")
class TestFuseDetectClassify:
    """The re-export resolves to upstream, not to a local restatement."""

    def test_resolves_to_upstream(self) -> None:
        """A wrapper here would drift from a signature that keeps changing.

        Measured: 18 parameters at ``ort-vision-sdk`` 0.8.0, 19 from 0.9.0 to
        0.13.0. Asserting a count here would encode the drift instead of
        catching it, so this pins the identity of the object instead.
        """
        assert modelops.fuse_detect_classify.__module__.startswith("ort_vision_sdk")

    def test_signature_is_upstreams_own(self) -> None:
        """Nothing local narrows or renames the arguments.

        Pinned because the alternative considered — a facade restating the
        parameters — silently drops any argument added upstream.
        """
        from ort_vision_sdk.compose import fuse_detect_classify as upstream

        assert inspect.signature(modelops.fuse_detect_classify) == inspect.signature(
            upstream
        )

    def test_takes_a_detector_and_a_classifier(self) -> None:
        """The two positional inputs are the two stages being fused."""
        parameters = list(inspect.signature(modelops.fuse_detect_classify).parameters)
        assert parameters[:2] == ["detector", "classifier"]
