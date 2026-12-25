"""Tests for ONNX export, ORT conversion and graph optimization."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from tempest_modelops import (
    ORT_CONFIG_SUFFIXES,
    GraphOptimizationLevelEnum,
    ModelFormatEnum,
    OrtOptimizationStyleEnum,
    export_onnx_to_ort,
    optimize_onnx_graph,
)
from tempest_modelops._fs import size_mb


class TestExportOnnxToOrt:
    def test_writes_an_ort_file_and_its_operator_config(
        self, tiny_onnx: Path, tmp_path: Path
    ) -> None:
        pytest.importorskip("onnxruntime")
        output = tmp_path / "mobile"
        [result] = export_onnx_to_ort(tiny_onnx, output)
        written = Path(result.output_path)
        assert written.suffix == ".ort"
        assert written.parent == output
        assert result.format == ModelFormatEnum.ORT
        assert result.source_path == str(tiny_onnx)
        assert result.output_size_mb > 0.0
        assert result.optimization_style == OrtOptimizationStyleEnum.FIXED
        assert result.extra_files
        assert any(
            config.endswith(ORT_CONFIG_SUFFIXES[0]) for config in result.extra_files
        )

    def test_runtime_style_is_recorded(self, tiny_onnx: Path, tmp_path: Path) -> None:
        pytest.importorskip("onnxruntime")
        results = export_onnx_to_ort(
            tiny_onnx,
            tmp_path / "runtime",
            optimization_style=OrtOptimizationStyleEnum.RUNTIME,
        )
        assert results
        assert all(
            result.optimization_style == OrtOptimizationStyleEnum.RUNTIME
            for result in results
        )

    def test_a_plain_string_style_is_accepted(
        self, tiny_onnx: Path, tmp_path: Path
    ) -> None:
        pytest.importorskip("onnxruntime")
        [result] = export_onnx_to_ort(
            tiny_onnx, tmp_path / "str", optimization_style="fixed"
        )
        assert result.optimization_style == OrtOptimizationStyleEnum.FIXED

    def test_converts_a_whole_directory(
        self, tiny_onnx: Path, bigger_onnx: Path, tmp_path: Path
    ) -> None:
        pytest.importorskip("onnxruntime")
        results = export_onnx_to_ort(tiny_onnx.parent, tmp_path / "batch")
        produced = {Path(result.output_path).stem for result in results}
        assert {tiny_onnx.stem, bigger_onnx.stem} <= produced
        assert all(Path(result.source_path).suffix == ".onnx" for result in results)

    def test_the_weights_outside_the_graph_count_in_the_ratio(
        self, external_onnx: Path, tmp_path: Path
    ) -> None:
        """The ``.ort`` holds them, so the source has to count them too."""
        pytest.importorskip("onnxruntime")
        [result] = export_onnx_to_ort(external_onnx, tmp_path / "mobile")
        assert result.source_size_mb == pytest.approx(size_mb(external_onnx.parent))
        assert 0.5 < result.size_ratio < 2.0

    def test_missing_input_raises(self, tmp_path: Path) -> None:
        pytest.importorskip("onnxruntime")
        with pytest.raises(FileNotFoundError):
            export_onnx_to_ort(tmp_path / "nope.onnx")

    @pytest.mark.skipif(
        importlib.util.find_spec("onnx") is not None,
        reason="onnx installed; the missing-extra path can't be exercised",
    )
    def test_without_the_extra_it_names_the_extra(self, tmp_path: Path) -> None:
        with pytest.raises(ImportError, match=r"\[onnx\]"):
            export_onnx_to_ort(tmp_path / "any.onnx")


class TestOptimizeOnnxGraph:
    def test_writes_an_optimized_graph(self, tiny_onnx: Path, tmp_path: Path) -> None:
        pytest.importorskip("onnxruntime")
        destination = tmp_path / "nested" / "tiny.opt.onnx"
        result = optimize_onnx_graph(tiny_onnx, destination)
        assert destination.is_file()
        assert result.format == ModelFormatEnum.ONNX
        assert result.output_size_mb > 0.0
        assert result.size_ratio > 0.0
        assert result.opset == 17

    @pytest.mark.parametrize("folder", ["optimized", "external"])
    def test_a_graph_with_its_weights_outside_still_loads(
        self, external_onnx: Path, tmp_path: Path, folder: str
    ) -> None:
        """In another folder, and in the folder of the model it came from."""
        onnxruntime = pytest.importorskip("onnxruntime")
        destination = tmp_path / folder / "heavy.opt.onnx"
        result = optimize_onnx_graph(external_onnx, destination)

        for path in (external_onnx, destination):
            onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        [weights] = result.extra_files
        assert Path(weights).parent == destination.parent
        assert result.output_size_mb == pytest.approx(
            size_mb(destination) + size_mb(weights)
        )
        assert result.source_size_mb == pytest.approx(
            size_mb(external_onnx) + size_mb(f"{external_onnx}.data")
        )

    def test_without_onnx_it_optimizes_and_does_not_know_the_opset(
        self, tiny_onnx: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("onnxruntime")
        monkeypatch.setitem(sys.modules, "onnx", None)
        result = optimize_onnx_graph(tiny_onnx, tmp_path / "tiny.opt.onnx")
        assert result.opset is None
        assert result.output_size_mb == size_mb(result.output_path) > 0.0

    @pytest.mark.parametrize("suffix", [".ort", ".ORT"])
    def test_an_ort_file_is_a_source_too(
        self, tiny_onnx: Path, tmp_path: Path, suffix: str
    ) -> None:
        """The runtime reads it by its suffix, and ``onnx`` cannot parse it."""
        pytest.importorskip("onnxruntime")
        [converted] = export_onnx_to_ort(tiny_onnx, tmp_path / "ort")
        source = Path(converted.output_path).rename(tmp_path / f"tiny{suffix}")
        result = optimize_onnx_graph(source, tmp_path / "tiny.opt.onnx")
        assert result.opset == 17
        assert result.source_size_mb == size_mb(source) > 0.0
        assert result.extra_files == []

    def test_a_plain_string_level_is_accepted(
        self, tiny_onnx: Path, tmp_path: Path
    ) -> None:
        pytest.importorskip("onnxruntime")
        result = optimize_onnx_graph(tiny_onnx, tmp_path / "basic.onnx", level="basic")
        assert Path(result.output_path).is_file()

    def test_every_declared_level_maps_to_the_runtime(self) -> None:
        onnxruntime = pytest.importorskip("onnxruntime")
        from tempest_modelops.export import _GRAPH_LEVEL_ATTRS

        for level in GraphOptimizationLevelEnum:
            attribute = _GRAPH_LEVEL_ATTRS[level]
            assert attribute.startswith("ORT_")
            if level is not GraphOptimizationLevelEnum.LAYOUT:
                assert hasattr(onnxruntime.GraphOptimizationLevel, attribute)

    def test_missing_input_raises(self, tmp_path: Path) -> None:
        pytest.importorskip("onnxruntime")
        with pytest.raises(FileNotFoundError):
            optimize_onnx_graph(tmp_path / "nope.onnx", tmp_path / "out.onnx")


class TestExportTorchToOnnx:
    def test_round_trips_a_linear_module(self, tmp_path: Path) -> None:
        torch = pytest.importorskip("torch")
        pytest.importorskip("onnx")
        from tempest_modelops import analyze_onnx, export_torch_to_onnx

        destination = tmp_path / "linear.onnx"
        result = export_torch_to_onnx(
            torch.nn.Linear(16, 4),
            destination,
            example_input=torch.randn(1, 16),
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={"features": {0: "batch"}},
        )
        assert result.opset == 17
        assert result.format == ModelFormatEnum.ONNX
        assert analyze_onnx(destination).n_parameters == 16 * 4 + 4

    def test_the_result_names_every_file_the_model_needs(self, tmp_path: Path) -> None:
        """The exporter leaves the weights in a second file."""
        torch = pytest.importorskip("torch")
        onnxruntime = pytest.importorskip("onnxruntime")
        from tempest_modelops import export_torch_to_onnx

        built, shipped = tmp_path / "built", tmp_path / "shipped"
        shipped.mkdir()
        result = export_torch_to_onnx(
            torch.nn.Linear(64, 64),
            built / "linear.onnx",
            example_input=torch.randn(1, 64),
        )

        files = {result.output_path, *result.extra_files}
        assert files == {str(path) for path in built.iterdir()}
        assert result.output_size_mb == pytest.approx(size_mb(built))
        for file in files:
            shutil.copy(file, shipped)
        onnxruntime.InferenceSession(
            str(shipped / "linear.onnx"), providers=["CPUExecutionProvider"]
        )

    def test_the_opset_is_the_one_in_the_file(self, tmp_path: Path) -> None:
        """The exporter keeps a newer one for what the older cannot express."""
        torch = pytest.importorskip("torch")
        pytest.importorskip("onnx")
        from tempest_modelops import analyze_onnx, export_torch_to_onnx

        class Smooth(torch.nn.Module):
            """Antialiased upsampling, which exists since opset 18."""

            def forward(self, image: Any) -> Any:
                """Double both sides of ``image``."""
                return torch.nn.functional.interpolate(
                    image, scale_factor=2, mode="bilinear", antialias=True
                )

        destination = tmp_path / "smooth.onnx"
        result = export_torch_to_onnx(
            Smooth(), destination, example_input=torch.randn(1, 3, 8, 8), opset=17
        )
        assert result.opset == analyze_onnx(destination).opset
