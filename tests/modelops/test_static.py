"""Tests for static model analysis."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tempest_modelops import (
    REMOTE_PROVIDERS,
    ModelFormatEnum,
    analyze_model,
    analyze_onnx,
    analyze_ort,
    benchmark_onnx,
    default_providers,
    export_onnx_to_ort,
)
from tempest_modelops._fs import size_mb, size_ratio


class TestDefaultProviders:
    def test_drops_the_remote_provider(self) -> None:
        fake = SimpleNamespace(
            get_available_providers=lambda: [
                "AzureExecutionProvider",
                "CPUExecutionProvider",
            ]
        )
        assert default_providers(fake) == ["CPUExecutionProvider"]

    def test_azure_is_the_only_remote_provider(self) -> None:
        assert frozenset({"AzureExecutionProvider"}) == REMOTE_PROVIDERS


class TestFileSizes:
    def test_missing_path_is_zero(self, tmp_path: Path) -> None:
        assert size_mb(tmp_path / "nope") == 0.0

    def test_directory_is_summed_recursively(self, tmp_path: Path) -> None:
        (tmp_path / "nested").mkdir()
        (tmp_path / "a.bin").write_bytes(b"x" * 1024)
        (tmp_path / "nested" / "b.bin").write_bytes(b"x" * 1024)
        assert size_mb(tmp_path) == pytest.approx(2048 / 1024**2)

    def test_ratio_guards_a_zero_divisor(self) -> None:
        assert size_ratio(0.0, 1.0) == 1.0
        assert size_ratio(1.0, 0.0) == 1.0
        assert size_ratio(4.0, 1.0) == pytest.approx(4.0)


class TestAnalyzeOnnx:
    def test_reads_parameters_opset_and_shapes(self, tiny_onnx: Path) -> None:
        metrics = analyze_onnx(tiny_onnx)
        assert metrics.name == "tiny"
        assert metrics.format == ModelFormatEnum.ONNX
        assert metrics.n_parameters == 8 * 64 + 64
        assert metrics.opset == 17
        assert metrics.disk_size_mb > 0.0
        assert metrics.gflops is None
        assert [spec.name for spec in metrics.inputs] == ["x"]
        assert metrics.inputs[0].shape == ["batch", 8]
        assert metrics.outputs[0].shape == ["batch", 64]

    def test_the_size_counts_the_weights_outside_the_graph(
        self,
        external_onnx: Path,
    ) -> None:
        metrics = analyze_onnx(external_onnx)
        assert metrics.n_parameters == 64 * 256 + 256
        assert metrics.disk_size_mb == pytest.approx(size_mb(external_onnx.parent))
        assert metrics.disk_size_mb > 10 * size_mb(external_onnx)

    def test_the_size_counts_the_weights_of_a_branch(self, tmp_path: Path) -> None:
        """A tensor may live inside an ``If``, as an initializer or a constant."""
        onnx = pytest.importorskip("onnx")
        numpy = pytest.importorskip("numpy")
        helper = onnx.helper
        tensor = onnx.numpy_helper.from_array(numpy.zeros(1024, numpy.float32), "w")
        answer = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1024])
        choice = helper.make_node(
            "If",
            ["flag"],
            ["y"],
            then_branch=helper.make_graph(
                [helper.make_node("Identity", ["w"], ["y"])],
                "then",
                [],
                [answer],
                [tensor],
            ),
            else_branch=helper.make_graph(
                [helper.make_node("Constant", [], ["y"], value=tensor)],
                "else",
                [],
                [answer],
            ),
        )
        flag = helper.make_tensor_value_info("flag", onnx.TensorProto.BOOL, [])
        path = tmp_path / "external" / "branches.onnx"
        path.parent.mkdir()
        onnx.save(
            helper.make_model(helper.make_graph([choice], "g", [flag], [answer])),
            str(path),
            save_as_external_data=True,
            all_tensors_to_one_file=False,
            size_threshold=0,
            convert_attribute=True,
        )
        assert len(list(path.parent.iterdir())) == 2
        assert analyze_onnx(path).disk_size_mb == pytest.approx(size_mb(path.parent))

    def test_name_can_be_overridden(self, tiny_onnx: Path) -> None:
        assert analyze_onnx(tiny_onnx, name="classifier").name == "classifier"

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        pytest.importorskip("onnx")
        with pytest.raises(FileNotFoundError):
            analyze_onnx(tmp_path / "nope.onnx")

    @pytest.mark.skipif(
        importlib.util.find_spec("onnx") is not None,
        reason="onnx installed; the missing-extra path can't be exercised",
    )
    def test_without_the_extra_it_names_the_extra(self, tmp_path: Path) -> None:
        with pytest.raises(ImportError, match=r"\[onnx\]"):
            analyze_onnx(tmp_path / "any.onnx")


class TestAnalyzeOrt:
    def test_reports_shapes_but_not_parameters(
        self, tiny_onnx: Path, tmp_path: Path
    ) -> None:
        pytest.importorskip("onnxruntime")
        [result] = export_onnx_to_ort(tiny_onnx, tmp_path / "out")
        metrics = analyze_ort(result.output_path)
        assert metrics.format == ModelFormatEnum.ORT
        assert metrics.n_parameters == 0
        assert metrics.disk_size_mb > 0.0
        assert metrics.inputs[0].shape == ["batch", 8]

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        pytest.importorskip("onnxruntime")
        with pytest.raises(FileNotFoundError):
            analyze_ort(tmp_path / "nope.ort")


def sklearn_graph(tmp_path: Path, *, zipmap: bool, labels: list[Any]) -> Path:
    """Export a classifier, whose batch dimension has no name.

    Args:
        tmp_path (Path): Where to write the graph.
        zipmap (bool): Answer the scores as a list of dictionaries.
        labels (list[Any]): The three classes.

    Returns:
        Path: The exported ``.onnx``.
    """
    pytest.importorskip("onnxruntime")
    pytest.importorskip("skl2onnx")
    import numpy
    from skl2onnx import to_onnx
    from sklearn.linear_model import LogisticRegression

    rows = numpy.asarray([[0, 1], [1, 0], [2, 2]], dtype=numpy.float32)
    graph = to_onnx(
        LogisticRegression().fit(rows, labels),
        rows,
        options={"zipmap": zipmap},
    )
    destination = tmp_path / "model.onnx"
    destination.write_bytes(graph.SerializeToString())
    return destination


class TestTensorSpecs:
    @pytest.mark.parametrize("zipmap", [False, True])
    @pytest.mark.parametrize("labels", [[0, 1, 2], ["a", "b", "c"]])
    def test_the_ort_file_reads_like_the_onnx_it_came_from(
        self,
        tmp_path: Path,
        zipmap: bool,
        labels: list[Any],
    ) -> None:
        """The runtime answers ``None`` for the batch dimension of these."""
        source = sklearn_graph(tmp_path, zipmap=zipmap, labels=labels)
        [converted] = export_onnx_to_ort(source, tmp_path / "out")

        before, after = analyze_onnx(source), analyze_ort(converted.output_path)

        assert after.inputs == before.inputs
        assert after.outputs == before.outputs
        assert before.inputs[0].shape == ["?", 2]

    def test_a_benchmark_of_that_ort_file_has_the_static_metrics(
        self,
        tmp_path: Path,
    ) -> None:
        source = sklearn_graph(tmp_path, zipmap=False, labels=[0, 1, 2])
        [converted] = export_onnx_to_ort(source, tmp_path / "out")
        profile = benchmark_onnx(converted.output_path, n_repetitions=1, n_warmup=0)
        assert profile.static is not None
        assert profile.static.inputs[0].shape == ["?", 2]

    @pytest.mark.parametrize("zipmap", [False, True])
    @pytest.mark.parametrize("labels", [[0, 1, 2], ["a", "b", "c"]])
    def test_the_type_is_spelled_the_way_the_runtime_spells_it(
        self,
        tmp_path: Path,
        zipmap: bool,
        labels: list[Any],
    ) -> None:
        onnxruntime = pytest.importorskip("onnxruntime")
        source = sklearn_graph(tmp_path, zipmap=zipmap, labels=labels)
        session = onnxruntime.InferenceSession(
            str(source), providers=["CPUExecutionProvider"]
        )
        metrics = analyze_onnx(source)
        assert [spec.dtype for spec in metrics.inputs] == ["tensor(float)"]
        assert [spec.dtype for spec in metrics.outputs] == [
            output.type for output in session.get_outputs()
        ]

    @pytest.mark.parametrize("element", ["DOUBLE", "FLOAT16", "INT64", "BOOL"])
    @pytest.mark.parametrize("wrapped", ["tensor", "sequence", "optional"])
    def test_every_kind_of_type_is_named(
        self,
        tmp_path: Path,
        element: str,
        wrapped: str,
    ) -> None:
        onnx = pytest.importorskip("onnx")
        onnxruntime = pytest.importorskip("onnxruntime")
        declared = onnx.helper.make_tensor_type_proto(
            onnx.TensorProto.DataType.Value(element), ["batch", None, 3]
        )
        if wrapped != "tensor":
            wrap = getattr(onnx.helper, f"make_{wrapped}_type_proto")
            declared = wrap(declared)
        graph = onnx.helper.make_graph(
            [onnx.helper.make_node("Identity", ["x"], ["y"])],
            "echo",
            [onnx.helper.make_value_info("x", declared)],
            [onnx.helper.make_value_info("y", declared)],
        )
        opsets = [onnx.helper.make_opsetid("", 17)]
        path = tmp_path / "echo.onnx"
        onnx.save(
            onnx.helper.make_model(graph, opset_imports=opsets, ir_version=9),
            str(path),
        )

        [spec] = analyze_onnx(path).inputs

        session = onnxruntime.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        assert spec.dtype == session.get_inputs()[0].type
        assert spec.shape == (["batch", "?", 3] if wrapped == "tensor" else [])


class TestAnalyzeModel:
    def test_dispatches_on_the_suffix(self, tiny_onnx: Path) -> None:
        assert analyze_model(tiny_onnx).format == ModelFormatEnum.ONNX

    def test_refuses_a_torch_checkpoint(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / "weights.pt"
        checkpoint.write_bytes(b"not really a checkpoint")
        with pytest.raises(ValueError, match="analyze_torch"):
            analyze_model(checkpoint)


class TestAnalyzeTorch:
    def test_counts_parameters_and_flops(self) -> None:
        torch = pytest.importorskip("torch")
        from tempest_modelops import analyze_torch

        metrics = analyze_torch(
            torch.nn.Linear(128, 10), example_input=torch.randn(1, 128)
        )
        assert metrics.format == ModelFormatEnum.TORCH
        assert metrics.n_parameters == 128 * 10 + 10
        assert metrics.n_trainable_parameters == metrics.n_parameters
        assert metrics.gflops is not None

    def test_flops_are_skipped_without_an_example_input(self) -> None:
        torch = pytest.importorskip("torch")
        from tempest_modelops import analyze_torch

        assert analyze_torch(torch.nn.Linear(4, 2)).gflops is None

    @pytest.mark.skipif(
        importlib.util.find_spec("torch") is not None,
        reason="torch installed; the missing-extra path can't be exercised",
    )
    def test_without_torch_it_says_so(self) -> None:
        from tempest_modelops import analyze_torch

        with pytest.raises(ImportError, match="torch"):
            analyze_torch(object())
