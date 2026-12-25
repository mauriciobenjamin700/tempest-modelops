"""Tests for the edge predictor and its HTTP surface."""

from __future__ import annotations

from pathlib import Path

import pytest

from tempest_modelops.serving import (
    DEFAULT_INTRA_OP_THREADS,
    OnnxPredictor,
)
from tempest_modelops.sklearn import export_sklearn_to_onnx

pytest.importorskip("sklearn")
pytest.importorskip("skl2onnx")
pytest.importorskip("onnxruntime")


@pytest.fixture
def classifier_path(tmp_path: Path) -> Path:
    """Export a small multi-class classifier and return its path."""
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier

    features, target = make_classification(
        n_samples=120,
        n_features=4,
        n_informative=4,
        n_redundant=0,
        n_repeated=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=0,
    )
    model = RandomForestClassifier(n_estimators=8, random_state=0).fit(
        features,
        target,
    )
    export = export_sklearn_to_onnx(model, features[:10], tmp_path / "c.onnx")
    return Path(export.path)


@pytest.fixture
def regressor_path(tmp_path: Path) -> Path:
    """Export a regressor and return its path."""
    from sklearn.datasets import make_regression
    from sklearn.linear_model import LinearRegression

    features, target = make_regression(n_samples=80, n_features=4, random_state=0)
    model = LinearRegression().fit(features, target)
    export = export_sklearn_to_onnx(model, features[:10], tmp_path / "r.onnx")
    return Path(export.path)


class TestPredictorLoading:
    def test_it_describes_the_graph(self, classifier_path: Path) -> None:
        predictor = OnnxPredictor(classifier_path)
        info = predictor.info
        assert info.input_name == "input"
        assert info.n_features == 4
        assert info.is_classifier is True
        assert info.label_output is not None
        assert info.proba_output is not None

    def test_it_reports_the_providers_actually_in_use(
        self,
        classifier_path: Path,
    ) -> None:
        """Requested providers and active providers are not the same thing."""
        predictor = OnnxPredictor(classifier_path)
        assert predictor.info.providers
        assert "CPUExecutionProvider" in predictor.info.providers

    def test_it_defaults_to_a_single_intra_op_thread(
        self,
        classifier_path: Path,
    ) -> None:
        predictor = OnnxPredictor(classifier_path)
        assert predictor.info.intra_op_threads == DEFAULT_INTRA_OP_THREADS
        assert DEFAULT_INTRA_OP_THREADS == 1

    def test_threads_are_configurable(self, classifier_path: Path) -> None:
        predictor = OnnxPredictor(classifier_path, intra_op_threads=2)
        assert predictor.info.intra_op_threads == 2

    def test_a_missing_file_fails_clearly(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="model not found"):
            OnnxPredictor(tmp_path / "nope.onnx")

    def test_a_regressor_has_no_probability_output(
        self,
        regressor_path: Path,
    ) -> None:
        predictor = OnnxPredictor(regressor_path)
        assert predictor.info.is_classifier is False
        assert predictor.info.proba_output is None


class TestPrediction:
    def test_it_predicts_a_batch(self, classifier_path: Path) -> None:
        predictor = OnnxPredictor(classifier_path)
        result = predictor.predict([[0.1, 0.2, 0.3, 0.4], [1.0, 1.1, 1.2, 1.3]])
        assert result.n_rows == 2
        assert len(result.labels) == 2
        assert len(result.probabilities) == 2
        assert result.seconds > 0

    def test_probabilities_sum_to_about_one(self, classifier_path: Path) -> None:
        predictor = OnnxPredictor(classifier_path)
        result = predictor.predict([[0.1, 0.2, 0.3, 0.4]])
        assert abs(sum(result.probabilities[0]) - 1.0) < 1e-3

    def test_a_regressor_returns_values_without_probabilities(
        self,
        regressor_path: Path,
    ) -> None:
        predictor = OnnxPredictor(regressor_path)
        result = predictor.predict([[0.1, 0.2, 0.3, 0.4]])
        assert len(result.labels) == 1
        assert result.probabilities == []

    def test_a_flat_row_is_refused_with_a_hint(
        self,
        classifier_path: Path,
    ) -> None:
        predictor = OnnxPredictor(classifier_path)
        with pytest.raises(ValueError, match=r"\[\[\.\.\.\]\]"):
            predictor.predict([0.1, 0.2, 0.3, 0.4])

    def test_the_wrong_width_is_refused_before_the_runtime(
        self,
        classifier_path: Path,
    ) -> None:
        predictor = OnnxPredictor(classifier_path)
        with pytest.raises(ValueError, match="expects 4 features"):
            predictor.predict([[0.1, 0.2]])

    def test_it_accepts_a_numpy_array(self, classifier_path: Path) -> None:
        import numpy

        predictor = OnnxPredictor(classifier_path)
        result = predictor.predict(numpy.zeros((3, 4)))
        assert result.n_rows == 3


class TestReload:
    def test_it_swaps_the_model(
        self,
        classifier_path: Path,
        regressor_path: Path,
    ) -> None:
        predictor = OnnxPredictor(classifier_path)
        assert predictor.info.is_classifier is True
        predictor.reload(regressor_path)
        assert predictor.info.is_classifier is False
        assert predictor.path == regressor_path

    def test_a_missing_file_leaves_the_old_model_serving(
        self,
        classifier_path: Path,
        tmp_path: Path,
    ) -> None:
        predictor = OnnxPredictor(classifier_path)
        with pytest.raises(FileNotFoundError):
            predictor.reload(tmp_path / "ghost.onnx")
        assert predictor.predict([[0.1, 0.2, 0.3, 0.4]]).n_rows == 1

    def test_a_corrupt_file_leaves_the_old_model_serving(
        self,
        classifier_path: Path,
        tmp_path: Path,
    ) -> None:
        """A bad rollout must degrade to the previous version, not to nothing."""
        broken = tmp_path / "broken.onnx"
        broken.write_bytes(b"this is not a model")
        predictor = OnnxPredictor(classifier_path)
        with pytest.raises(Exception, match="Protobuf parsing failed"):
            predictor.reload(broken)
        assert predictor.predict([[0.1, 0.2, 0.3, 0.4]]).n_rows == 1
        assert predictor.path == classifier_path


def _double_input_model(path: Path) -> Path:
    """Write a graph that loads but refuses the float32 rows it will be fed.

    Its input is ``tensor(double)``, so the session builds fine and every
    float32 inference fails — the shape of a rollout that parses but cannot
    answer.

    Args:
        path (Path): Where to write the model.

    Returns:
        Path: The written file.
    """
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["variable"])],
        "double",
        [helper.make_tensor_value_info("input", TensorProto.DOUBLE, ["batch", 4])],
        [helper.make_tensor_value_info("variable", TensorProto.DOUBLE, ["batch", 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


class _SwapOnEnter:
    """A lock that swaps the predictor's model the moment it is taken.

    Reproduces a :meth:`OnnxPredictor.reload` landing between the width
    check and the session read, deterministically.

    Attributes:
        target (OnnxPredictor): The predictor being raced.
        replacement (OnnxPredictor): Whose session and info get swapped in.
    """

    def __init__(self, target: OnnxPredictor, replacement: OnnxPredictor) -> None:
        """Store both predictors.

        Args:
            target (OnnxPredictor): The predictor being raced.
            replacement (OnnxPredictor): The model swapped in.
        """
        self.target = target
        self.replacement = replacement
        self._swapped = False

    def __enter__(self) -> None:
        """Swap the target's model once, as a concurrent reload would."""
        if not self._swapped:
            self._swapped = True
            self.target._session = self.replacement._session
            self.target._info = self.replacement._info

    def __exit__(self, *exc: object) -> None:
        """Release nothing.

        Args:
            *exc (object): The exception triple, ignored.
        """


class TestReloadConsistency:
    def test_a_reload_mid_call_is_a_width_error_not_a_runtime_error(
        self,
        classifier_path: Path,
        tmp_path: Path,
    ) -> None:
        """The width was checked against one model and run against another."""
        from sklearn.linear_model import LinearRegression

        narrow_features = [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]]
        narrow = LinearRegression().fit(narrow_features, [0.0, 1.0])
        export = export_sklearn_to_onnx(
            narrow,
            narrow_features,
            tmp_path / "narrow.onnx",
        )
        predictor = OnnxPredictor(classifier_path)
        predictor._lock = _SwapOnEnter(  # type: ignore[assignment]
            predictor,
            OnnxPredictor(export.path),
        )
        with pytest.raises(ValueError, match="expects 3 features"):
            predictor.predict([[0.1, 0.2, 0.3, 0.4]])

    def test_a_model_that_fails_warm_up_is_not_swapped_in(
        self,
        classifier_path: Path,
        tmp_path: Path,
    ) -> None:
        """Warm-up used to run after the swap and swallow the failure."""
        broken = _double_input_model(tmp_path / "double.onnx")
        predictor = OnnxPredictor(classifier_path)
        with pytest.raises(RuntimeError, match="warm-up"):
            predictor.reload(broken)
        assert predictor.path == classifier_path
        assert predictor.info.is_classifier is True
        assert predictor.predict([[0.1, 0.2, 0.3, 0.4]]).n_rows == 1

    def test_reload_without_warm_up_swaps_even_an_unrunnable_model(
        self,
        classifier_path: Path,
        tmp_path: Path,
    ) -> None:
        broken = _double_input_model(tmp_path / "double.onnx")
        predictor = OnnxPredictor(classifier_path)
        predictor.reload(broken, warmup=False)
        assert predictor.path == broken
