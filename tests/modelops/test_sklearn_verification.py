"""What ``verify_sklearn_onnx`` compares, and how much difference it accepts.

The estimator has to answer for the rows the caller holds, not for the rows
the graph receives. Rounding both sides first hides the one loss an export to
float32 can add, and the report says 100% agreement for a graph that is right
half of the time.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pytest

from tempest_modelops.serving import OnnxPredictor
from tempest_modelops.sklearn import (
    TensorDtypeEnum,
    export_sklearn_to_onnx,
    verify_sklearn_onnx,
)

numpy = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
pytest.importorskip("skl2onnx")
pytest.importorskip("onnxruntime")


@pytest.fixture
def timestamped() -> tuple[Any, Any]:
    """Return one hour of Unix timestamps labelled by the parity of the minute.

    Near 1.76e9 a float32 moves in steps of 128, so a minute and the next one
    become the same number.
    """
    generator = numpy.random.default_rng(0)
    seconds = 1_760_000_000 + generator.uniform(0, 3600, 2000)
    noise = generator.normal(size=2000)
    parity = ((seconds // 60) % 2).astype(int)
    return numpy.column_stack([seconds, noise]), parity


@pytest.fixture
def boosted(timestamped: tuple[Any, Any]) -> Any:
    """Return gradient boosting fitted on the timestamps as they are."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    features, target = timestamped
    return HistGradientBoostingClassifier(random_state=0).fit(features, target)


class TestInputRounding:
    def test_the_reported_agreement_is_what_the_caller_gets(
        self,
        boosted: Any,
        timestamped: tuple[Any, Any],
        tmp_path: Path,
    ) -> None:
        """Served answers, against the estimator on the same rows."""
        features, _target = timestamped
        export = export_sklearn_to_onnx(boosted, features[:10], tmp_path / "m.onnx")
        served = numpy.asarray(OnnxPredictor(export.path).predict(features).labels)
        real = float((served == boosted.predict(features)).mean())

        check = verify_sklearn_onnx(boosted, export.path, features)

        assert real < 0.6
        assert check.label_agreement == pytest.approx(real)
        assert check.passed is False

    def test_the_refusal_names_the_cause_and_the_column(
        self,
        boosted: Any,
        timestamped: tuple[Any, Any],
        tmp_path: Path,
    ) -> None:
        features, _target = timestamped
        export = export_sklearn_to_onnx(boosted, features[:10], tmp_path / "m.onnx")

        detail = verify_sklearn_onnx(boosted, export.path, features).detail

        assert "samples changed class" in detail
        assert "float32" in detail
        assert "column 0" in detail

    def test_a_dataframe_column_is_named(
        self,
        timestamped: tuple[Any, Any],
        tmp_path: Path,
    ) -> None:
        """And the estimator receives the frame, so no name warning appears."""
        pandas = pytest.importorskip("pandas")
        from sklearn.ensemble import HistGradientBoostingClassifier

        features, target = timestamped
        frame = pandas.DataFrame(features, columns=["opened_at", "noise"])
        model = HistGradientBoostingClassifier(random_state=0).fit(frame, target)
        export = export_sklearn_to_onnx(model, frame.head(10), tmp_path / "m.onnx")

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check = verify_sklearn_onnx(model, export.path, frame)

        assert check.passed is False
        assert "column 'opened_at'" in check.detail

    def test_a_graph_of_another_model_does_not_blame_the_rounding(
        self,
        tmp_path: Path,
    ) -> None:
        """Iris has one decimal: float32 changes none of its answers."""
        from sklearn.datasets import load_iris
        from sklearn.linear_model import LogisticRegression

        features, target = load_iris(return_X_y=True)
        model = LogisticRegression(max_iter=1000).fit(features, target)
        other = LogisticRegression(max_iter=1000).fit(features, 2 - target)
        export = export_sklearn_to_onnx(other, features[:10], tmp_path / "m.onnx")

        check = verify_sklearn_onnx(model, export.path, features)

        assert check.passed is False
        assert "float32" not in check.detail

    def test_a_value_float32_cannot_hold_is_refused_not_a_crash(
        self,
        tmp_path: Path,
    ) -> None:
        """The estimator refuses the infinity the cast produces."""
        from sklearn.linear_model import LinearRegression

        features = numpy.array([[0.0, 1.0], [1.0, 2.0], [1e300, 3.0]])
        model = LinearRegression().fit(features[:2], [0.0, 1.0])
        export = export_sklearn_to_onnx(model, features[:2], tmp_path / "m.onnx")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            check = verify_sklearn_onnx(model, export.path, features)

        assert check.passed is False


class TestRemedies:
    """What the refusal tells the reader to do has to work."""

    def test_rows_standardized_and_cast_before_the_fit_pass(
        self,
        timestamped: tuple[Any, Any],
        tmp_path: Path,
    ) -> None:
        from sklearn.ensemble import HistGradientBoostingClassifier

        features, target = timestamped
        ready = (features - features.mean(axis=0)) / features.std(axis=0)
        ready = ready.astype("float32")
        model = HistGradientBoostingClassifier(random_state=0).fit(ready, target)
        export = export_sklearn_to_onnx(model, ready[:10], tmp_path / "m.onnx")

        check = verify_sklearn_onnx(model, export.path, ready)

        assert check.passed is True, check.detail
        assert model.score(ready, target) > 0.9

    def test_a_float64_graph_passes_for_a_model_without_trees(
        self,
        timestamped: tuple[Any, Any],
        tmp_path: Path,
    ) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        features, target = timestamped
        model = make_pipeline(StandardScaler(), LogisticRegression())
        model.fit(features, target)
        passed: dict[str, bool] = {}
        for dtype in TensorDtypeEnum:
            export = export_sklearn_to_onnx(
                model,
                features[:10],
                tmp_path / f"{dtype}.onnx",
                dtype=dtype,
            )
            check = verify_sklearn_onnx(model, export.path, features, dtype=dtype)
            passed[str(dtype)] = check.passed

        assert passed == {"float32": False, "float64": True}


class Offset:
    """A regressor that answers a known distance away from the graph.

    Attributes:
        model (Any): The estimator the graph was exported from.
        distance (Any): Added to each answer.
    """

    def __init__(self, model: Any, distance: Any) -> None:
        self.model: Any = model
        self.distance: Any = distance

    def predict(self, rows: Any) -> Any:
        """Return the model's answers moved by :attr:`distance`."""
        return self.model.predict(rows) + self.distance


class TestTolerance:
    @pytest.fixture
    def identity(self, tmp_path: Path) -> tuple[Any, str]:
        """Return a one-feature regressor that answers its input, exported."""
        from sklearn.linear_model import LinearRegression

        rows = numpy.array([[0.0], [1.0], [2.0]])
        model = LinearRegression().fit(rows, rows[:, 0])
        export = export_sklearn_to_onnx(model, rows, tmp_path / "identity.onnx")
        return model, export.path

    @pytest.mark.parametrize(
        ("value", "distance", "accepted"),
        [
            (0.5, 0.5e-4, True),
            (0.5, 2e-4, False),
            (100_000.0, 5.0, True),
            (100_000.0, 20.0, False),
        ],
    )
    def test_it_is_absolute_up_to_one_and_relative_above(
        self,
        identity: tuple[Any, str],
        value: float,
        distance: float,
        accepted: bool,
    ) -> None:
        model, path = identity
        check = verify_sklearn_onnx(Offset(model, distance), path, [[value]])
        assert check.passed is accepted, check.detail
        assert check.max_abs_diff == pytest.approx(distance, rel=0.05)

    def test_each_row_is_judged_by_its_own_value(
        self,
        identity: tuple[Any, str],
    ) -> None:
        """A large answer elsewhere does not excuse a small one that is wrong."""
        model, path = identity
        shifted = Offset(model, numpy.array([0.0, 0.5]))
        check = verify_sklearn_onnx(shifted, path, [[1_000_000.0], [1.0]])
        assert check.passed is False

    def test_a_target_in_the_hundreds_of_thousands_passes(
        self,
        tmp_path: Path,
    ) -> None:
        from sklearn.datasets import load_diabetes
        from sklearn.linear_model import Ridge

        features, target = load_diabetes(return_X_y=True)
        model = Ridge().fit(features, target * 1000)
        export = export_sklearn_to_onnx(model, features[:10], tmp_path / "r.onnx")

        check = verify_sklearn_onnx(model, export.path, features)

        assert check.max_abs_diff is not None
        assert check.max_abs_diff > 1e-4
        assert check.passed is True, check.detail
        assert "relative" in check.detail

    def test_a_probability_only_refusal_says_so(self, tmp_path: Path) -> None:
        """No sample changed class, so counting classes explains nothing."""
        from sklearn.datasets import load_iris
        from sklearn.linear_model import LogisticRegression

        features, target = load_iris(return_X_y=True)
        model = LogisticRegression(max_iter=1000).fit(features, target)
        export = export_sklearn_to_onnx(model, features[:10], tmp_path / "m.onnx")

        check = verify_sklearn_onnx(model, export.path, features, tolerance=1e-12)

        assert check.passed is False
        assert check.mismatched == 0
        assert "probability" in check.detail
        assert "tolerance" in check.detail
