"""Take a scikit-learn model to something an edge device can run.

`skl2onnx` does the conversion; this module makes the decisions that
conversion leaves to you, and which are easy to get wrong in ways that
only show up in production:

* **float32, not float64.** scikit-learn trains and predicts in double
  precision. Edge runtimes want single. Converting is almost always right
  — half the memory, and the only precision most devices accelerate — but
  it *changes the numbers*, so it must be a stated choice and it must be
  verified, never assumed.
* **ZipMap off.** By default `skl2onnx` wraps a classifier's probabilities
  in a `ZipMap`, producing a **list of dictionaries** — one dict per row,
  keyed by class label. It is convenient in Python and terrible anywhere
  else: it allocates per row, many minimal runtimes do not implement the
  operator at all, and it blocks graph optimisation. Here it is off by
  default and the output is a plain tensor.
* **Verify, always.** :func:`verify_sklearn_onnx` runs both the estimator
  and the exported graph over real samples and compares. An export that
  silently disagrees with the model you trained is worse than one that
  fails to convert, because you ship it.

The rest of the edge path already exists in this package:
:func:`~tempest_modelops.optimize_onnx_graph`,
:func:`~tempest_modelops.quantize_onnx_dynamic` and
:func:`~tempest_modelops.export_onnx_to_ort`.
:func:`edge_bundle` chains all of it and reports what each stage cost.

`skl2onnx` needs the ``[sklearn]`` extra; the module imports
without it.
"""

from __future__ import annotations

import warnings
from itertools import takewhile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tempest_modelops._extras import install_hint
from tempest_modelops._sklearn_schemas import EdgeBundle as EdgeBundle
from tempest_modelops._sklearn_schemas import EdgeStage as EdgeStage
from tempest_modelops._sklearn_schemas import ExportVerification as ExportVerification
from tempest_modelops._sklearn_schemas import SklearnExport as SklearnExport
from tempest_modelops._sklearn_schemas import TensorDtypeEnum as TensorDtypeEnum

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tempest_modelops.protocols import SklearnEstimator, TabularInput

_EXTRA_HINT: str = (
    "Exporting scikit-learn models requires the optional "
    "[sklearn] extra. " + install_hint("tempest-modelops[sklearn]")
)

DEFAULT_OPSET: int = 15
"""Target ONNX opset.

Chosen low enough that older embedded ONNX Runtime builds can load the
graph, and high enough for the operators scikit-learn converters emit.
Raise it only when a converter needs something newer — a device running
last year's runtime cannot load a graph built for this year's opset, and
that failure appears at deployment, not at export.
"""


def _require_skl2onnx() -> Any:
    """Import ``skl2onnx`` or raise a helpful error.

    The message quotes the original failure: an installed skl2onnx that
    cannot import one of its own dependencies raises the same
    ``ImportError`` as a missing one, and the install command alone would
    send the reader to an extra that is already there.

    Returns:
        Any: The ``skl2onnx`` module.

    Raises:
        ImportError: When the ``[sklearn]`` extra is missing or skl2onnx
            fails to import.
    """
    try:
        import skl2onnx
    except ImportError as exc:
        raise ImportError(
            f"{_EXTRA_HINT} (importing skl2onnx failed with: {exc})",
        ) from exc
    return skl2onnx


def _require_numpy() -> Any:
    """Import ``numpy`` or raise a helpful error.

    Returns:
        Any: The ``numpy`` module.

    Raises:
        ImportError: When numpy is unavailable.
    """
    try:
        import numpy
    except ImportError as exc:
        raise ImportError(_EXTRA_HINT) from exc
    return numpy


def _as_array(samples: Any, dtype: TensorDtypeEnum) -> Any:
    """Coerce input samples to a 2-D numpy array of the export dtype.

    Args:
        samples (Any): A numpy array, a pandas DataFrame, or a nested
            sequence.
        dtype (TensorDtypeEnum): The target element type.

    Returns:
        Any: A 2-D ``numpy.ndarray``.

    Raises:
        ValueError: When the samples are not 2-D. A single row is a
            common mistake and reshaping it silently would hide a shape
            bug until inference.
    """
    numpy = _require_numpy()
    values = getattr(samples, "values", samples)
    array = numpy.asarray(values, dtype=dtype.value)
    if array.ndim != 2:
        raise ValueError(
            f"samples must be 2-D (n_samples, n_features); got shape {array.shape}",
        )
    return array


def export_sklearn_to_onnx(
    estimator: SklearnEstimator,
    samples: TabularInput,
    output_path: str | Path,
    *,
    dtype: TensorDtypeEnum = TensorDtypeEnum.FLOAT32,
    opset: int = DEFAULT_OPSET,
    zipmap: bool = False,
    input_name: str = "input",
    options: dict[Any, Any] | None = None,
) -> SklearnExport:
    """Convert a fitted estimator or ``Pipeline`` to ONNX.

    Example:

        >>> model = RandomForestClassifier().fit(X_train, y_train)
        >>> export = export_sklearn_to_onnx(model, X_train[:10], "model.onnx")
        >>> export.n_features, export.zipmap
        (4, False)

    ``samples`` are only used to derive the input shape and type — a
    handful of rows is enough — but they must have the same number of
    features the model was fitted on.

    Args:
        estimator (SklearnEstimator): A **fitted** scikit-learn estimator or
            ``Pipeline``.
        samples (TabularInput): Representative input rows (array, DataFrame or
            nested sequence).
        output_path (str | Path): Where to write the ``.onnx`` file.
        dtype (TensorDtypeEnum): Input element type. ``FLOAT32`` by default —
            see the module docstring for why, and verify afterwards.
        opset (int): Target ONNX opset. See :data:`DEFAULT_OPSET`.
        zipmap (bool): Keep scikit-learn's ZipMap output wrapper. ``False``
            by default: it emits a dictionary per row, which many minimal
            runtimes cannot execute and which blocks optimisation. Turn it
            on only if a downstream consumer genuinely wants the mapping.
        input_name (str): Name for the graph input.
        options (dict[Any, Any] | None): Extra `skl2onnx` options, merged
            over the ones derived here.

    Returns:
        SklearnExport: Where it landed and what shape it expects.

    Raises:
        ImportError: When the ``[sklearn]`` extra is missing.
        ValueError: When ``samples`` is not 2-D, or the estimator is not
            fitted.
    """
    skl2onnx = _require_skl2onnx()
    from skl2onnx.common.data_types import DoubleTensorType, FloatTensorType

    array = _as_array(samples, dtype)
    n_features = int(array.shape[1])

    tensor_type = (
        FloatTensorType if dtype == TensorDtypeEnum.FLOAT32 else DoubleTensorType
    )
    initial_types = [(input_name, tensor_type([None, n_features]))]

    merged: dict[Any, Any] = {}
    if not zipmap and _is_classifier(estimator):
        merged[id(estimator)] = {"zipmap": False}
    if options:
        merged.update(options)

    try:
        model = skl2onnx.to_onnx(
            estimator,
            initial_types=initial_types,
            target_opset=opset,
            options=merged or None,
        )
    except Exception as exc:
        raise ValueError(
            f"could not convert {type(estimator).__name__}: {exc}"
        ) from exc

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model.SerializeToString())

    return SklearnExport(
        path=str(path),
        size_bytes=path.stat().st_size,
        opset=opset,
        dtype=dtype,
        input_name=input_name,
        n_features=n_features,
        zipmap=zipmap,
        estimator=type(estimator).__name__,
        warnings=_converter_warnings(estimator),
    )


_TREE_ENSEMBLES: frozenset[str] = frozenset(
    {
        "RandomForestClassifier",
        "ExtraTreesClassifier",
        "GradientBoostingClassifier",
        "HistGradientBoostingClassifier",
        "DecisionTreeClassifier",
        "BaggingClassifier",
    },
)
"""Classifiers that convert to ``TreeEnsembleClassifier``.

Named rather than detected by base class, because the check runs on the
final step of a pipeline where importing every sklearn module to test
``issubclass`` would cost more than the list is worth.
"""


BINARY_TREE_FIXED_IN_ONNXRUNTIME: tuple[int, int] = (1, 28)
"""First ``onnxruntime`` release that evaluates a binary tree ensemble right.

Measured against the released wheels with every other package held fixed
(``skl2onnx`` 1.20.0, scikit-learn 1.9.0, ``onnx`` 1.22.0): on
``onnxruntime`` 1.27.0 the probability output of a binary
``RandomForestClassifier`` comes back as ``[-1, 1]`` / ``[-0, 0]`` — a
decision score — for a maximum absolute error of ``1.0`` against
``predict_proba``; on 1.28.0 the same graph yields the correct
probabilities, error ``9.5e-08``.

That comparison also **relocates the defect**. It was previously recorded
here as a ``skl2onnx`` conversion bug; since the converter, scikit-learn
and ``onnx`` were byte-identical across the two runs, the graph was
always right and the fault was in ``onnxruntime``'s ``ai.onnx.ml``
TreeEnsemble evaluation. This package's declared floor is
``onnxruntime>=1.29.0``, above this one, so a normal install cannot hit
it; the runtime is still checked at call time, because a floor only binds
the resolver and an environment assembled around it would otherwise fail
silently.
"""


def _onnxruntime_version() -> tuple[int, int] | None:
    """Return the installed ``onnxruntime`` major/minor, or ``None``.

    Returns:
        tuple[int, int] | None: The version pair, or ``None`` when
        ``onnxruntime`` is not installed — in which case the caller
        cannot know which behavior applies and warns, the safe direction.
    """
    try:
        import onnxruntime
    except ImportError:
        return None

    parts: list[int] = []
    for chunk in onnxruntime.__version__.split(".")[:2]:
        digits = "".join(takewhile(str.isdigit, chunk))
        parts.append(int(digits) if digits else 0)
    pair = [*parts, 0, 0][:2]
    return (pair[0], pair[1])


def _converter_warnings(estimator: Any) -> list[str]:
    """Return known export problems for this estimator on this install.

    Currently one, and it is severe enough to be worth naming: a
    **binary** tree-ensemble classifier exported to ONNX returns a
    decision score in ``[-1, 1]`` where a probability in ``[0, 1]`` is
    expected, and the predicted labels can disagree with the estimator on
    a significant fraction of rows. Multi-class tree ensembles and linear
    models are unaffected.

    The fault is in ``onnxruntime`` rather than in the converter, and it
    is fixed from :data:`BINARY_TREE_FIXED_IN_ONNXRUNTIME` onwards — so
    the warning is raised only for an install that will actually hit it.
    Keeping it version-gated matters in both directions: warning on a
    fixed runtime trains people to ignore the warning, and staying silent
    on an affected one ships a wrong answer.

    Args:
        estimator (Any): The fitted estimator or pipeline.

    Returns:
        list[str]: Warnings, empty when none apply.
    """
    final = estimator
    steps = getattr(estimator, "steps", None)
    if steps:
        final = steps[-1][1]
    if type(final).__name__ not in _TREE_ENSEMBLES:
        return []
    classes = getattr(final, "classes_", None)
    if classes is None or len(classes) != 2:
        return []
    version = _onnxruntime_version()
    if version is not None and version >= BINARY_TREE_FIXED_IN_ONNXRUNTIME:
        return []
    return [
        "binary tree-ensemble classifiers evaluate incorrectly on "
        "onnxruntime < 1.28: the probability output is a decision score in "
        "[-1, 1] and predicted labels can disagree with the estimator. "
        "Upgrade onnxruntime, verify this export before shipping, or "
        "consider a linear model or a multi-class formulation."
    ]


def _is_classifier(estimator: Any) -> bool:
    """Return whether ``estimator`` predicts classes.

    Checks the final step of a ``Pipeline``, since that is what decides
    the output shape.

    Args:
        estimator (Any): The estimator or pipeline.

    Returns:
        bool: Whether it exposes ``predict_proba`` or ``classes_``.
    """
    final = estimator
    steps = getattr(estimator, "steps", None)
    if steps:
        final = steps[-1][1]
    return hasattr(final, "predict_proba") or hasattr(final, "classes_")


def verify_sklearn_onnx(
    estimator: SklearnEstimator,
    onnx_path: str | Path,
    samples: TabularInput,
    *,
    dtype: TensorDtypeEnum = TensorDtypeEnum.FLOAT32,
    tolerance: float = 1e-4,
    providers: Sequence[str] | None = None,
) -> ExportVerification:
    """Check the exported graph still predicts what the estimator does.

    Example:

        >>> check = verify_sklearn_onnx(model, "model.onnx", X_test[:200])
        >>> check.passed, check.label_agreement
        (True, 1.0)

    For a classifier, **label agreement is the headline**: a probability
    that drifts by 1e-6 is fine, a sample that flips class is not, and
    averaging the two into one number would hide the second behind the
    first. For a regressor the largest difference is what matters.

    **The estimator answers for ``samples`` as you pass them; only the
    graph receives them converted to ``dtype``.** So the check includes what
    the conversion to float32 costs, which is what a caller of the graph
    gets. Near 1.76e9, a Unix timestamp, float32 moves in steps of 128:
    a model that reads minutes from such a column loses them, and this
    reports it. When that rounding alone is enough to fail the check,
    :attr:`ExportVerification.detail` says so and what to change.

    Run this on held-out data, not on the rows you exported with. The
    export samples only shaped the graph; they are not a test set.

    Args:
        estimator (SklearnEstimator): The original fitted estimator.
        onnx_path (str | Path): The exported graph.
        samples (TabularInput): Rows to compare on. The estimator receives
            them unchanged, a DataFrame included.
        dtype (TensorDtypeEnum): The dtype the graph was exported with.
        tolerance (float): Largest accepted difference, for a regressor's
            values and a classifier's probabilities. Absolute up to an
            expected value of 1 and relative above it: a row passes when
            ``abs(difference) <= tolerance * max(1, abs(expected))``. A
            class that changes is refused whatever the tolerance.
        providers (Sequence[str] | None): ONNX Runtime execution
            providers. ``None`` lets the runtime choose — verify on the
            provider you will deploy on, since a GPU kernel and a CPU
            kernel can disagree in the last digits.

    Returns:
        ExportVerification: Whether it passed and by how much it differed.

    Raises:
        ImportError: When onnxruntime is unavailable.
        ValueError: When the samples are not 2-D.
    """
    numpy = _require_numpy()
    from tempest_modelops.static import _require_onnxruntime

    onnxruntime = _require_onnxruntime()
    array = _as_array(samples, dtype)

    session = onnxruntime.InferenceSession(
        str(onnx_path),
        providers=list(providers) if providers else None,
    )
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: array})

    check = _compare_outputs(estimator, samples, outputs, tolerance, numpy)
    if not check.passed and dtype == TensorDtypeEnum.FLOAT32:
        cause = _rounding_cause(estimator, samples, array, tolerance, numpy)
        if cause:
            check.detail = f"{check.detail}. {cause}"
    return check


def _compare_outputs(
    estimator: SklearnEstimator,
    rows: Any,
    outputs: Sequence[Any],
    tolerance: float,
    numpy: Any,
) -> ExportVerification:
    """Compare a set of answers with the estimator's own for ``rows``.

    Args:
        estimator (SklearnEstimator): The fitted estimator.
        rows (Any): What the estimator receives.
        outputs (Sequence[Any]): The answers to judge, in the order the
            graph returns them: labels or values, then probabilities.
        tolerance (float): Accepted difference; see
            :func:`verify_sklearn_onnx`.
        numpy (Any): The numpy module.

    Returns:
        ExportVerification: The result, with the numbers in ``detail``.
    """
    if not _is_classifier(estimator):
        answers = numpy.asarray(estimator.predict(rows))
        expected = answers.reshape(-1)
        actual = numpy.asarray(outputs[0]).reshape(-1)
        difference = numpy.abs(expected - actual)
        relative = difference / numpy.maximum(1.0, numpy.abs(expected))
        max_diff = float(numpy.max(difference))
        worst = float(numpy.max(relative))
        return ExportVerification(
            passed=worst <= tolerance,
            n_samples=len(answers),
            max_abs_diff=max_diff,
            detail=(
                f"largest difference {max_diff:.3e}; relative to "
                f"max(1, |expected|) it is at most {worst:.3e}, against "
                f"tolerance {tolerance:.3e}"
            ),
        )

    expected_labels = numpy.asarray(estimator.predict(rows))
    actual_labels = numpy.asarray(outputs[0]).reshape(-1)
    n_samples = len(expected_labels)
    mismatched = int(numpy.sum(expected_labels != actual_labels))

    proba_diff: float | None = None
    predict_proba = getattr(estimator, "predict_proba", None)
    if len(outputs) > 1 and callable(predict_proba):
        actual_proba = _as_proba_array(outputs[1], numpy)
        if actual_proba is not None:
            expected_proba = numpy.asarray(predict_proba(rows))
            if expected_proba.shape == actual_proba.shape:
                proba_diff = float(
                    numpy.max(numpy.abs(expected_proba - actual_proba)),
                )

    close = proba_diff is None or proba_diff <= tolerance
    detail = (
        f"{mismatched} of {n_samples} samples changed class"
        if mismatched
        else "every sample kept its predicted class"
    )
    if not close:
        detail += (
            f", and a probability moved by {proba_diff:.3e} against "
            f"tolerance {tolerance:.3e}"
        )
    return ExportVerification(
        passed=mismatched == 0 and close,
        n_samples=n_samples,
        max_abs_diff=proba_diff,
        label_agreement=1.0 - (mismatched / n_samples),
        mismatched=mismatched,
        detail=detail,
    )


def _rounding_cause(
    estimator: SklearnEstimator,
    samples: Any,
    array: Any,
    tolerance: float,
    numpy: Any,
) -> str:
    """Explain a refusal that rounding the rows to float32 is enough to cause.

    Leaves the graph out: compares the estimator with itself, once on the
    caller's rows and once on the rounded ones. When its own answers leave
    the tolerance, any float32 graph would be refused on these rows, so the
    reader has to change what the model is fitted on, not the export.

    What it recommends was measured on 19 kinds of estimator over a column
    of Unix timestamps (scikit-learn 1.10.0, onnxruntime 1.32.0).
    Standardizing, converting and only then fitting left none refused for
    rounding. Shifting alone left ``HistGradientBoosting`` refused: it puts
    splits on training values, and a value on a split can change side when
    it rounds. A float64 graph passed for every model without trees, and
    did not load for most tree ensembles.

    Args:
        estimator (SklearnEstimator): The fitted estimator.
        samples (Any): The rows as the caller passed them.
        array (Any): The same rows, as the graph received them.
        tolerance (float): Accepted difference.
        numpy (Any): The numpy module.

    Returns:
        str: The cause and what to do. Empty when the estimator answers the
        same for the rounded rows, and when it refuses them, which happens
        to a value float32 turns into infinity.
    """
    predict_proba = getattr(estimator, "predict_proba", None)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            answers = [estimator.predict(array)]
            if callable(predict_proba):
                answers.append(predict_proba(array))
            own = _compare_outputs(estimator, samples, answers, tolerance, numpy)
    except ValueError:
        return ""
    if own.passed:
        return ""

    original = numpy.asarray(getattr(samples, "values", samples), dtype="float64")
    moved = numpy.nan_to_num(numpy.abs(original - array)).max(axis=0)
    index = int(moved.argmax())
    columns = getattr(samples, "columns", None)
    column = index if columns is None else repr(columns[index])
    name = type(estimator).__name__
    return (
        f"Rounding these rows to float32, the input the graph reads, is enough "
        f"to move the answers of {name} itself past the tolerance; column "
        f"{column} moves the most, by up to {moved[index]:.3g}. Fit it on rows "
        f"already converted to float32, and standardize or shift a column of "
        f"large values before that, outside the exported pipeline. A model "
        f"without trees can be exported with dtype=TensorDtypeEnum.FLOAT64 "
        f"instead"
    )


def uses_ml_domain(onnx_path: str | Path) -> bool:
    """Return whether the graph uses ``ai.onnx.ml`` operators.

    Most scikit-learn estimators convert to that domain —
    ``TreeEnsembleClassifier`` for forests and boosting,
    ``LinearClassifier`` for logistic regression, ``SVMClassifier``, and
    the scalers. Those operators hold their parameters as node attributes
    rather than as weight tensors, so **integer quantisation does not
    apply to them**: there is no matrix to requantise, and the ONNX
    Runtime quantiser refuses with ``Failed to find proper ai.onnx
    domain``.

    Knowing this up front turns a confusing failure into a skipped stage
    with a reason.

    Args:
        onnx_path (str | Path): The graph to inspect.

    Returns:
        bool: Whether any ``ai.onnx.ml`` operator is present. ``False``
        when onnx is unavailable, since guessing would be worse than
        letting the quantiser speak for itself.
    """
    try:
        import onnx
    except ImportError:
        return False
    try:
        model = onnx.load(str(onnx_path))
    except Exception:
        return False
    return any(opset.domain == "ai.onnx.ml" for opset in model.opset_import)


def _as_proba_array(raw: Any, numpy: Any) -> Any:
    """Normalise a probability output to a 2-D array, or ``None``.

    With ZipMap on, the second output is a list of dictionaries rather
    than a tensor. Converting it back is possible but the ordering is not
    guaranteed, so this returns ``None`` and the caller reports label
    agreement alone rather than comparing something it cannot align.

    Args:
        raw (Any): The runtime's second output.
        numpy (Any): The numpy module.

    Returns:
        Any: A 2-D array, or ``None`` when the shape is a ZipMap.
    """
    if isinstance(raw, list) and raw and isinstance(raw[0], dict):
        return None
    array = numpy.asarray(raw)
    return array if array.ndim == 2 else None


def edge_bundle(
    estimator: SklearnEstimator,
    samples: TabularInput,
    output_dir: str | Path,
    *,
    name: str = "model",
    dtype: TensorDtypeEnum = TensorDtypeEnum.FLOAT32,
    opset: int = DEFAULT_OPSET,
    verify_samples: TabularInput | None = None,
    tolerance: float = 1e-4,
    optimize: bool = True,
    quantize: bool = True,
    to_ort: bool = True,
    target_platform: str | None = None,
) -> EdgeBundle:
    """Take a fitted estimator to a deployable edge artifact, in one call.

    Runs export → verify → optimise → int8 quantise → ``.ort``, reporting
    the size after each stage so you can see what actually paid off.

    Example:

        >>> bundle = edge_bundle(model, X_train[:50], "dist/",
        ...                      verify_samples=X_test[:500])
        >>> bundle.deployable, round(bundle.size_reduction, 2)
        ('dist/model.ort', 0.28)

    **Verification runs before the lossy stages**, against the plain
    export. Quantisation changes the numbers by design, so a check that
    ran after it could not tell a conversion bug from expected int8 drift
    — and the conversion bug is the one you need to catch.

    **Expect most stages to be skipped or useless here, and that is the
    honest result.** Classic scikit-learn models convert to
    ``ai.onnx.ml`` operators whose parameters live in node attributes, so
    integer quantisation does not apply to them at all; and because these
    graphs are kilobytes rather than megabytes, the optimiser and the
    ``.ort`` conversion often *add* more metadata than they remove. The
    deployable is therefore the **smallest** artifact produced, not the
    last one — see :func:`_smallest_artifact`.

    Where the edge win actually comes from for scikit-learn: the model is
    already tiny, so what you gain is dropping Python, NumPy and
    scikit-learn from the device and linking a minimal ONNX Runtime
    build instead. On **GPU edge**, keep the ``.onnx`` and pick a provider
    at load time (``CUDAExecutionProvider``,
    ``TensorrtExecutionProvider``). Either way, measure with
    :func:`~tempest_modelops.benchmark_onnx` rather than
    assuming a stage helped.

    Args:
        estimator (SklearnEstimator): A fitted estimator or ``Pipeline``.
        samples (TabularInput): Rows used to shape the graph.
        output_dir (str | Path): Where the artifacts go.
        name (str): Base filename.
        dtype (TensorDtypeEnum): Input element type.
        opset (int): Target opset.
        verify_samples (TabularInput | None): Held-out rows to verify against.
            ``None`` skips verification, which is only sensible in a throwaway
            experiment.
        tolerance (float): Largest accepted difference in the verification,
            for a regressor's values and a classifier's probabilities.
            Absolute up to an expected value of 1 and relative above it: a
            row passes when
            ``abs(difference) <= tolerance * max(1, abs(expected))``.
        optimize (bool): Run the graph optimiser.
        quantize (bool): Produce an int8 dynamic-quantised graph.
        to_ort (bool): Convert to the ``.ort`` runtime format.
        target_platform (str | None): ``"arm"`` or ``"amd64"`` for the
            ``.ort`` conversion.

    Returns:
        EdgeBundle: Every stage, the verification, and which artifact to
        ship.

    Raises:
        ImportError: When a required extra is missing.
        ValueError: When conversion fails or the samples are malformed.
    """
    from tempest_modelops.export import (
        export_onnx_to_ort,
        optimize_onnx_graph,
    )
    from tempest_modelops.quantize import quantize_onnx_dynamic

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    export = export_sklearn_to_onnx(
        estimator,
        samples,
        directory / f"{name}.onnx",
        dtype=dtype,
        opset=opset,
    )
    stages = [
        EdgeStage(
            name="export",
            path=export.path,
            size_bytes=export.size_bytes,
            note=f"{export.estimator}, {export.n_features} features",
        ),
    ]

    verification: ExportVerification | None = None
    if verify_samples is not None:
        verification = verify_sklearn_onnx(
            estimator,
            export.path,
            verify_samples,
            dtype=dtype,
            tolerance=tolerance,
        )

    current = Path(export.path)

    if optimize:
        optimized = directory / f"{name}.opt.onnx"
        try:
            optimize_onnx_graph(current, optimized)
            stages.append(
                EdgeStage(
                    name="optimize",
                    path=str(optimized),
                    size_bytes=optimized.stat().st_size,
                ),
            )
            current = optimized
        except Exception as exc:
            stages.append(
                EdgeStage(name="optimize", skipped=True, note=str(exc)),
            )

    if quantize:
        if uses_ml_domain(export.path):
            stages.append(
                EdgeStage(
                    name="quantize",
                    skipped=True,
                    note=(
                        "graph uses ai.onnx.ml operators (trees, linear "
                        "models, scalers): their parameters are node "
                        "attributes, not weight tensors, so integer "
                        "quantisation does not apply"
                    ),
                ),
            )
        else:
            quantized = directory / f"{name}.int8.onnx"
            try:
                quantize_onnx_dynamic(current, quantized)
                stages.append(
                    EdgeStage(
                        name="quantize",
                        path=str(quantized),
                        size_bytes=quantized.stat().st_size,
                        note="int8 dynamic; verify on device before shipping",
                    ),
                )
                current = quantized
            except Exception as exc:
                stages.append(
                    EdgeStage(name="quantize", skipped=True, note=str(exc)),
                )

    if to_ort:
        try:
            results = export_onnx_to_ort(
                current,
                directory,
                target_platform=target_platform,
            )
            if results:
                produced = Path(results[0].output_path)
                stages.append(
                    EdgeStage(
                        name="ort",
                        path=str(produced),
                        size_bytes=produced.stat().st_size if produced.exists() else 0,
                        note="minimal-runtime format",
                    ),
                )
        except Exception as exc:
            stages.append(EdgeStage(name="ort", skipped=True, note=str(exc)))

    smallest = _smallest_artifact(stages, export)
    return EdgeBundle(
        export=export,
        verification=verification,
        stages=stages,
        deployable=smallest[0],
        size_reduction=(smallest[1] / export.size_bytes if export.size_bytes else 1.0),
    )


def _smallest_artifact(
    stages: list[EdgeStage],
    export: SklearnExport,
) -> tuple[str, int]:
    """Return the smallest artifact any stage produced.

    The last stage is **not** automatically the one to ship. For
    scikit-learn models the optimiser and the ``.ort`` conversion
    routinely produce a *larger* file than the plain export — these models
    are kilobytes, and the metadata those stages add outweighs what they
    save. Picking the last artifact would hand back something bigger than
    what it started from and call it optimised.

    Args:
        stages (list[EdgeStage]): The completed stages.
        export (SklearnExport): The initial export, used as the floor.

    Returns:
        tuple[str, int]: Path and size of the smallest artifact.
    """
    best_path = export.path
    best_size = export.size_bytes
    for stage in stages:
        if stage.skipped or not stage.path or not stage.size_bytes:
            continue
        if stage.size_bytes < best_size:
            best_path = stage.path
            best_size = stage.size_bytes
    return best_path, best_size


__all__: list[str] = [
    "BINARY_TREE_FIXED_IN_ONNXRUNTIME",
    "DEFAULT_OPSET",
    "EdgeBundle",
    "EdgeStage",
    "ExportVerification",
    "SklearnExport",
    "TensorDtypeEnum",
    "edge_bundle",
    "export_sklearn_to_onnx",
    "verify_sklearn_onnx",
]
