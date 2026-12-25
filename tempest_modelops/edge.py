"""From a fitted estimator to a directory two runtimes can consume.

:func:`~tempest_modelops.edge_bundle` answers "what does each
optimisation stage cost on my model". This module answers the question
after it: **what do I actually ship, and how does the thing running it know
what it got.**

A shipped model is never one file. A device needs the graph, the feature
order that produced it, the classes it can answer, and a drift baseline to
know whether the world still looks like training. A browser needs the same
plus the byte size to decide whether to download now. Without a manifest,
every one of those lives in a wiki page that goes stale, and the failure
mode is silent: a model served with two columns swapped answers confidently
and wrongly.

    from tempest_modelops import edge_pipeline, load_edge_package

    package = edge_pipeline(model, X_train, "dist/risk", labels=y_train)

    loaded = load_edge_package("dist/risk")
    loaded.predictor.predict([[5.1, 3.5, 1.4, 0.2]])

The same directory is served as static assets to
`tempest-react-sdk/tabular`, which reads the same `manifest.json`. That is
the point of pinning a `schema_version`: it is a cross-language contract,
not an internal convenience.

**The stages this pipeline runs are the ones that were measured to pay
off.** Graph optimisation and `.ort` conversion are not among them for
scikit-learn graphs — see :func:`edge_pipeline` for the numbers. Gzip is,
by a factor of ten.
"""

from __future__ import annotations

import gzip
import hashlib
import warnings
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_modelops._edge_schemas import (
    MANIFEST_SCHEMA_VERSION as MANIFEST_SCHEMA_VERSION,
)
from tempest_modelops._edge_schemas import ArtifactSource as ArtifactSource
from tempest_modelops._edge_schemas import EdgeManifest as EdgeManifest
from tempest_modelops._edge_schemas import EdgePackage as EdgePackage
from tempest_modelops._edge_schemas import LoadedEdgePackage as LoadedEdgePackage
from tempest_modelops._edge_schemas import ModelFile as ModelFile
from tempest_modelops._edge_schemas import ModelInput as ModelInput
from tempest_modelops._edge_schemas import ModelOutput as ModelOutput
from tempest_modelops._edge_schemas import RuntimeArtifact as RuntimeArtifact
from tempest_modelops._fs import replace_together
from tempest_modelops.compact import (
    COMPACT_SUFFIX,
    DEFAULT_TOLERANCE,
    _disagreement,
    _write_compact,
)
from tempest_modelops.monitoring import (
    DEFAULT_BINS,
    FeatureBaseline,
    PredictionMonitor,
    baseline_from_samples,
)
from tempest_modelops.serving import (
    DEFAULT_INTRA_OP_THREADS,
    OnnxPredictor,
)
from tempest_modelops.sklearn import (
    DEFAULT_OPSET,
    ExportVerification,
    TensorDtypeEnum,
    export_sklearn_to_onnx,
    verify_sklearn_onnx,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tempest_modelops.protocols import SklearnEstimator, TabularInput


MANIFEST_FILENAME: str = "manifest.json"
"""Fixed name, so a consumer needs only the directory URL."""

BASELINE_FILENAME: str = "baseline.json"
"""Fixed name, referenced from the manifest."""

_HASH_CHUNK_BYTES: int = 1 << 20
"""Read size when hashing, so a large forest does not land in memory at once."""

_VERSION_HASH_CHARS: int = 12
"""Characters of the content hash used as a default version.

Long enough to be unique in practice, short enough to read in a log. A
content-derived version means republishing identical bytes does not look
like a new model — which is what a device's "do I need to download this"
check needs.
"""


def _digest(path: Path) -> str:
    """Return the SHA-256 of a file, read in chunks.

    Args:
        path (Path): The file to hash.

    Returns:
        str: Hex digest.
    """
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def _class_labels(estimator: Any) -> list[str]:
    """Read an estimator's classes in score-column order.

    Args:
        estimator (Any): The fitted estimator, possibly a Pipeline.

    Returns:
        list[str]: Class labels, or an empty list for a regressor.
    """
    classes = getattr(estimator, "classes_", None)
    if classes is None:
        steps = getattr(estimator, "steps", None)
        if steps:
            classes = getattr(steps[-1][1], "classes_", None)
    if classes is None:
        return []
    return [str(value) for value in classes]


def _resolve_feature_names(
    samples: Any,
    feature_names: Sequence[str] | None,
    count: int,
) -> list[str]:
    """Decide the column order to record.

    Args:
        samples (Any): The training rows, possibly a DataFrame.
        feature_names (Sequence[str] | None): Explicit names.
        count (int): Features the graph expects.

    Returns:
        list[str]: Names, falling back to positional indices.
    """
    if feature_names is not None:
        return [str(name) for name in feature_names]
    columns = getattr(samples, "columns", None)
    if columns is not None:
        return [str(column) for column in columns]
    return [str(index) for index in range(count)]


def edge_pipeline(
    estimator: SklearnEstimator,
    samples: TabularInput,
    output_dir: str | Path,
    *,
    name: str = "model",
    version: str | None = None,
    labels: TabularInput | None = None,
    feature_names: Sequence[str] | None = None,
    verify_samples: TabularInput | Literal[False] | None = None,
    tolerance: float = 1e-4,
    baseline: bool = True,
    bins: int = DEFAULT_BINS,
    compress: bool = True,
    compact: bool = False,
    dtype: TensorDtypeEnum = TensorDtypeEnum.FLOAT32,
    opset: int = DEFAULT_OPSET,
    source: ArtifactSource | None = None,
) -> EdgePackage:
    """Turn a fitted estimator into a directory you ship as-is.

    Runs export → verify → drift baseline → manifest, writing a
    self-describing package that this package's :func:`load_edge_package` and
    `tempest-react-sdk/tabular` both consume.

    Example:

        >>> package = edge_pipeline(model, X_train, "dist/risk", labels=y_train)
        >>> package.manifest.version, package.manifest.verified
        ('a1b2c3d4e5f6', True)

    **What this deliberately does not run, and why.** Measured on random
    forests of 10 to 300 trees exported from scikit-learn:

    * *Graph optimisation* changed the file by 0.1 KB on every size. The
      `ai.onnx.ml` operators are single nodes; there is nothing to fuse.
    * *`.ort` conversion* more than doubled the file every time
      (381 KB to 878 KB; 12.1 MB to 27.0 MB). It is a runtime-loading
      format, not a compression one.
    * *int8 quantisation* does not apply at all — tree and linear
      parameters are node attributes, not tensors.
    * *gzip* took the same files to 10-13% of their size. That is the
      lever, and it costs nothing but a Content-Encoding header.

    Use :func:`~tempest_modelops.edge_bundle` when you want to
    see those stages measured on your own model rather than trusting the
    summary.

    **The folder changes at the end, or not at all.** Everything is built in
    a hidden folder inside ``output_dir`` and moved into place after the
    checks, the graph first and the manifest last. Any error leaves the
    package that was there as it was. Only a process killed between two of
    those renames leaves the new graph beside the old manifest, and
    :func:`load_edge_package` refuses that pair, because the digest does not
    match.

    **What actually controls size** is the estimator, before any of this:
    at 50 trees on 20 features, `max_depth=6` produced 257 KB at 0.881
    test accuracy while unlimited depth produced 1444 KB at 0.922 —
    5.6x the bytes for 4 points. Single-row latency was identical
    (0.0075 ms vs 0.0079 ms), because on these graphs latency is not what
    you are trading.

    Args:
        estimator (SklearnEstimator): The fitted estimator or Pipeline.
        samples (TabularInput): Training rows — used both to trace the export
            and to build the drift baseline. Pass the **training** set: a
            baseline built from production traffic describes the drifted
            population as normal.
        output_dir (str | Path): Directory to create and fill.
        name (str): Logical model name; also the model filename stem.
        version (str | None): Build version. Defaults to the start of the
            model's content hash, so republishing identical bytes does not
            look like a new version to a device. The converter writes its own
            version into the file, so updating ``skl2onnx`` changes the hash
            of the same model.
        labels (TabularInput | None): Training labels, recorded as the baseline
            output distribution. Without them, output drift cannot be measured.
        feature_names (Sequence[str] | None): Column order. Taken from a
            DataFrame when not given, positional indices otherwise.
        verify_samples (TabularInput | Literal[False] | None): Rows to check
            the export against the estimator's own predictions. Defaults to
            ``samples``.
        tolerance (float): Largest accepted difference in that check, for a
            regressor's values and a classifier's probabilities. Absolute up
            to an expected value of 1 and relative above it: a row passes
            when ``abs(difference) <= tolerance * max(1, abs(expected))``. It
            does not reach the compact form, which is checked against
            :data:`~tempest_modelops.compact.DEFAULT_TOLERANCE`.
        baseline (bool): Write the drift baseline.
        bins (int): Quantile bins per feature in the baseline.
        compress (bool): Also write a gzipped copy of the graph.
        compact (bool): Also write the runtime-free ``.tmc`` form, for a
            browser that would otherwise download a 25.6 MB WebAssembly
            runtime to answer with a 13 KB forest. Raises when the
            estimator has no compact representation, rather than quietly
            shipping only ONNX — a package that silently lacks the file the
            app expects fails at the worst moment.
        dtype (TensorDtypeEnum): Input element type. The manifest records
            it, and :func:`load_edge_package` converts the rows to it. A
            ``FLOAT64`` package answers in Python only: `tempest-react-sdk`
            0.104.2 builds a float32 tensor, which the graph refuses.
        opset (int): Target ONNX opset.
        source (ArtifactSource | None): Where the estimator came from,
            recorded in the manifest.
            :func:`~tempest_modelops.edge_pipeline_from_pickle` fills it.

    Returns:
        EdgePackage: Paths and the manifest.

    Raises:
        ValueError: When the export fails verification. Shipping a graph
            that does not reproduce the estimator is the one outcome this
            pipeline refuses to let pass quietly — pass
            ``verify_samples=False`` to skip the check of the graph
            deliberately; the compact form is still compared, against
            ``samples``. Also when ``feature_names`` does not hold one name
            per feature the graph expects, and when ``name`` is a path.
    """
    if Path(name).name != name:
        raise ValueError(
            f"name must be a file name, not a path: {name!r}. The manifest records "
            "the model by file name, inside the package folder.",
        )
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(
        prefix=".building-",
        dir=directory,
        ignore_cleanup_errors=True,
    ) as building:
        staging = Path(building)
        model_path = staging / f"{name}.onnx"
        written = [model_path]

        export = export_sklearn_to_onnx(
            estimator,
            samples,
            model_path,
            dtype=dtype,
            opset=opset,
        )
        if feature_names is not None and len(feature_names) != export.n_features:
            raise ValueError(
                f"{len(feature_names)} feature names for a model of "
                f"{export.n_features} features: the manifest would record a column "
                "order no reader can apply.",
            )

        verification: ExportVerification | None = None
        if verify_samples is not False:
            checked = samples if verify_samples is None else verify_samples
            verification = verify_sklearn_onnx(
                estimator,
                model_path,
                checked,
                dtype=dtype,
                tolerance=tolerance,
            )
            if not verification.passed:
                known = "".join(f" Known problem: {text}" for text in export.warnings)
                raise ValueError(
                    f"the exported graph does not reproduce "
                    f"{type(estimator).__name__}: {verification.detail}. Shipping it "
                    f"would serve wrong answers silently; tolerance= sets the "
                    f"numeric difference it accepts.{known}",
                )

        gzip_path = _compressed(model_path) if compress else None
        if gzip_path is not None:
            written.append(gzip_path)
        digest = _digest(model_path)
        runtimes = [
            RuntimeArtifact(
                kind="onnx",
                file=model_path.name,
                bytes=export.size_bytes,
                gzip_file=gzip_path.name if gzip_path else None,
                gzip_bytes=gzip_path.stat().st_size if gzip_path else None,
                sha256=digest,
            ),
        ]

        compact_path: Path | None = None
        if compact:
            compact_path = staging / f"{name}{COMPACT_SUFFIX}"
            written.append(compact_path)
            compacted = _write_compact(
                estimator,
                samples
                if verify_samples is None or verify_samples is False
                else verify_samples,
                compact_path,
                feature_names=feature_names,
            )
            if compacted.verified is False:
                raise ValueError(
                    f"{_disagreement(compacted, DEFAULT_TOLERANCE)} Nothing was "
                    "published; without compact=True the package ships the ONNX "
                    "form alone.",
                )
            compact_gzip = _compressed(compact_path) if compress else None
            if compact_gzip is not None:
                written.append(compact_gzip)
            runtimes.append(
                RuntimeArtifact(
                    kind="compact",
                    file=compact_path.name,
                    bytes=compact_path.stat().st_size,
                    gzip_file=compact_gzip.name if compact_gzip else None,
                    gzip_bytes=compact_gzip.stat().st_size if compact_gzip else None,
                    sha256=_digest(compact_path),
                ),
            )

        baseline_samples = 0
        if baseline:
            built = baseline_from_samples(
                samples,
                labels=labels,
                names=feature_names,
                bins=bins,
            )
            baseline_path = staging / BASELINE_FILENAME
            baseline_path.write_text(built.model_dump_json(indent=1), encoding="utf-8")
            written.append(baseline_path)
            baseline_samples = built.n_samples

        info = OnnxPredictor(model_path, warmup=False).info
        manifest = EdgeManifest(
            name=name,
            version=version or digest[:_VERSION_HASH_CHARS],
            created_at=datetime.now(UTC).isoformat(),
            sdk_version=_sdk_version(),
            estimator=export.estimator,
            model=ModelFile(
                file=model_path.name,
                sha256=digest,
                bytes=export.size_bytes,
                gzip_file=gzip_path.name if gzip_path else None,
                gzip_bytes=gzip_path.stat().st_size if gzip_path else None,
                opset=export.opset,
                dtype=str(export.dtype),
            ),
            input=ModelInput(
                name=export.input_name,
                features=export.n_features,
                feature_names=_resolve_feature_names(
                    samples,
                    feature_names,
                    export.n_features,
                ),
            ),
            output=ModelOutput(
                is_classifier=info.is_classifier,
                label_output=info.label_output or "label",
                probability_output=info.proba_output,
                classes=_class_labels(estimator),
            ),
            runtimes=runtimes,
            verified=None if verification is None else verification.passed,
            verification=verification,
            source=source,
            baseline_file=BASELINE_FILENAME if baseline else None,
            baseline_samples=baseline_samples,
        )
        manifest_path = staging / MANIFEST_FILENAME
        manifest_path.write_text(manifest.model_dump_json(indent=1), encoding="utf-8")
        written.append(manifest_path)

        replace_together(staging, directory, [path.name for path in written])

    return EdgePackage(
        directory=str(directory),
        manifest=manifest,
        model_path=str(directory / model_path.name),
        gzip_path=str(directory / gzip_path.name) if gzip_path else None,
        baseline_path=str(directory / BASELINE_FILENAME) if baseline else None,
        compact_path=str(directory / compact_path.name) if compact_path else None,
        manifest_path=str(directory / MANIFEST_FILENAME),
    )


def _compressed(path: Path) -> Path:
    """Write a gzipped copy of a file next to it.

    Args:
        path (Path): The file to compress.

    Returns:
        Path: The copy, named after the original plus ``.gz``.
    """
    target = path.with_name(f"{path.name}.gz")
    target.write_bytes(gzip.compress(path.read_bytes(), 6))
    return target


def _sdk_version() -> str:
    """Return this package's version, without importing the world.

    Returns:
        str: The version string, or an empty string when unavailable.
    """
    try:
        from tempest_modelops import __version__

        return str(__version__)
    except Exception:
        return ""


def read_manifest(directory: str | Path) -> EdgeManifest:
    """Read a package's manifest without loading the model.

    Cheap enough for a device to run on a schedule: it answers "is the
    published version the one I have" without touching the graph.

    Args:
        directory (str | Path): The package directory.

    Returns:
        EdgeManifest: The parsed manifest.

    Raises:
        FileNotFoundError: When the directory has no manifest.
        ValueError: When the manifest follows a contract newer than
            :data:`MANIFEST_SCHEMA_VERSION`, or does not follow this one.
            Reading a newer one anyway could take its column order for
            something else, so `tempest-react-sdk/tabular` refuses it too.
    """
    path = Path(directory) / MANIFEST_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"no {MANIFEST_FILENAME} in {directory}")
    text = path.read_text(encoding="utf-8")
    version = _ContractVersion.model_validate_json(text).schema_version
    if version > MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"{path} uses schema_version {version}, and this version of "
            f"tempest-modelops reads up to {MANIFEST_SCHEMA_VERSION}. Upgrade "
            "tempest-modelops to load this package.",
        )
    return EdgeManifest.model_validate_json(text)


class _ContractVersion(BaseSchema):
    """The one manifest field read before the others.

    A newer contract may have moved any of the others, and the reader needs
    to hear that the manifest is newer, not that a field is wrong.

    Attributes:
        schema_version (int): The contract the manifest follows.
    """

    schema_version: int = Field(
        default=MANIFEST_SCHEMA_VERSION,
        title="Schema version",
        description="Manifest contract version.",
        examples=[1],
    )


def _packaged(root: Path, name: str) -> Path:
    """Return the path of a file the manifest names.

    Judges the name alone. A symbolic link inside the folder is followed
    wherever it points, because a download cache keeps the bytes in one place
    and links to them from the package.

    Args:
        root (Path): The package directory.
        name (str): The name recorded in the manifest.

    Returns:
        Path: The file inside ``root``.

    Raises:
        ValueError: When the name is absolute or climbs out with ``..``.
    """
    named = Path(name)
    if named.anchor or ".." in named.parts:
        raise ValueError(
            f"{MANIFEST_FILENAME} in {root} names a file outside the package: {name!r}",
        )
    return root / named


def load_edge_package(
    directory: str | Path,
    *,
    providers: Sequence[str] | None = None,
    intra_op_threads: int = DEFAULT_INTRA_OP_THREADS,
    monitor: bool = True,
    window_rows: int | None = None,
    verify_digest: bool = True,
) -> LoadedEdgePackage:
    """Load a package into a running predictor, monitor included.

    Example:

        >>> loaded = load_edge_package("dist/risk")
        >>> result = loaded.predictor.predict(rows)
        >>> loaded.monitor.observe(rows, result)

    Args:
        directory (str | Path): The package directory.
        providers (Sequence[str] | None): Execution providers. Include a
            CPU fallback on a GPU device.
        intra_op_threads (int): Threads inside an operator. Worth raising
            for a large ensemble or a batched workload — measured on a
            300-tree forest, 1000 rows went from 16.6 ms at one thread to
            2.3 ms at eight. A small graph shows no difference at all.
        monitor (bool): Wire a :class:`PredictionMonitor` to the
            package's baseline.
        window_rows (int | None): Drift window size; the monitor's
            default when omitted.
        verify_digest (bool): Check the model file against the manifest's
            SHA-256 before loading it. A truncated download otherwise
            fails as a confusing parse error, or worse, does not fail.

    Returns:
        LoadedEdgePackage: Manifest, predictor, monitor and baseline.

    Raises:
        FileNotFoundError: When the manifest or model file is missing.
        ValueError: When the model file does not match its digest, when the
            manifest follows a newer contract (see :func:`read_manifest`), or
            when it names a model or a baseline outside ``directory``.

    Warns:
        UserWarning: When ``verify_digest`` is on and the manifest records no
            digest, so the model loads unchecked; and when the baseline the
            manifest names is missing, so the monitor measures no drift.
    """
    root = Path(directory)
    manifest = read_manifest(root)
    model_path = _packaged(root, manifest.model.file)
    baseline_path = (
        _packaged(root, manifest.baseline_file) if manifest.baseline_file else None
    )
    if not model_path.exists():
        raise FileNotFoundError(f"model file missing from the package: {model_path}")

    if verify_digest and not manifest.model.sha256:
        warnings.warn(
            f"{MANIFEST_FILENAME} in {root} records no sha256 for "
            f"{model_path.name}: loading it unchecked",
            stacklevel=2,
        )
    elif verify_digest:
        actual = _digest(model_path)
        if actual != manifest.model.sha256:
            raise ValueError(
                f"{model_path.name} does not match the manifest digest "
                f"(expected {manifest.model.sha256[:12]}..., got {actual[:12]}...). "
                "The download is truncated or the file was replaced.",
            )

    predictor = OnnxPredictor(
        model_path,
        providers=providers,
        dtype=manifest.model.dtype,
        intra_op_threads=intra_op_threads,
    )

    loaded_baseline: FeatureBaseline | None = None
    if baseline_path is not None and baseline_path.exists():
        loaded_baseline = FeatureBaseline.model_validate_json(
            baseline_path.read_text(encoding="utf-8"),
        )
    elif baseline_path is not None:
        warnings.warn(
            f"{MANIFEST_FILENAME} names {manifest.baseline_file}, which is missing "
            f"from {root}: drift will not be measured",
            stacklevel=2,
        )

    prediction_monitor: PredictionMonitor | None = None
    if monitor:
        kwargs: dict[str, Any] = {
            "baseline": loaded_baseline,
            "model_version": manifest.version,
        }
        if window_rows is not None:
            kwargs["window_rows"] = window_rows
        prediction_monitor = PredictionMonitor(**kwargs)

    return LoadedEdgePackage(
        manifest=manifest,
        predictor=predictor,
        monitor=prediction_monitor,
        baseline=loaded_baseline,
    )


__all__: list[str] = [
    "BASELINE_FILENAME",
    "MANIFEST_FILENAME",
    "MANIFEST_SCHEMA_VERSION",
    "ArtifactSource",
    "EdgeManifest",
    "EdgePackage",
    "LoadedEdgePackage",
    "ModelFile",
    "ModelInput",
    "ModelOutput",
    "RuntimeArtifact",
    "edge_pipeline",
    "load_edge_package",
    "read_manifest",
]
