"""Schemas of the edge package: the manifest and what loading one returns.

Split out of :mod:`tempest_modelops.edge`, which re-exports
every name here; import them from there.
"""

from __future__ import annotations

from pydantic import ConfigDict, Field
from tempest_common.schemas import BaseSchema

from tempest_modelops.monitoring import FeatureBaseline, PredictionMonitor
from tempest_modelops.serving import OnnxPredictor
from tempest_modelops.sklearn import DEFAULT_OPSET, ExportVerification

MANIFEST_SCHEMA_VERSION: int = 1
"""Version of the manifest contract.

Read by `tempest-react-sdk/tabular` as well as by this package, so a change
here breaks a consumer in another language. Bump it only for a breaking
shape change, and keep readers tolerant of unknown fields.
"""


class ModelFile(BaseSchema):
    """The graph and how to verify you got the right bytes.

    Attributes:
        file (str): Filename inside the package directory.
        sha256 (str): Digest of the file, so a device can detect a
            truncated download instead of loading half a model.
        bytes (int): Size on disk.
        gzip_file (str | None): Pre-compressed copy, when one was written.
        gzip_bytes (int | None): Its size — what actually crosses the
            network when the server sends it with
            ``Content-Encoding: gzip``.
        opset (int): ONNX opset the graph targets.
        dtype (str): Input element type.
    """

    file: str = Field(
        title="File",
        description="Filename inside the package directory.",
        examples=["model.onnx"],
    )
    sha256: str = Field(
        title="SHA-256",
        description="Digest of the model file.",
    )
    bytes: int = Field(
        default=0,
        title="Bytes",
        description="Size on disk.",
        examples=[1_955_000],
    )
    gzip_file: str | None = Field(
        default=None,
        title="Gzip file",
        description="Pre-compressed copy of the model.",
        examples=["model.onnx.gz"],
    )
    gzip_bytes: int | None = Field(
        default=None,
        title="Gzip bytes",
        description="Compressed size.",
        examples=[225_000],
    )
    opset: int = Field(
        default=DEFAULT_OPSET,
        title="Opset",
        description="ONNX opset the graph targets.",
        examples=[15],
    )
    dtype: str = Field(
        default="float32",
        title="Dtype",
        description="Input element type.",
        examples=["float32"],
    )


class ModelInput(BaseSchema):
    """What the graph expects per row.

    Attributes:
        name (str): Graph input name.
        features (int): Values per row.
        feature_names (list[str]): Column order used at training time.
            The most valuable field in the manifest: a model fed the right
            columns in the wrong order answers confidently and wrongly,
            and nothing else in the package catches it.
    """

    name: str = Field(
        default="input",
        title="Name",
        description="Graph input name.",
        examples=["input"],
    )
    features: int = Field(
        default=0,
        title="Features",
        description="Values per row.",
        examples=[4],
    )
    feature_names: list[str] = Field(
        default_factory=list,
        title="Feature names",
        description="Column order used at training time.",
        examples=[["age", "income", "tenure", "score"]],
    )


class ModelOutput(BaseSchema):
    """What the graph answers.

    Attributes:
        is_classifier (bool): Whether class scores are produced.
        label_output (str): Output holding classes or values.
        probability_output (str | None): Output holding class scores.
        classes (list[str]): Class labels in score-column order, so a
            consumer can map ``probabilities[2]`` to a name.
    """

    is_classifier: bool = Field(
        default=False,
        title="Is classifier",
        description="Whether class scores are produced.",
        examples=[True],
    )
    label_output: str = Field(
        default="label",
        title="Label output",
        description="Output holding classes or values.",
    )
    probability_output: str | None = Field(
        default=None,
        title="Probability output",
        description="Output holding class scores.",
    )
    classes: list[str] = Field(
        default_factory=list,
        title="Classes",
        description="Class labels in score-column order.",
        examples=[["denied", "review", "approved"]],
    )


class RuntimeArtifact(BaseSchema):
    """One file in the package a runtime can load.

    A package may carry the same model twice: as ONNX, which any runtime
    reads but costs a 25.6 MB WebAssembly download in a browser, and as the
    compact format, which needs no runtime but covers only linear models and
    tree ensembles. Listing both lets the consumer pick by what it already
    ships instead of the publisher deciding for it.

    Attributes:
        kind (str): ``"onnx"`` or ``"compact"``.
        file (str): Filename inside the package directory.
        bytes (int): Size on disk.
        gzip_file (str | None): Pre-compressed copy, when one was written.
        gzip_bytes (int | None): Its size.
        sha256 (str): Digest of the file.
    """

    kind: str = Field(
        title="Kind",
        description="Which runtime reads this file.",
        examples=["compact"],
    )
    file: str = Field(
        title="File",
        description="Filename inside the package directory.",
        examples=["risk.tmc"],
    )
    bytes: int = Field(
        default=0,
        title="Bytes",
        description="Size on disk.",
        examples=[13_124],
    )
    gzip_file: str | None = Field(
        default=None,
        title="Gzip file",
        description="Pre-compressed copy.",
    )
    gzip_bytes: int | None = Field(
        default=None,
        title="Gzip bytes",
        description="Compressed size.",
    )
    sha256: str = Field(
        default="",
        title="SHA-256",
        description="Digest of the file.",
    )


class ArtifactSource(BaseSchema):
    """Where the packaged model came from, when it came from somewhere.

    Present when the package was built from an existing artifact — today a
    `.pkl` handed over by a training pipeline. It is what lets someone
    holding a model that is running on a device answer "which file made
    this", months later.

    Attributes:
        file (str): Name of the source artifact.
        kind (str): What it was, e.g. ``"pickle"``.
        sha256 (str): Digest of that file.
        bytes (int): Its size.
        sklearn_version (str): The scikit-learn version that read it and
            performed the conversion.
        warnings (list[str]): Warnings raised while reading the source.
            When another scikit-learn version wrote it, scikit-learn's own
            warning is here, naming both.
    """

    file: str = Field(
        title="File",
        description="Name of the source artifact.",
        examples=["risk.pkl"],
    )
    kind: str = Field(
        default="pickle",
        title="Kind",
        description="What the source artifact was.",
        examples=["pickle"],
    )
    sha256: str = Field(
        default="",
        title="SHA-256",
        description="Digest of the source artifact.",
    )
    bytes: int = Field(
        default=0,
        title="Bytes",
        description="Size of the source artifact.",
        examples=[48_120],
    )
    sklearn_version: str = Field(
        default="",
        title="scikit-learn version",
        description="Version that read the source and converted it.",
        examples=["1.9.0"],
    )
    warnings: list[str] = Field(
        default_factory=list,
        title="Warnings",
        description="Warnings raised while reading the source.",
    )


class EdgeManifest(BaseSchema):
    """Everything a runtime needs to serve the package correctly.

    Written as `manifest.json` and read by both this package's
    :func:`load_edge_package` and `tempest-react-sdk/tabular` in the
    browser.

    Attributes:
        schema_version (int): Contract version.
        name (str): Logical model name.
        version (str): This build. Defaults to the model's content hash,
            so identical bytes never look like a new version.
        created_at (str): ISO-8601 UTC timestamp.
        sdk_version (str): ``tempest-modelops`` version that produced the
            package.
        estimator (str): Class name of the exported estimator.
        model (ModelFile): The graph and its digest.
        input (ModelInput): What it expects.
        output (ModelOutput): What it answers.
        verified (bool | None): Whether the export was checked against the
            estimator's own predictions. ``None`` means it was not checked
            — which is worth seeing rather than assuming.
        verification (ExportVerification | None): The numbers behind it.
        runtimes (list[RuntimeArtifact]): Every file a runtime can load,
            so a consumer picks the one it can run rather than the one the
            publisher happened to write.
        source (ArtifactSource | None): Where the packaged model came
            from, when it was built from an existing artifact.
        baseline_file (str | None): Drift baseline filename.
        baseline_samples (int): Rows the baseline summarises.
    """

    schema_version: int = Field(
        default=MANIFEST_SCHEMA_VERSION,
        title="Schema version",
        description="Manifest contract version.",
        examples=[1],
    )
    name: str = Field(
        default="model",
        title="Name",
        description="Logical model name.",
        examples=["risk"],
    )
    version: str = Field(
        default="",
        title="Version",
        description="This build; defaults to the content hash.",
        examples=["a1b2c3d4e5f6"],
    )
    created_at: str = Field(
        default="",
        title="Created at",
        description="ISO-8601 UTC timestamp.",
    )
    sdk_version: str = Field(
        default="",
        title="SDK version",
        description="tempest-modelops version that produced the package.",
    )
    estimator: str = Field(
        default="",
        title="Estimator",
        description="Class name of the exported estimator.",
        examples=["RandomForestClassifier"],
    )
    model: ModelFile = Field(
        title="Model",
        description="The graph and its digest.",
    )
    input: ModelInput = Field(
        default_factory=ModelInput,
        title="Input",
        description="What the graph expects.",
    )
    output: ModelOutput = Field(
        default_factory=ModelOutput,
        title="Output",
        description="What the graph answers.",
    )
    verified: bool | None = Field(
        default=None,
        title="Verified",
        description="Whether the export was checked against the estimator.",
    )
    verification: ExportVerification | None = Field(
        default=None,
        title="Verification",
        description="The numbers behind the check.",
    )
    runtimes: list[RuntimeArtifact] = Field(
        default_factory=list,
        title="Runtimes",
        description="Every file in the package a runtime can load.",
    )
    source: ArtifactSource | None = Field(
        default=None,
        title="Source",
        description="Where the packaged model came from, when known.",
    )
    baseline_file: str | None = Field(
        default=None,
        title="Baseline file",
        description="Drift baseline filename.",
        examples=["baseline.json"],
    )
    baseline_samples: int = Field(
        default=0,
        title="Baseline samples",
        description="Rows the baseline summarises.",
        examples=[4000],
    )


class EdgePackage(BaseSchema):
    """What :func:`edge_pipeline` wrote.

    Attributes:
        directory (str): The package directory — this is what you ship,
            whole.
        manifest (EdgeManifest): Its manifest, already parsed.
        model_path (str): The graph.
        gzip_path (str | None): The pre-compressed copy.
        baseline_path (str | None): The drift baseline.
        manifest_path (str): The manifest file.
    """

    directory: str = Field(
        title="Directory",
        description="The package directory.",
        examples=["dist/risk"],
    )
    manifest: EdgeManifest = Field(
        title="Manifest",
        description="The package manifest.",
    )
    model_path: str = Field(
        title="Model path",
        description="The exported graph.",
    )
    gzip_path: str | None = Field(
        default=None,
        title="Gzip path",
        description="Pre-compressed copy of the graph.",
    )
    baseline_path: str | None = Field(
        default=None,
        title="Baseline path",
        description="The drift baseline.",
    )
    compact_path: str | None = Field(
        default=None,
        title="Compact path",
        description="The runtime-free .tmc form, when one was written.",
    )
    manifest_path: str = Field(
        title="Manifest path",
        description="The manifest file.",
    )


class LoadedEdgePackage(BaseSchema):
    """A package loaded and wired up, ready to answer.

    Attributes:
        manifest (EdgeManifest): What was loaded.
        predictor (OnnxPredictor): The running model.
        monitor (PredictionMonitor | None): Wired to the package's
            baseline, when it has one.
        baseline (FeatureBaseline | None): The baseline itself.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    manifest: EdgeManifest = Field(
        title="Manifest",
        description="What was loaded.",
    )
    predictor: OnnxPredictor = Field(
        title="Predictor",
        description="The running model.",
    )
    monitor: PredictionMonitor | None = Field(
        default=None,
        title="Monitor",
        description="Wired to the package's baseline, when it has one.",
    )
    baseline: FeatureBaseline | None = Field(
        default=None,
        title="Baseline",
        description="The drift baseline.",
    )
