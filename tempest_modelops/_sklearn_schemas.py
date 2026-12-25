"""Schemas of the scikit-learn export path.

Split out of :mod:`tempest_modelops.sklearn`, which re-exports
every name here; import them from there.
"""

from __future__ import annotations

from pydantic import Field
from tempest_common.enums import BaseStrEnum
from tempest_common.schemas import BaseSchema


class TensorDtypeEnum(BaseStrEnum):
    """Element type of the exported graph's input.

    * ``FLOAT32`` — the edge default. Half the memory of double, and the
      precision device accelerators actually implement.
    * ``FLOAT64`` — keeps the precision scikit-learn computes in, for
      models **without trees**: linear, SVM, nearest neighbors, neural
      network. Use it when a numerical difference matters more than size,
      and accept that many runtimes will fall back to a slow path or
      refuse. onnxruntime 1.32.0 does not load most tree ensembles exported
      this way (the operator only answers in float32).
    """

    FLOAT32 = "float32"
    FLOAT64 = "float64"


class SklearnExport(BaseSchema):
    """The result of converting an estimator.

    Attributes:
        path (str): Where the ``.onnx`` file was written.
        size_bytes (int): Its size on disk.
        opset (int): The opset it targets.
        dtype (TensorDtypeEnum): Input element type.
        input_name (str): Name of the graph input.
        n_features (int): Features the graph expects per row.
        zipmap (bool): Whether the ZipMap wrapper was kept.
        estimator (str): Class name of the exported estimator.
    """

    path: str = Field(
        title="Path",
        description="Where the .onnx file was written.",
        examples=["dist/model.onnx"],
    )
    size_bytes: int = Field(
        title="Size",
        description="Size of the exported graph on disk.",
        examples=[12_480],
    )
    opset: int = Field(
        title="Opset",
        description="ONNX opset the graph targets.",
        examples=[15],
    )
    dtype: TensorDtypeEnum = Field(
        default=TensorDtypeEnum.FLOAT32,
        title="Dtype",
        description="Input element type.",
        examples=["float32"],
    )
    input_name: str = Field(
        default="input",
        title="Input name",
        description="Name of the graph input.",
        examples=["input"],
    )
    n_features: int = Field(
        default=0,
        title="Features",
        description="Features the graph expects per row.",
        examples=[4],
    )
    zipmap: bool = Field(
        default=False,
        title="ZipMap",
        description="Whether the ZipMap wrapper was kept.",
        examples=[False],
    )
    estimator: str = Field(
        default="",
        title="Estimator",
        description="Class name of the exported estimator.",
        examples=["RandomForestClassifier"],
    )
    warnings: list[str] = Field(
        default_factory=list,
        title="Warnings",
        description="Known converter problems this combination hits.",
    )

    @property
    def needs_verification(self) -> bool:
        """Return whether this export must be verified before shipping.

        Always ``True`` in spirit — every export should be checked — but
        it is ``True`` *emphatically* when :attr:`warnings` is non-empty,
        because then a specific, documented converter defect is known to
        affect this combination.

        Returns:
            bool: Whether a known issue applies to this export.
        """
        return bool(self.warnings)


class ExportVerification(BaseSchema):
    """How closely the exported graph reproduces the estimator.

    Attributes:
        passed (bool): Whether the export is within tolerance.
        n_samples (int): Samples compared.
        max_abs_diff (float | None): Largest absolute difference across
            compared outputs, when the outputs are numeric.
        label_agreement (float | None): Fraction of samples where the
            predicted class matched, for classifiers. ``1.0`` is
            agreement on every sample.
        mismatched (int): Samples where the label differed.
        detail (str): What was compared and what happened.
    """

    passed: bool = Field(
        title="Passed",
        description="Whether the export is within tolerance.",
        examples=[True],
    )
    n_samples: int = Field(
        default=0,
        title="Samples",
        description="How many samples were compared.",
        examples=[100],
    )
    max_abs_diff: float | None = Field(
        default=None,
        title="Max abs diff",
        description="Largest absolute difference across outputs.",
        examples=[1.2e-06],
    )
    label_agreement: float | None = Field(
        default=None,
        title="Label agreement",
        description="Fraction of samples whose predicted class matched.",
        examples=[1.0],
    )
    mismatched: int = Field(
        default=0,
        title="Mismatched",
        description="Samples where the predicted label differed.",
        examples=[0],
    )
    detail: str = Field(
        default="",
        title="Detail",
        description="What was compared and what happened.",
    )


class EdgeStage(BaseSchema):
    """One step of :func:`edge_bundle`, and what it cost.

    Attributes:
        name (str): The stage — ``"export"``, ``"optimize"``,
            ``"quantize"``, ``"ort"``.
        path (str): The artifact it produced.
        size_bytes (int): That artifact's size.
        skipped (bool): Whether the stage was skipped.
        note (str): Why it was skipped, or what it did.
    """

    name: str = Field(
        title="Stage",
        description="Which step this was.",
        examples=["quantize"],
    )
    path: str = Field(
        default="",
        title="Path",
        description="The artifact produced.",
    )
    size_bytes: int = Field(
        default=0,
        title="Size",
        description="Size of the produced artifact.",
        examples=[3_200],
    )
    skipped: bool = Field(
        default=False,
        title="Skipped",
        description="Whether the stage was skipped.",
        examples=[False],
    )
    note: str = Field(
        default="",
        title="Note",
        description="Why it was skipped, or what it did.",
    )


class EdgeBundle(BaseSchema):
    """Everything :func:`edge_bundle` produced.

    Attributes:
        export (SklearnExport): The initial conversion.
        verification (ExportVerification | None): The numeric check, when
            samples were given to run it with.
        stages (list[EdgeStage]): Each step, in order.
        deployable (str): The artifact to ship — the last one produced.
        size_reduction (float): Deployable size as a fraction of the
            first export. ``0.25`` means a quarter of the original.
    """

    export: SklearnExport = Field(
        title="Export",
        description="The initial conversion.",
    )
    verification: ExportVerification | None = Field(
        default=None,
        title="Verification",
        description="The numeric check against the estimator.",
    )
    stages: list[EdgeStage] = Field(
        default_factory=list,
        title="Stages",
        description="Each step of the pipeline, in order.",
    )
    deployable: str = Field(
        default="",
        title="Deployable",
        description="The artifact to ship.",
    )
    size_reduction: float = Field(
        default=1.0,
        title="Size reduction",
        description="Deployable size as a fraction of the first export.",
        examples=[0.25],
    )
