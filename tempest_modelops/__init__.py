"""Model ops — export, quantize and benchmark the models a service serves.

Three jobs that always travel together, because you cannot honestly do one
without the others: you quantize to make a model cheaper, you benchmark to
find out whether it actually got cheaper, and you export to the format the
target device runs.

    from tempest_modelops import (
        benchmark_onnx,
        export_onnx_to_ort,
        quantize_onnx_dynamic,
    )

    quantized = quantize_onnx_dynamic("m.onnx", "m.int8.onnx")
    profile = benchmark_onnx("m.int8.onnx", n_repetitions=50)
    mobile = export_onnx_to_ort("m.int8.onnx", "dist/", target_platform="arm")

Optional extras, so you install only the weight you need:

* ``[modelops]`` — psutil + nvidia-ml-py + numpy. Enough for :func:`benchmark` over
  any callable, with CPU/RAM/GPU/energy measurement.
* ``[onnx]`` — adds onnx + onnxruntime: static analysis, ONNX
  benchmarking, ``.onnx`` to ``.ort`` conversion, graph optimization, and
  quantization of both raw graphs and transformers exports.
* ``[sklearn]`` — adds skl2onnx: scikit-learn estimators to ONNX.
* ``[compose]`` — adds ort-vision-sdk[compose]: a detector and a classifier
  fused into one graph.
* ``[prometheus]`` — adds prometheus-client: :class:`PredictionMetrics`.

The package imports with none of them. Every heavy dependency is resolved
inside the function that needs it, and its absence raises an ``ImportError``
naming the extra to install.

There is no HuggingFace ONNX *export* here, on purpose. The only maintained
per-architecture export registry lives in `optimum-onnx`, whose 0.1.0 declares
``transformers<4.58.0``: a dependency on it would pass that bound to every
consumer of this package. Run it as a build step in a throwaway environment
instead::

    uvx --from "optimum[onnxruntime]" optimum-cli export onnx \\
        --model distilbert-base-uncased --task text-classification \\
        exports/distilbert

then point :func:`optimize_hf_onnx` and :func:`quantize_hf_onnx` at that
directory. Both run on ``onnxruntime``'s own tooling, so nothing here
constrains your ``transformers`` version; the first one also needs torch,
which ONNX Runtime's transformers optimizer imports.
"""

from typing import TYPE_CHECKING, Any

from tempest_modelops.bench import (
    DEFAULT_REPETITIONS as DEFAULT_REPETITIONS,
)
from tempest_modelops.bench import DEFAULT_WARMUP as DEFAULT_WARMUP
from tempest_modelops.bench import benchmark as benchmark
from tempest_modelops.bench import (
    benchmark_models as benchmark_models,
)
from tempest_modelops.bench import benchmark_onnx as benchmark_onnx
from tempest_modelops.bench import benchmark_torch as benchmark_torch
from tempest_modelops.compact import (
    COMPACT_SCHEMA_VERSION as COMPACT_SCHEMA_VERSION,
)
from tempest_modelops.compact import COMPACT_SUFFIX as COMPACT_SUFFIX
from tempest_modelops.compact import CompactExport as CompactExport
from tempest_modelops.compact import CompactKindEnum as CompactKindEnum
from tempest_modelops.compact import CompactTaskEnum as CompactTaskEnum
from tempest_modelops.compact import (
    UnsupportedEstimatorError as UnsupportedEstimatorError,
)
from tempest_modelops.compact import (
    export_sklearn_to_compact as export_sklearn_to_compact,
)
from tempest_modelops.compact import predict_compact as predict_compact
from tempest_modelops.compact import read_compact as read_compact
from tempest_modelops.edge import (
    BASELINE_FILENAME as BASELINE_FILENAME,
)
from tempest_modelops.edge import MANIFEST_FILENAME as MANIFEST_FILENAME
from tempest_modelops.edge import (
    MANIFEST_SCHEMA_VERSION as MANIFEST_SCHEMA_VERSION,
)
from tempest_modelops.edge import ArtifactSource as ArtifactSource
from tempest_modelops.edge import EdgeManifest as EdgeManifest
from tempest_modelops.edge import EdgePackage as EdgePackage
from tempest_modelops.edge import (
    LoadedEdgePackage as LoadedEdgePackage,
)
from tempest_modelops.edge import ModelFile as ModelFile
from tempest_modelops.edge import ModelInput as ModelInput
from tempest_modelops.edge import ModelOutput as ModelOutput
from tempest_modelops.edge import RuntimeArtifact as RuntimeArtifact
from tempest_modelops.edge import edge_pipeline as edge_pipeline
from tempest_modelops.edge import (
    load_edge_package as load_edge_package,
)
from tempest_modelops.edge import read_manifest as read_manifest
from tempest_modelops.energy import (
    DEFAULT_SAMPLE_INTERVAL_S as DEFAULT_SAMPLE_INTERVAL_S,
)
from tempest_modelops.energy import RAPL_ROOT as RAPL_ROOT
from tempest_modelops.energy import (
    NullPowerSampler as NullPowerSampler,
)
from tempest_modelops.energy import (
    NvidiaSmiPowerSampler as NvidiaSmiPowerSampler,
)
from tempest_modelops.energy import (
    NvmlPowerSampler as NvmlPowerSampler,
)
from tempest_modelops.energy import PowerSampler as PowerSampler
from tempest_modelops.energy import (
    RaplEnergySampler as RaplEnergySampler,
)
from tempest_modelops.energy import (
    resolve_cpu_energy_sampler as resolve_cpu_energy_sampler,
)
from tempest_modelops.energy import (
    resolve_power_sampler as resolve_power_sampler,
)
from tempest_modelops.export import (
    ORT_CONFIG_SUFFIXES as ORT_CONFIG_SUFFIXES,
)
from tempest_modelops.export import (
    export_onnx_to_ort as export_onnx_to_ort,
)
from tempest_modelops.export import (
    export_torch_to_onnx as export_torch_to_onnx,
)
from tempest_modelops.export import (
    optimize_onnx_graph as optimize_onnx_graph,
)
from tempest_modelops.monitoring import DEFAULT_BINS as DEFAULT_BINS
from tempest_modelops.monitoring import (
    DEFAULT_WINDOW_ROWS as DEFAULT_WINDOW_ROWS,
)
from tempest_modelops.monitoring import (
    MAX_TRACKED_LABELS as MAX_TRACKED_LABELS,
)
from tempest_modelops.monitoring import (
    MIN_ROWS_FOR_DRIFT as MIN_ROWS_FOR_DRIFT,
)
from tempest_modelops.monitoring import OTHER_LABEL as OTHER_LABEL
from tempest_modelops.monitoring import PSI_MODERATE as PSI_MODERATE
from tempest_modelops.monitoring import (
    PSI_SIGNIFICANT as PSI_SIGNIFICANT,
)
from tempest_modelops.monitoring import DriftReport as DriftReport
from tempest_modelops.monitoring import DriftVerdictEnum as DriftVerdictEnum
from tempest_modelops.monitoring import FeatureBaseline as FeatureBaseline
from tempest_modelops.monitoring import FeatureBins as FeatureBins
from tempest_modelops.monitoring import FeatureDrift as FeatureDrift
from tempest_modelops.monitoring import LatencyReport as LatencyReport
from tempest_modelops.monitoring import (
    MonitoringReport as MonitoringReport,
)
from tempest_modelops.monitoring import (
    PredictionDistribution as PredictionDistribution,
)
from tempest_modelops.monitoring import (
    PredictionMetrics as PredictionMetrics,
)
from tempest_modelops.monitoring import (
    PredictionMonitor as PredictionMonitor,
)
from tempest_modelops.monitoring import (
    baseline_from_samples as baseline_from_samples,
)
from tempest_modelops.monitoring import (
    population_stability_index as population_stability_index,
)
from tempest_modelops.pickled import (
    ArtifactDigestMismatchError as ArtifactDigestMismatchError,
)
from tempest_modelops.pickled import LoadedArtifact as LoadedArtifact
from tempest_modelops.pickled import (
    edge_pipeline_from_pickle as edge_pipeline_from_pickle,
)
from tempest_modelops.pickled import (
    load_sklearn_artifact as load_sklearn_artifact,
)
from tempest_modelops.protocols import HasValues as HasValues
from tempest_modelops.protocols import (
    SklearnEstimator as SklearnEstimator,
)
from tempest_modelops.protocols import (
    SupportsAvailableProviders as SupportsAvailableProviders,
)
from tempest_modelops.protocols import TabularInput as TabularInput
from tempest_modelops.protocols import (
    TorchExampleInput as TorchExampleInput,
)
from tempest_modelops.quantize import (
    optimize_hf_onnx as optimize_hf_onnx,
)
from tempest_modelops.quantize import (
    quantize_hf_bnb as quantize_hf_bnb,
)
from tempest_modelops.quantize import (
    quantize_hf_onnx as quantize_hf_onnx,
)
from tempest_modelops.quantize import (
    quantize_onnx_dynamic as quantize_onnx_dynamic,
)
from tempest_modelops.quantize import (
    quantize_onnx_static as quantize_onnx_static,
)
from tempest_modelops.ranking import (
    DEFAULT_COST_WEIGHTS as DEFAULT_COST_WEIGHTS,
)
from tempest_modelops.ranking import (
    composite_scores as composite_scores,
)
from tempest_modelops.ranking import pareto_points as pareto_points
from tempest_modelops.ranking import rank as rank
from tempest_modelops.schemas import (
    BenchmarkProfile as BenchmarkProfile,
)
from tempest_modelops.schemas import BenchmarkReport as BenchmarkReport
from tempest_modelops.schemas import (
    CalibrationMethodEnum as CalibrationMethodEnum,
)
from tempest_modelops.schemas import EnergyReading as EnergyReading
from tempest_modelops.schemas import EnergySourceEnum as EnergySourceEnum
from tempest_modelops.schemas import ExportResult as ExportResult
from tempest_modelops.schemas import (
    GraphOptimizationLevelEnum as GraphOptimizationLevelEnum,
)
from tempest_modelops.schemas import (
    HFOptimizationLevelEnum as HFOptimizationLevelEnum,
)
from tempest_modelops.schemas import (
    HFQuantizationTargetEnum as HFQuantizationTargetEnum,
)
from tempest_modelops.schemas import ModelFormatEnum as ModelFormatEnum
from tempest_modelops.schemas import (
    OrtOptimizationStyleEnum as OrtOptimizationStyleEnum,
)
from tempest_modelops.schemas import ParetoPoint as ParetoPoint
from tempest_modelops.schemas import (
    QuantizationBackendEnum as QuantizationBackendEnum,
)
from tempest_modelops.schemas import (
    QuantizationFormatEnum as QuantizationFormatEnum,
)
from tempest_modelops.schemas import (
    QuantizationResult as QuantizationResult,
)
from tempest_modelops.schemas import (
    QuantWeightTypeEnum as QuantWeightTypeEnum,
)
from tempest_modelops.schemas import (
    RuntimeAggregate as RuntimeAggregate,
)
from tempest_modelops.schemas import RuntimeSample as RuntimeSample
from tempest_modelops.schemas import (
    StaticModelMetrics as StaticModelMetrics,
)
from tempest_modelops.schemas import TensorSpec as TensorSpec
from tempest_modelops.serving import (
    DEFAULT_INTRA_OP_THREADS as DEFAULT_INTRA_OP_THREADS,
)
from tempest_modelops.serving import OnnxPredictor as OnnxPredictor
from tempest_modelops.serving import Prediction as Prediction
from tempest_modelops.serving import PredictorInfo as PredictorInfo
from tempest_modelops.sklearn import (
    BINARY_TREE_FIXED_IN_ONNXRUNTIME as BINARY_TREE_FIXED_IN_ONNXRUNTIME,
)
from tempest_modelops.sklearn import DEFAULT_OPSET as DEFAULT_OPSET
from tempest_modelops.sklearn import EdgeBundle as EdgeBundle
from tempest_modelops.sklearn import EdgeStage as EdgeStage
from tempest_modelops.sklearn import (
    ExportVerification as ExportVerification,
)
from tempest_modelops.sklearn import SklearnExport as SklearnExport
from tempest_modelops.sklearn import TensorDtypeEnum as TensorDtypeEnum
from tempest_modelops.sklearn import edge_bundle as edge_bundle
from tempest_modelops.sklearn import (
    export_sklearn_to_onnx as export_sklearn_to_onnx,
)
from tempest_modelops.sklearn import uses_ml_domain as uses_ml_domain
from tempest_modelops.sklearn import (
    verify_sklearn_onnx as verify_sklearn_onnx,
)
from tempest_modelops.static import (
    REMOTE_PROVIDERS as REMOTE_PROVIDERS,
)
from tempest_modelops.static import analyze_model as analyze_model
from tempest_modelops.static import analyze_onnx as analyze_onnx
from tempest_modelops.static import analyze_ort as analyze_ort
from tempest_modelops.static import analyze_torch as analyze_torch
from tempest_modelops.static import (
    default_providers as default_providers,
)

if TYPE_CHECKING:
    from tempest_modelops.compose import (
        fuse_detect_classify as fuse_detect_classify,
    )

_LAZY_EXPORTS: frozenset[str] = frozenset({"fuse_detect_classify"})
"""Names that resolve on access and are not in ``__all__``.

``from tempest_modelops import *`` resolves every name in ``__all__``, and
these raise without their extra.
"""


def __getattr__(name: str) -> Any:
    """Lazily resolve the graph-composition surface.

    Kept out of the eager imports above because it belongs to another
    package, ``ort-vision-sdk``, that only the ``[compose]`` extra installs:
    importing it here would make this package need it. Every other name is
    defined here, and imports its heavy dependency when it is called.

    Args:
        name (str): The attribute requested.

    Returns:
        Any: The :mod:`tempest_modelops.compose` symbol when
        ``name`` is one of :data:`_LAZY_EXPORTS`.

    Raises:
        ImportError: When the ``[compose]`` extra is not installed.
        AttributeError: For any other attribute name.
    """
    if name in _LAZY_EXPORTS:
        from tempest_modelops import compose

        return getattr(compose, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__: str = "0.1.0"

__all__: list[str] = [
    "BASELINE_FILENAME",
    "BINARY_TREE_FIXED_IN_ONNXRUNTIME",
    "COMPACT_SCHEMA_VERSION",
    "COMPACT_SUFFIX",
    "DEFAULT_BINS",
    "DEFAULT_COST_WEIGHTS",
    "DEFAULT_INTRA_OP_THREADS",
    "DEFAULT_OPSET",
    "DEFAULT_REPETITIONS",
    "DEFAULT_SAMPLE_INTERVAL_S",
    "DEFAULT_WARMUP",
    "DEFAULT_WINDOW_ROWS",
    "MANIFEST_FILENAME",
    "MANIFEST_SCHEMA_VERSION",
    "MAX_TRACKED_LABELS",
    "MIN_ROWS_FOR_DRIFT",
    "ORT_CONFIG_SUFFIXES",
    "OTHER_LABEL",
    "PSI_MODERATE",
    "PSI_SIGNIFICANT",
    "RAPL_ROOT",
    "REMOTE_PROVIDERS",
    "ArtifactDigestMismatchError",
    "ArtifactSource",
    "BenchmarkProfile",
    "BenchmarkReport",
    "CalibrationMethodEnum",
    "CompactExport",
    "CompactKindEnum",
    "CompactTaskEnum",
    "DriftReport",
    "DriftVerdictEnum",
    "EdgeBundle",
    "EdgeManifest",
    "EdgePackage",
    "EdgeStage",
    "EnergyReading",
    "EnergySourceEnum",
    "ExportResult",
    "ExportVerification",
    "FeatureBaseline",
    "FeatureBins",
    "FeatureDrift",
    "GraphOptimizationLevelEnum",
    "HFOptimizationLevelEnum",
    "HFQuantizationTargetEnum",
    "HasValues",
    "LatencyReport",
    "LoadedArtifact",
    "LoadedEdgePackage",
    "ModelFile",
    "ModelFormatEnum",
    "ModelInput",
    "ModelOutput",
    "MonitoringReport",
    "NullPowerSampler",
    "NvidiaSmiPowerSampler",
    "NvmlPowerSampler",
    "OnnxPredictor",
    "OrtOptimizationStyleEnum",
    "ParetoPoint",
    "PowerSampler",
    "Prediction",
    "PredictionDistribution",
    "PredictionMetrics",
    "PredictionMonitor",
    "PredictorInfo",
    "QuantWeightTypeEnum",
    "QuantizationBackendEnum",
    "QuantizationFormatEnum",
    "QuantizationResult",
    "RaplEnergySampler",
    "RuntimeAggregate",
    "RuntimeArtifact",
    "RuntimeSample",
    "SklearnEstimator",
    "SklearnExport",
    "StaticModelMetrics",
    "SupportsAvailableProviders",
    "TabularInput",
    "TensorDtypeEnum",
    "TensorSpec",
    "TorchExampleInput",
    "UnsupportedEstimatorError",
    "__version__",
    "analyze_model",
    "analyze_onnx",
    "analyze_ort",
    "analyze_torch",
    "baseline_from_samples",
    "benchmark",
    "benchmark_models",
    "benchmark_onnx",
    "benchmark_torch",
    "composite_scores",
    "default_providers",
    "edge_bundle",
    "edge_pipeline",
    "edge_pipeline_from_pickle",
    "export_onnx_to_ort",
    "export_sklearn_to_compact",
    "export_sklearn_to_onnx",
    "export_torch_to_onnx",
    "load_edge_package",
    "load_sklearn_artifact",
    "optimize_hf_onnx",
    "optimize_onnx_graph",
    "pareto_points",
    "population_stability_index",
    "predict_compact",
    "quantize_hf_bnb",
    "quantize_hf_onnx",
    "quantize_onnx_dynamic",
    "quantize_onnx_static",
    "rank",
    "read_compact",
    "read_manifest",
    "resolve_cpu_energy_sampler",
    "resolve_power_sampler",
    "uses_ml_domain",
    "verify_sklearn_onnx",
]
