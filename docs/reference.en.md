---
description: "Index of the tempest-modelops API reference, one page per module."
---

# Reference

The everyday names come from the root: `from tempest_modelops import X`. Three
details of the compact format stay in their module only: `COMPACT_MAGIC`,
`CompactLinkEnum` and `DEFAULT_TOLERANCE` come from `tempest_modelops.compact`.
The pages below follow the module each name is defined in.

| Module | What it holds |
| --- | --- |
| [`bench`](reference/bench.md) | Time callables, ONNX graphs and torch modules. |
| [`compact`](reference/compact.md) | The compact TMC format: export, read and predict without a runtime. |
| [`compose`](reference/compose.md) | Fuse a detector and a classifier into one graph. |
| [`edge`](reference/edge.md) | The edge package: manifest, pipeline and loading. |
| [`energy`](reference/energy.md) | CPU and GPU power samplers. |
| [`export`](reference/export.md) | Export torch to ONNX and ONNX to ORT. |
| [`monitoring`](reference/monitoring.md) | Latency, input drift and output distribution. |
| [`pickled`](reference/pickled.md) | Load a .pkl by digest and turn it into an edge package. |
| [`protocols`](reference/protocols.md) | Input protocols and type aliases. |
| [`quantize`](reference/quantize.md) | Dynamic, static and HuggingFace quantization. |
| [`ranking`](reference/ranking.md) | Composite score and Pareto frontier. |
| [`schemas`](reference/schemas.md) | Reports, profiles and enums. |
| [`serving`](reference/serving.md) | OnnxPredictor and what it returns. |
| [`sklearn`](reference/sklearn.md) | Export scikit-learn to ONNX and verify the result. |
| [`static`](reference/static.md) | Inspect a model without running it. |
