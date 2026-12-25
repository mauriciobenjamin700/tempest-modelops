---
description: "How to install tempest-modelops, what each extra brings and how to check that no framework or heavy runtime came along."
---

# Installation

```bash
uv add "tempest-modelops[modelops,onnx,sklearn]"
```

Python 3.12 or newer. The base is `pydantic`, `tempest-common` and
`tempest-agents` (where `HardwareInfo` and `probe_hardware` come from).

## Extras

| Extra | Installs | For |
| --- | --- | --- |
| `[modelops]` | psutil, nvidia-ml-py, numpy | `benchmark`, energy, monitoring, the compact format |
| `[onnx]` | onnx, onnxruntime | `analyze_onnx`, `benchmark_onnx`, `.ort`, quantization, `OnnxPredictor` |
| `[sklearn]` | skl2onnx, packaging | `export_sklearn_to_onnx` |
| `[onnx,sklearn]` | both of the above | `edge_pipeline`, `edge_bundle`, `verify_sklearn_onnx` |
| `[compose]` | ort-vision-sdk[compose] | `fuse_detect_classify` |
| `[prometheus]` | prometheus-client | `PredictionMetrics` |

The package imports with no extra at all: each heavy dependency is resolved
inside the function that needs it, and its absence raises an `ImportError`
with the install command and the equivalent `tempest-fastapi-sdk` extra.

`analyze_torch`, `benchmark_torch`, `export_torch_to_onnx` and
`optimize_hf_onnx` use the `torch` your project already has.
`export_torch_to_onnx` also needs `onnxscript`, which torch's exporter uses and
torch does not install: `uv add onnxscript`. `quantize_hf_bnb` needs
`tempest-agents[local,quant]`.

## Checking the installation

```python
import sys

import tempest_modelops

print(sorted({"fastapi", "sqlalchemy"} & set(sys.modules)))  # []
print(sorted({"onnx", "onnxruntime", "torch"} & set(sys.modules)))  # []
print(isinstance(tempest_modelops.__version__, str))  # True
```
