---
description: "Como instalar o tempest-modelops, o que cada extra traz e como conferir que nenhum framework nem runtime pesado veio junto."
---

# Instalação

```bash
uv add "tempest-modelops[modelops,onnx,sklearn]"
```

Python 3.12 ou mais novo. A base é `pydantic`, `tempest-common` e
`tempest-agents` (de onde vêm `HardwareInfo` e `probe_hardware`).

## Extras

| Extra | Instala | Para quê |
| --- | --- | --- |
| `[modelops]` | psutil, nvidia-ml-py, numpy | `benchmark`, energia, monitoramento, formato compacto |
| `[onnx]` | onnx, onnxruntime | `analyze_onnx`, `benchmark_onnx`, `.ort`, quantização, `OnnxPredictor` |
| `[sklearn]` | skl2onnx, packaging | `export_sklearn_to_onnx` |
| `[onnx,sklearn]` | os dois acima | `edge_pipeline`, `edge_bundle`, `verify_sklearn_onnx` |
| `[compose]` | ort-vision-sdk[compose] | `fuse_detect_classify` |
| `[prometheus]` | prometheus-client | `PredictionMetrics` |

O pacote importa sem extra nenhum: cada dependência pesada é resolvida dentro
da função que precisa dela, e a ausência levanta um `ImportError` com o
comando de instalação e o extra equivalente do `tempest-fastapi-sdk`.

`analyze_torch`, `benchmark_torch`, `export_torch_to_onnx` e
`optimize_hf_onnx` usam o `torch` que o seu projeto já tem. O
`export_torch_to_onnx` também precisa do `onnxscript`, que o exportador do torch
usa e o torch não instala: `uv add onnxscript`. `quantize_hf_bnb`
precisa de `tempest-agents[local,quant]`.

## Conferindo a instalação

```python
import sys

import tempest_modelops

print(sorted({"fastapi", "sqlalchemy"} & set(sys.modules)))  # []
print(sorted({"onnx", "onnxruntime", "torch"} & set(sys.modules)))  # []
print(isinstance(tempest_modelops.__version__, str))  # True
```
