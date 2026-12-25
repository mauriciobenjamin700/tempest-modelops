# tempest-modelops

> **Docs:** [PT-BR](https://mauriciobenjamin700.github.io/tempest-modelops/) · [EN-US](https://mauriciobenjamin700.github.io/tempest-modelops/en/)

Framework-free model ops: export scikit-learn and torch models to ONNX,
quantize, benchmark with energy, serve on the edge and monitor drift. No
FastAPI, Starlette, SQLAlchemy or Alembic.

## Install

```bash
uv add "tempest-modelops[modelops,onnx,sklearn]"
```

| Extra | Installs | For |
| --- | --- | --- |
| `[modelops]` | psutil, nvidia-ml-py, numpy | `benchmark`, energy, monitoring, the compact format |
| `[onnx]` | onnx, onnxruntime | `analyze_onnx`, `benchmark_onnx`, `.ort`, quantization, `OnnxPredictor` |
| `[sklearn]` | skl2onnx, packaging | `export_sklearn_to_onnx` |
| `[onnx,sklearn]` | both of the above | `edge_pipeline`, `edge_bundle`, `verify_sklearn_onnx` |
| `[compose]` | ort-vision-sdk[compose] | `fuse_detect_classify` |
| `[prometheus]` | prometheus-client | `PredictionMetrics` |

Python 3.12+. The package imports with no extra; a missing dependency raises an
`ImportError` with the install command.

## Example

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

from tempest_modelops import edge_pipeline, load_edge_package

data = load_iris()
model = RandomForestClassifier(n_estimators=20, max_depth=4, random_state=0)
model.fit(data.data, data.target)

package = edge_pipeline(
    model, data.data, "dist/iris", name="iris", labels=data.target
)
print(package.manifest.verified)  # True

loaded = load_edge_package("dist/iris")
print(loaded.predictor.predict([[5.1, 3.5, 1.4, 0.2]]).labels)  # [0]
```

## Coming from tempest-fastapi-sdk

This is the framework-free core of `tempest_fastapi_sdk.modelops`. The
prediction router and the `tempest model` command stay in the SDK. See
[Coming from tempest-fastapi-sdk](https://mauriciobenjamin700.github.io/tempest-modelops/en/from-sdk/).

## Development

```bash
make install     # uv sync with every extra and the docs group
make check       # ruff + format check + mypy --strict + pytest
make docs-build  # mkdocs build --strict, both locales
make smoke       # build the wheel, install it in a clean venv, import everything
```

Releases run locally (`make release`, `make publish`, `make docs-deploy`);
nothing depends on GitHub Actions.

## License

MIT.
