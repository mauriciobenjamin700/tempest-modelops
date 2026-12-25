---
description: "tempest-modelops: export, quantize, measure, serve on the edge and monitor models, with no web framework; what the package does and where each task is."
---

# tempest-modelops

Export a model to ONNX, quantize it, measure it (energy included), serve it on
the edge and know whether it still works. No FastAPI, Starlette, SQLAlchemy or
Alembic: it runs the same in a service, a Django view or a script.

```bash
uv add "tempest-modelops[modelops,onnx,sklearn]"
```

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

## Where each task is

| Page | What it solves |
| --- | --- |
| [Start here](recipes/start.md) | An example that runs as is, and a guide to finding your case |
| [Export scikit-learn and `.pkl`](recipes/sklearn.md) | ONNX, or the compact format with no runtime |
| [Serve and publish at the edge](recipes/edge.md) | Serving, swapping the model, a package with a manifest |
| [Monitor drift](recipes/monitoring.md) | Three signals, a training baseline, PSI, Prometheus |
| [Playbook](recipes/playbook.md) | Measured decisions, in order of attack |
| [Measure and compare](recipes/measure.md) | Time, CPU, GPU, RAM, energy, score and Pareto |
| [Quantize](recipes/quantize.md) | Dynamic, static and HuggingFace |
| [Fuse, `.ort` and inspect](recipes/formats.md) | Two models in one graph, mobile, reading without running |
