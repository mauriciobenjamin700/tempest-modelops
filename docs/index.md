---
description: "tempest-modelops: exportar, quantizar, medir, servir na borda e monitorar modelos, sem framework web; o que o pacote faz e onde está cada tarefa."
---

# tempest-modelops

Exportar um modelo para ONNX, quantizar, medir (com energia), servir na borda
e saber se ele ainda funciona. Sem FastAPI, Starlette, SQLAlchemy ou Alembic:
roda igual num serviço, numa view Django ou num script.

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

## Onde está cada tarefa

| Página | O que resolve |
| --- | --- |
| [Comece por aqui](recipes/start.md) | Um exemplo que roda como está e um guia para achar o seu caso |
| [Exportar scikit-learn e `.pkl`](recipes/sklearn.md) | ONNX ou formato compacto sem runtime |
| [Servir e publicar na borda](recipes/edge.md) | Servir, trocar o modelo, pacote com manifesto |
| [Monitorar deriva](recipes/monitoring.md) | Três sinais, baseline do treino, PSI, Prometheus |
| [Playbook](recipes/playbook.md) | Decisões medidas, em ordem de ataque |
| [Medir e comparar](recipes/measure.md) | Tempo, CPU, GPU, RAM, energia, score e Pareto |
| [Quantizar](recipes/quantize.md) | Dinâmica, estática e HuggingFace |
| [Fundir, `.ort` e inspecionar](recipes/formats.md) | Dois modelos num grafo, mobile, leitura sem executar |
