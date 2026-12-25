---
description: "Índice da referência da API do tempest-modelops, uma página por módulo."
---

# Referência

Os nomes do dia a dia saem da raiz: `from tempest_modelops import X`. Três
detalhes do formato compacto ficam só no módulo deles: `COMPACT_MAGIC`,
`CompactLinkEnum` e `DEFAULT_TOLERANCE` vêm de `tempest_modelops.compact`. As
páginas abaixo seguem o módulo em que cada nome é definido.

| Módulo | O que tem |
| --- | --- |
| [`bench`](reference/bench.md) | Cronometrar callables, grafos ONNX e módulos torch. |
| [`compact`](reference/compact.md) | Formato compacto TMC: exportar, ler e prever sem runtime. |
| [`compose`](reference/compose.md) | Fundir detector e classificador num grafo só. |
| [`edge`](reference/edge.md) | Pacote de borda: manifesto, pipeline e leitura. |
| [`energy`](reference/energy.md) | Amostradores de potência de CPU e GPU. |
| [`export`](reference/export.md) | Exportar torch para ONNX e ONNX para ORT. |
| [`monitoring`](reference/monitoring.md) | Latência, deriva de entrada e distribuição de saída. |
| [`pickled`](reference/pickled.md) | Carregar .pkl com digest e convertê-lo num pacote de borda. |
| [`protocols`](reference/protocols.md) | Protocolos e apelidos de tipo das entradas. |
| [`quantize`](reference/quantize.md) | Quantização dinâmica, estática e HuggingFace. |
| [`ranking`](reference/ranking.md) | Score composto e fronteira de Pareto. |
| [`schemas`](reference/schemas.md) | Relatórios, perfis e enums. |
| [`serving`](reference/serving.md) | OnnxPredictor e o que ele devolve. |
| [`sklearn`](reference/sklearn.md) | Exportar scikit-learn para ONNX e verificar o resultado. |
| [`static`](reference/static.md) | Inspecionar um modelo sem executá-lo. |
