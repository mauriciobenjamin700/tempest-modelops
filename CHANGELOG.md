# Changelog

Todas as mudanças relevantes deste pacote. O formato segue o
[Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o versionamento,
o [SemVer](https://semver.org/lang/pt-BR/).

## [Unreleased]

## [0.1.2] — 2027-01-01

### Corrigido

- `benchmark()` levanta `TypeError` quando a função medida é async (#2). Antes, ele
  criava a corrotina, não a esperava e relatava um tempo quase zero: uma de 50 ms saiu
  com mediana de 0,006 ms (`tests/modelops/test_bench.py`).

## [0.1.1] — 2026-12-25

### Corrigido

- O `ImportError` de dependência ausente nomeia também o extra do
  `tempest-fastapi-sdk`, para quem usa `tempest_fastapi_sdk.modelops`: depois de
  `pip install tempest-modelops[onnx]` vem
  `(tempest-fastapi-sdk[modelops-onnx] brings it too)`. Vale para os cinco extras
  e para os `[local]` e `[quant]` do `tempest-agents`, que no SDK são `[genai]` e
  `[genai-quant]` (`tests/modelops/test_missing_extra.py`).

## [0.1.0] — 2026-12-24

### Adicionado

- Primeira versão: o núcleo de `tempest_fastapi_sdk.modelops`, sem framework
  ([tempest-fastapi-sdk#1238](https://github.com/mauriciobenjamin700/tempest-fastapi-sdk/issues/1238)).
  Vieram `bench`, `compact`, `compose`, `edge`, `energy`, `export`,
  `monitoring`, `pickled`, `protocols`, `quantize`, `ranking`, `schemas`,
  `serving`, `sklearn` e `static`, com os mesmos 121 nomes públicos na raiz,
  120 deles no `__all__`.
  Nenhum módulo importa FastAPI, Starlette, SQLAlchemy, Alembic ou
  `tempest_fastapi_sdk`, nem dentro de função
  (`tests/test_no_framework_import_guard.py`).
- Extras `[modelops]`, `[onnx]`, `[sklearn]`, `[compose]` e `[prometheus]`. A
  mensagem de dependência ausente aponta o extra deste pacote; torch,
  transformers e bitsandbytes apontam os extras `[local]` e `[quant]` do
  `tempest-agents`.
- A leitura do pacote de borda confere o manifesto. `read_manifest` recusa
  `schema_version` maior que `MANIFEST_SCHEMA_VERSION`, como o
  `tempest-react-sdk/tabular`. `load_edge_package` recusa arquivo fora da pasta
  do pacote, e emite `UserWarning` quando o manifesto não traz o `sha256` do
  modelo ou quando falta o `baseline.json` que ele cita.

### Corrigido

- O extra `[sklearn]` sozinho converte um estimador. Ele pede
  `skl2onnx>=1.21.0`, porque a 1.20.0 não importa ao lado do scikit-learn
  1.10.0, e `packaging`, que a 1.21.0 importa sem declarar. O `ImportError` de
  um skl2onnx que não importa cita a falha original.
- `optimize_hf_onnx` confere o torch no início e levanta `ImportError` com o
  comando de instalação. O otimizador de transformers do ONNX Runtime importa o
  torch em todos os níveis, e só o `[onnx]` terminava num
  `No module named 'torch'` vindo de dentro do onnxruntime.
- `verify_sklearn_onnx`, `edge_bundle` e `edge_pipeline` comparam o grafo com
  o que o estimador responde para as linhas de quem chama. As linhas iam já
  arredondadas para `float32` aos dois lados, e a perda do arredondamento não
  aparecia: um modelo sobre timestamp Unix saía com `label_agreement=1.0`
  acertando metade das linhas. Exportação que passava pode ser recusada, em
  especial `HistGradientBoosting` treinado em `float64`. Quando o
  arredondamento basta para a recusa, `ExportVerification.detail` diz isso, a
  coluna que mais mudou e o que fazer.
- A `tolerance` da verificação do grafo é absoluta até 1 e relativa acima: uma
  linha passa quando `abs(diferença) <= tolerance * max(1, abs(esperado))`. Um
  regressor de alvo alto, como preço, era recusado por diferença de 1e-7 do
  valor. A recusa do `edge_pipeline` mostra a diferença medida, no lugar de
  "0 of 442 samples disagree".
- `edge_pipeline(dtype=TensorDtypeEnum.FLOAT64)` funciona. A verificação e o
  `load_edge_package` convertiam as linhas para `float32` de qualquer jeito, e
  a chamada terminava em `Unexpected input data type`.
- `edge_pipeline` publica o pacote inteiro ou nada. Os arquivos são montados
  numa pasta oculta dentro de `output_dir` e renomeados depois das conferências;
  qualquer erro deixa o pacote anterior como estava. O grafo era gravado antes
  da verificação, e uma recusa deixava o modelo novo ao lado do manifesto
  antigo, que não carregava mais. `edge_pipeline_from_pickle` grava o manifesto
  uma vez só, com a origem, pelo parâmetro novo `source=` do `edge_pipeline`.
- `edge_pipeline` recusa `name` com separador de caminho. O pacote saía com um
  manifesto que não encontrava o modelo.
- `PredictionMonitor.reset(model_version=...)` troca a versão carimbada nos
  relatórios. Depois de um `reload`, `reset()` zerava os números e deixava o
  nome do modelo anterior; sem o parâmetro, continua assim.
- As docstrings de `OnnxPredictor` e a página de borda dizem o que fica com quem
  serve o modelo fora do FastAPI: limitar o número de linhas antes do `predict`,
  não mandar para fora o caminho de `PredictorInfo.path` e conferir o digest
  antes do `reload`.
- A documentação dizia que um pickle do scikit-learn não guarda versão e que
  outra versão o lê sem aviso. Ele guarda `_sklearn_version`; a divergência
  aparece em `LoadedArtifact.load_warnings` e em `source.warnings` do
  manifesto, e a leitura pode falhar.
- `analyze_ort` lê `.ort` vindo de scikit-learn. A dimensão sem tamanho nem nome
  levantava `ValidationError`, e o `benchmark_onnx` desse arquivo saía com
  `static=None`; agora ela sai como `"?"`, igual ao `analyze_onnx`.
- `TensorSpec.dtype` traz o tipo como o ONNX Runtime escreve
  (`"tensor(float)"`) nas duas leituras. O `analyze_onnx` devolvia o número do
  protobuf (`"1"`).
- `export_torch_to_onnx` informa o que foi gravado. O opset vem do arquivo: um
  modelo que o exportador não converte para o opset pedido saía em 18 com o
  resultado dizendo 17. O tamanho conta os pesos que o torch põe em
  `<saída>.data`, e esse arquivo entra em `extra_files`; sem ele o `.onnx` não
  carrega. A página de instalação e o `Raises` citam o `onnxscript`.
- O tamanho de um `.onnx` conta os pesos que ele guarda em outros arquivos em
  `analyze_onnx`, `export_onnx_to_ort` e `quantize_onnx_*`, e com eles no ranking
  do `benchmark_models`. O `optimize_hf_onnx` decide pelo mesmo tamanho se
  grava os pesos fora do grafo.
- `optimize_onnx_graph` grava um modelo que carrega quando os pesos da origem
  estão em outro arquivo e a saída vai para outra pasta. O grafo otimizado
  apontava para um arquivo que só existia na pasta de origem; agora ganha o
  seu, `<saída>.data`, citado em `extra_files`.
- `optimize_hf_onnx` e `quantize_hf_onnx` não copiam para a saída os pesos
  originais de um export com `model.onnx.data`, que deixavam o diretório int8
  maior que o original.
- `from tempest_modelops import *` funciona sem o extra `[compose]`.
  `fuse_detect_classify` saiu do `__all__` da raiz, que o `import *` resolve
  inteiro; `from tempest_modelops import fuse_detect_classify` continua igual.
- As docstrings do formato compacto dizem o que o código faz: o arquivo que
  discorda é gravado e depois recusado, omitir `verify_samples` pula a
  conferência tanto quanto `False`, e a `tolerance` de um regressor é relativa
  ao maior valor esperado do lote, com piso de 1e-4.
- As páginas "Comece por aqui" e "Servir e publicar na borda" imprimem a versão
  que sai com o `skl2onnx` 1.21.0 e avisam que ela muda com a versão do
  conversor.
- Textos que vieram do SDK e não valiam aqui: o teto de `transformers` está no
  `optimum-onnx`, não no `optimum`; o erro do formato compacto manda para o
  `OnnxPredictor` ou para o `TabularPredictor` do `tempest-react-sdk`; o tamanho
  do `.tmc` não depende do `skl2onnx`; e as páginas não citam mais versões do
  SDK, tabelas de outra página nem uma linha de comando que o pacote não
  instala.

### Diferente do SDK

- O router, que precisa do FastAPI, ficou em
  `tempest_fastapi_sdk.modelops.router`: `make_prediction_router`,
  `RegistryModelSource`, `PredictRequestSchema`, `PredictResponseSchema` e
  `DEFAULT_MAX_PREDICT_ROWS`, o limite de linhas dele.
- `EdgeManifest.sdk_version` grava a versão do `tempest-modelops`, não mais a
  do `tempest-fastapi-sdk`. O nome do campo não mudou, porque o
  `tempest-react-sdk/tabular` lê o mesmo `manifest.json`.
