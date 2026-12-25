---
description: "Use para servir o modelo na borda com GPU ou HTTP e trocá-lo sem redeploy; contém o pacote de borda com manifesto e o que vale otimizar, medido."
---

# Servir na borda e publicar o pacote

Use para servir o modelo (com GPU ou por HTTP), trocá-lo sem redeploy, publicar o pacote de borda e saber o que vale otimizar.

## Servir o modelo na borda

Exportar produz o arquivo. Isto é tudo entre o arquivo e uma resposta —
código que todo consumidor reescreve igual e erra do mesmo jeito.

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from tempest_modelops import OnnxPredictor, export_sklearn_to_onnx

X_train, X_test, y_train, y_test = train_test_split(
    *load_iris(return_X_y=True), random_state=0
)
model = RandomForestClassifier(n_estimators=20, random_state=0).fit(
    X_train, y_train
)
export_sklearn_to_onnx(model, X_train[:10], "dist/classifier.onnx")


predictor = OnnxPredictor("dist/classifier.onnx")
result = predictor.predict([[5.1, 3.5, 1.4, 0.2]])

print(result.labels, result.probabilities[0])
```

```text
[0] [1.0000001192092896, 0.0, 0.0]
```

O predictor resolve o que você teria que resolver à mão: **qual é o input**
(o nome não é constante entre exportadores), **qual output é rótulo e qual é
score** (indexar `[1]` funciona até você servir um regressor), coerção de
dtype, e o *warmup* — a primeira chamada paga alocação e seleção de kernel.

!!! danger "Threads: a regra é o formato da carga, não o tamanho do aparelho"
    O default aqui é `intra_op_threads=1`, e o motivo não é o que parece.
    Não é que threads "atrapalham num aparelho pequeno" — é que num serviço
    com N requisições concorrentes, threads por requisição sobrecarregam a
    CPU e **todas** ficam mais lentas.

    Medido numa máquina de 12 cores, floresta de 300 árvores sobre 20
    features:

    | Threads | 1 linha | 1000 linhas |
    | --- | --- | --- |
    | 1 | 0,019 ms | 16,6 ms |
    | 2 | 0,013 ms | 8,2 ms |
    | 4 | 0,012 ms | 4,2 ms |
    | 8 | 0,010 ms | 2,3 ms |

    Lote escala quase linearmente. Grafo pequeno não: a mesma medição numa
    regressão logística deu 0,213 ms para 1000 linhas com 1 thread e 0,214 ms
    com 8 — não há trabalho para dividir.

    Então: **lote ou ensemble grande quer threads**; uma linha por vez num
    grafo pequeno é indiferente; serviço atendendo muita gente ao mesmo tempo
    quer este default. Meça no aparelho alvo:

    ```python
    from tempest_modelops import benchmark_onnx

    profile = benchmark_onnx("dist/classifier.onnx", n_repetitions=200)
    print(profile.runtime.latency_ms_median)
    ```

### Com GPU

```python
from tempest_modelops import OnnxPredictor


predictor = OnnxPredictor(
    "dist/classifier.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
print(predictor.info.providers)
```

!!! warning "Sempre inclua o fallback de CPU"
    Sem ele, um problema de driver vira falha de carga em vez de resposta
    mais lenta. E cheque `info.providers`: o ONNX Runtime **cai para CPU em
    silêncio**, então o dispositivo que você acha que está na GPU pode não
    estar.

### Trocar o modelo sem parar

`reload` constrói **e aquece** a sessão nova (uma inferência descartável)
antes de descartar a antiga:

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from tempest_modelops import (
    OnnxPredictor,
    PredictionMonitor,
    export_sklearn_to_onnx,
)

X, y = load_iris(return_X_y=True)
novo = LogisticRegression(max_iter=1000).fit(X, y)
export_sklearn_to_onnx(novo, X[:10], "dist/classifier-v2.onnx")

predictor = OnnxPredictor("dist/classifier.onnx")
monitor = PredictionMonitor(model_version="v1")

predictor.reload("dist/classifier-v2.onnx")
monitor.reset(model_version="v2")
print(predictor.path)  # dist/classifier-v2.onnx
print(monitor.report().model_version)  # v2
```

O monitor não sabe que o modelo mudou. `reset(model_version=...)` descarta os
números do anterior e troca o nome nos relatórios; `reset()` sozinho mantém o
nome, e o `v2` sairia nos relatórios como `v1`.

`reload` carrega o arquivo que recebe sem comparar com digest nenhum. Quando o
arquivo veio de um download, confira o SHA-256 antes de chamar, ou publique o
[pacote de borda](#o-pacote-de-borda-um-diretorio-dois-runtimes) e carregue a
versão nova com `load_edge_package`, que confere e já traz a baseline do modelo
novo.

!!! check "Rollout ruim degrada para a versão anterior, nunca para nada"
    Um arquivo corrompido, ou um que carrega mas não responde à entrada que
    o próprio grafo declara, faz `reload` levantar e deixa o predictor
    servindo o modelo anterior (`tests/modelops/test_serving.py`).

### Servir por HTTP

`OnnxPredictor` não conhece framework: chame `predict` de dentro da view ou
da rota que você já tem. Ele aceita qualquer número de linhas, converte e
responde o lote inteiro em memória, então confira quantas a requisição traz
**antes** de chamar:

```python
from tempest_modelops import OnnxPredictor

MAX_ROWS = 10_000

predictor = OnnxPredictor("dist/classifier.onnx")


def predict_view(rows: list[list[float]]) -> tuple[int, dict[str, object]]:
    """Devolve o status e o corpo da resposta."""
    if len(rows) > MAX_ROWS:
        return 422, {"detail": f"no máximo {MAX_ROWS} linhas, vieram {len(rows)}"}
    try:
        result = predictor.predict(rows)
    except ValueError as error:
        return 422, {"detail": str(error)}
    return 200, {"labels": result.labels, "probabilities": result.probabilities}


flor = [5.1, 3.5, 1.4, 0.2]
print(predict_view([flor])[0])  # 200
print(predict_view([flor[:2]])[0])  # 422
print(predict_view([flor] * 10_001)[0])  # 422
```

O `ValueError` é requisição com a largura errada, ou com texto no lugar de
número: erro de quem chamou, não um `500`. A chamada é síncrona e ocupa a
thread, então numa rota async mande-a para uma com `asyncio.to_thread`.

Em FastAPI o router pronto (`make_prediction_router`) está no
[`tempest-fastapi-sdk`](https://mauriciobenjamin700.github.io/tempest-fastapi-sdk/recipes/modelops/edge/).
Ele cuida de três coisas que, fora dele, ficam com você:

- **O número de linhas.** O router responde `422` acima de 10.000, limite que
  você muda com `max_rows=`.
- **O caminho do modelo.** `predictor.info.path` tem as pastas do seu servidor.
  O router só manda para fora o nome do arquivo, e você também deveria:
  `Path(predictor.info.path).name`.
- **O digest.** Quando a versão vem da `ArtifactRegistry` e a linha dela tem
  `sha256`, a fonte do router compara o download com ele antes do `reload`.

## O pacote de borda: um diretório, dois runtimes

`edge_bundle` responde "quanto cada estágio de otimização custa no meu
modelo". A pergunta seguinte é: **o que eu de fato publico, e como quem roda
sabe o que recebeu.**

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from tempest_modelops import edge_pipeline

X_train, X_test, y_train, y_test = train_test_split(
    *load_iris(return_X_y=True), random_state=0
)
model = RandomForestClassifier(n_estimators=20, random_state=0).fit(
    X_train, y_train
)


package = edge_pipeline(
    model,
    X_train,
    "dist/risk",
    name="risk",
    labels=y_train,
    feature_names=["sepal_length", "sepal_width", "petal_length", "petal_width"],
)
print(package.manifest.version, package.manifest.verified)
```

```text
66e1123059db True
```

A versão é o começo do SHA-256 do `.onnx`: conteúdo igual, versão igual. O
conversor escreve a própria versão dentro do arquivo, então atualizar o
`skl2onnx` muda a versão do mesmo modelo: a de cima é do 1.21.0, e com o 1.20.0
saía `55a78cb2a1d4`. Para escolher o nome, passe `version="v3"`.

`feature_names` precisa de um nome por coluna do grafo. Passar cinco nomes
para os quatro do iris levanta antes de publicar qualquer arquivo:
`ValueError: 5 feature names for a model of 4 features: the manifest would
record a column order no reader can apply.`

Saem quatro arquivos, e você publica o diretório inteiro:

```text
dist/risk/
├── risk.onnx          o grafo
├── risk.onnx.gz       o mesmo, 10-13% do tamanho
├── baseline.json      referência de deriva, tirada do treino
└── manifest.json      o contrato
```

Eles trocam juntos. O `edge_pipeline` monta os quatro numa pasta oculta dentro
de `dist/risk/` e só os move para o lugar depois das conferências, o grafo
primeiro e o manifesto por último. Uma montagem que levanta erro deixa o pacote
publicado como estava.

!!! note "No meio da troca"
    Entre a primeira renomeação e a última, a pasta tem o grafo novo e o
    manifesto antigo. Quem carrega nesse instante, ou depois de um processo
    morto ali, recebe o erro de digest do `load_edge_package`: carregue de novo,
    ou monte de novo.

### Por que manifesto

Modelo publicado nunca é um arquivo só. Quem roda precisa da **ordem das
colunas** que gerou o treino, das classes que ele sabe responder, do digest
para saber se o download veio inteiro e da versão para saber se já tem essa.

Sem manifesto, isso tudo vive numa página de wiki que envelhece — e a falha
é silenciosa: modelo servido com duas colunas trocadas responde com
confiança e errado.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from tempest_modelops import load_edge_package

X_train, X_test, y_train, y_test = train_test_split(
    *load_iris(return_X_y=True), random_state=0
)

rows = X_test.tolist()


loaded = load_edge_package("dist/risk")
result = loaded.predictor.predict(rows)
assert loaded.monitor is not None
loaded.monitor.observe(rows, result)
```

Uma linha entrega predictor + monitor já ligado à baseline do pacote, com a
versão carimbada em todo relatório. Para trocar de versão, carregue o pacote
novo do mesmo jeito: os três trocam juntos. O `manifest.json` é JSON puro e tem
`schema_version`: o mesmo diretório é servido como asset estático para o
[`tempest-react-sdk/tabular`](https://mauriciobenjamin700.github.io/tempest-react-sdk/tabular/),
que lê o mesmo arquivo no navegador.

!!! check "Download truncado falha como digest, não como erro de parse"
    `load_edge_package` confere o SHA-256 antes de carregar. Meio modelo
    vira uma mensagem dizendo isso — em vez de um erro de protobuf, ou pior,
    de nada.

    Ele também recusa manifesto com `schema_version` maior que o que conhece, e
    manifesto que aponta para arquivo fora da pasta. Manifesto sem digest, ou
    com o `baseline.json` que não veio junto, carrega com um `UserWarning`: o
    modelo não foi conferido, ou a deriva não será medida.

!!! danger "Export que não reproduz o estimador não passa"
    O pipeline verifica contra as predições do próprio estimador e
    **levanta** se discordarem. É o único desfecho que ele se recusa a
    deixar passar quieto: um classificador de árvore **binário**
    respondia errado — probabilidade vinha como score em `[-1, 1]` — e o
    grafo rodava liso mesmo assim. Medindo com `skl2onnx` 1.20.0,
    `sklearn` 1.9.0 e `onnx` 1.22.0 fixos, movendo só o runtime, o culpado
    ficou claro: **`onnxruntime`**, não o conversor. Erro de 1.0 contra
    `predict_proba` na 1.27.0, 9.5e-08 na 1.28.0. O piso do pacote é
    `onnxruntime>=1.29.0` — acima da 1.28.0 que corrigiu o defeito —, e o
    export ainda avisa se encontrar um runtime antigo instalado à força.

## O que otimizar de verdade (medido)

Rodei os estágios em florestas reais de 10 a 300 árvores, exportadas do
scikit-learn. Três dos quatro não pagam:

| Estágio | 10 árvores | 50 árvores | 300 árvores |
| --- | --- | --- | --- |
| `.onnx` exportado | 381 KB | 1.955 KB | 12.061 KB |
| Otimização de grafo | 381 KB | 1.955 KB | 12.061 KB |
| Conversão `.ort` | 878 KB | 4.497 KB | 26.970 KB |
| **gzip** | **51 KB** | **226 KB** | **1.266 KB** |

- **Otimizar grafo não muda nada** (0,1 KB): operadores `ai.onnx.ml` são nós
  únicos, não há o que fundir.
- **`.ort` mais que dobra**, em toda escala. É formato de carregamento, não
  de compressão.
- **Quantização int8 não se aplica**: parâmetros de árvore e de linear são
  atributos de nó, não tensores.
- **gzip leva a 10-13%** e custa um header `Content-Encoding`.

Por isso `edge_pipeline` roda export → verify → baseline → manifest + gzip, e
só. Use `edge_bundle` quando quiser ver esses estágios medidos no **seu**
modelo em vez de confiar na tabela.

### O tamanho se decide antes de exportar

O estimador é o lever, não o pós-processamento. Floresta de 50 árvores, 20
features, 3 classes, acurácia em teste separado:

| `max_depth` | Tamanho | Acurácia | 1 linha |
| --- | --- | --- | --- |
| 3 | 36 KB | 0,797 | 0,0073 ms |
| 6 | 257 KB | 0,881 | 0,0075 ms |
| 12 | 1.275 KB | 0,918 | 0,0078 ms |
| sem limite | 1.444 KB | 0,922 | 0,0079 ms |

`max_depth=6` cabe em 1/5,6 do espaço por 4 pontos de acurácia. E repare na
última coluna: **latência não é o que você está trocando** — ela mal se move.
Na borda o que dói é byte, não milissegundo.

Mesma lição no número de árvores: 10 → 300 árvores multiplica o arquivo por
32 (381 KB → 12 MB) e a latência por 2,7 (0,0073 → 0,0199 ms/linha).

!!! tip "Entrada: passe array, não lista de listas"
    Medido em 1000 linhas: `float32` 2,65 ms, `float64` 2,66 ms (converter
    não custa nada mensurável), lista de listas do Python 2,99 ms. Só o
    último aparece, e em ~12%.
