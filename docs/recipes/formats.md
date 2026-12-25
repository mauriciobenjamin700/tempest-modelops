---
description: "Use para fundir detector e classificador num `.onnx`, converter para `.ort`, otimizar o grafo e inspecionar sem executar; contém a exportação do PyTorch e o relatório em JSON."
---

# Fundir, `.ort` e inspecionar

Use para fundir detector e classificador, exportar do PyTorch, converter `.onnx` em `.ort`, inspecionar sem executar e guardar o relatório em JSON.

## Fundir detector e classificador

O resto desta página é o ciclo de vida de **um** modelo. Compor **dois** é
outro trabalho, e o que este passo cobre: um detector a 640 achando os
objetos, um classificador a 224 julgando cada recorte, e um `.onnx` só que
roda os dois.

```python
# docs-example: skip (needs a trained detector)
from pathlib import Path

from tempest_modelops import fuse_detect_classify

fused: Path = Path("dist/fused.onnx")
fuse_detect_classify(
    "detector.onnx",
    "classifier.onnx",
    fused,
    conf_threshold=0.25,
    max_detections=20,
)
```

Servir o arquivo resultante é a receita
[Visão computacional](https://mauriciobenjamin700.github.io/ort-vision-sdk/),
com `DetectClassify`.

!!! info "Por que `onnx.compose.merge_models` não resolve"
    Entre os dois estágios existe um recorte **dinâmico**: quantas caixas
    há, e onde, só se sabe depois que o detector rodou. Dois grafos não se
    concatenam através disso. A ponte é `RoiAlign`, e montá-la é
    exatamente o que `fuse_detect_classify` faz.

!!! note "Dois extras, porque são duas máquinas"
    Fundir precisa de `[compose]` (que traz `onnx`); servir o
    grafo fundido precisa só de `ort-vision-sdk`. O serviço em produção nunca
    importa `onnx`.

    ```bash
    uv add "tempest-modelops[compose]"   # na máquina de build
    uv add ort-vision-sdk                # no serviço
    ```

!!! tip "É re-export, não wrapper"
    `fuse_detect_classify` é o símbolo do `ort-vision-sdk`, re-exportado
    lazy — tocar o nome importa a lib e levanta um `ImportError` nomeando
    o extra quando ela falta. A lista de parâmetros **não é fixa**: medido,
    são 18 no `ort-vision-sdk` 0.8.0 e 19 da 0.9.0, que trouxe o
    `normalization`, até a 0.13.0. Um wrapper escrito antes da 0.9.0 teria
    engolido esse argumento em silêncio — por isso a assinatura que você
    chama é sempre a de lá.

## Levar pro edge: `.onnx` para `.ort`

`.ort` é o formato serializado do próprio ONNX Runtime. Importa em mobile e
embarcado por dois motivos: as otimizações de grafo já vêm aplicadas, então
o start-up não paga por elas, e a conversão emite um
`.required_operators.config` listando exatamente quais kernels o modelo
usa — alimente isso num build mínimo do ONNX Runtime e o binário cai de
dezenas de megabytes para poucos.

```python
from tempest_modelops import export_onnx_to_ort

results = export_onnx_to_ort(
    "models/classify.int8.onnx",
    "dist/mobile",
    target_platform="arm",
    enable_type_reduction=True,
)
for result in results:
    print(result.output_path, result.output_size_mb)
    print(result.extra_files)
```

| Parâmetro | Efeito |
| --- | --- |
| `optimization_style` | `FIXED` cozinha as otimizações no arquivo (menor, carrega mais rápido — o default de mobile); `RUNTIME` deixa o grafo re-otimizável no dispositivo. |
| `target_platform` | `"amd64"` ou `"arm"` — restringe às otimizações válidas naquela plataforma. Defina sempre que a máquina que converte e o alvo diferem, o que num build mobile é sempre. |
| `enable_type_reduction` | Registra também **quais tipos** cada operador precisa, para o build mínimo descartar implementações não usadas. |

Passando um diretório em vez de um arquivo, a conversão é recursiva e você
recebe um `ExportResult` por `.ort` escrito.

### Saindo do PyTorch

Além do torch, a exportação precisa do `onnxscript`: `uv add onnxscript`.

```python
import torch

from tempest_modelops import export_torch_to_onnx

result = export_torch_to_onnx(
    torch.nn.Linear(128, 10),
    "models/linear.onnx",
    example_input=torch.randn(1, 128),
    opset=17,
    input_names=["features"],
    output_names=["logits"],
    dynamic_axes={"features": {0: "batch"}},
)
print(result.opset, result.output_size_mb)
print(result.extra_files)  # ['models/linear.onnx.data']
```

!!! warning "O modelo são dois arquivos"
    O exportador do torch tira os pesos do grafo e os põe em
    `linear.onnx.data`. O ONNX Runtime não carrega o `linear.onnx` sem ele:
    copie o `output_path` **e** os `extra_files` para a mesma pasta. O
    `output_size_mb` conta os dois. Medido com o torch 2.14.1
    (`tests/modelops/test_export.py`).

!!! tip "Deixe fixo o que puder ficar fixo"
    Dimensão fixa deixa o runtime escolher kernels mais rápidos. Só declare
    em `dynamic_axes` o que precisa mesmo variar.

!!! note "Opset é compatibilidade, não recurso"
    Opset mais novo é mais expressivo; mais velho é mais portável. Runtimes
    mobile e conversores de terceiros costumam ficar para trás, e `12` segue
    sendo o piso mais seguro para esses.

    O que você pede pode não ser o que sai. O exportador do torch escreve em 18
    e converte para baixo, e um modelo com operador que o opset antigo não sabe
    expressar, como um redimensionamento com `antialias=True`, fica em 18. O
    `result.opset` é o do arquivo: compare antes de publicar.

### Otimizar o grafo sem sair de `.onnx`

Quando `.ort` não é uma opção mas o start-up dói, dá pra persistir as
mesmas fusões num `.onnx`:

```python
from tempest_modelops import optimize_onnx_graph

result = optimize_onnx_graph(
    "models/classify.onnx",
    "models/classify.opt.onnx",
)
print(result.size_ratio)
```

Um modelo com os pesos em outro arquivo, como o que sai do torch, continua
assim: `result.extra_files` diz qual arquivo vai junto.

!!! warning "Grafo otimizado é específico do provider"
    Um modelo fundido para CUDA pode ficar mais lento — ou não carregar —
    num host só de CPU. Otimize por alvo.

## Inspecionar sem executar

`analyze_onnx` lê o artefato e nada mais: instantâneo, e dá o mesmo número
em qualquer máquina — o que faz dele a coisa certa pra citar ao lado de uma
latência, que não é comparável entre máquinas nenhuma.

```python
from tempest_modelops import analyze_onnx

metrics = analyze_onnx("models/classify.onnx")
print(metrics.n_parameters, metrics.disk_size_mb, metrics.opset)
for spec in metrics.inputs:
    print(spec.name, spec.shape, spec.dtype)
```

Os parâmetros são somados a partir das dimensões dos inicializadores, não
dos dados — um modelo de vários gigabytes é inspecionado sem carregar um
único peso.

O tipo sai como o ONNX Runtime escreve, `tensor(float)`. Dimensão a que o grafo
não dá tamanho nem nome sai como `"?"`: é o lote de um modelo exportado do
scikit-learn.

`analyze_ort` lê o tamanho, as entradas e as saídas de um `.ort`, escritas do
mesmo jeito. O formato serializado não expõe a tabela de inicializadores, e a
sessão não informa o opset: `n_parameters` fica em `0` e `opset`, em `None`.
Analise o `.onnx` de origem quando precisar deles.

## O relatório como JSON

`BenchmarkReport` é um schema Pydantic, com `None` em vez de `NaN`
justamente para poder virar JSON: `report.model_dump_json()` é a resposta da
sua API ou o artefato do seu CI.

!!! warning "Benchmark é CPU-bound e demorado"
    Não o deixe atrás de um endpoint aberto: ele ocupa o worker por segundos
    e distorce a latência de todo mundo. Rode numa fila e devolva o
    relatório salvo.

!!! info "A linha de comando está no `tempest-fastapi-sdk`"
    `tempest model analyze`, `bench`, `export-ort`, `optimize`, `quantize` e
    `hardware` chamam as funções desta página e vêm com
    `tempest-fastapi-sdk[cli]`. Este pacote não instala comando nenhum.
