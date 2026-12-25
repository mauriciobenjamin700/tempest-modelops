---
description: "Para quem usa tempest_fastapi_sdk.modelops: o de-para de imports e extras, o que mudou e o que ficou no SDK (router e linha de comando)."
---

# Vindo do tempest-fastapi-sdk

O núcleo de `tempest_fastapi_sdk.modelops` mora aqui. O desenho é o SDK
depender deste pacote e continuar exportando os mesmos nomes, então um serviço
que já o usa não muda nenhum import. O comportamento muda nos pontos de
[O que mudou](#o-que-mudou). Instale o `tempest-modelops` direto quando o
projeto não é FastAPI.

| No SDK | Aqui |
| --- | --- |
| `from tempest_fastapi_sdk.modelops import X` | `from tempest_modelops import X` |
| `tempest_fastapi_sdk.modelops.<módulo>` | `tempest_modelops.<módulo>` |
| extra `[modelops]` | `[modelops]` |
| extra `[modelops-onnx]` | `[onnx]` |
| extra `[modelops-sklearn]` | `[sklearn]` |
| extra `[modelops-compose]` | `[compose]` |
| extra `[prometheus]` | `[prometheus]` |

## O que ficou no SDK

- O router, que precisa do FastAPI: `make_prediction_router`,
  `RegistryModelSource`, `PredictRequestSchema`, `PredictResponseSchema` e
  `DEFAULT_MAX_PREDICT_ROWS`, o limite de linhas dele.
- A linha de comando `tempest model`.

## O que mudou

- `EdgeManifest.sdk_version` grava a versão do `tempest-modelops`. O nome do
  campo é o mesmo, porque o `tempest-react-sdk/tabular` lê o mesmo arquivo.
- As mensagens de dependência ausente trazem o comando com o extra deste pacote
  e, entre parênteses, o do SDK que instala o mesmo.
- **Um export que passava pode ser recusado.** A verificação compara o grafo com
  o que o estimador responde para as suas linhas, antes de arredondá-las para
  `float32`. O caso comum é o `HistGradientBoosting` treinado em `float64`:
  [Quando a verificação recusa](recipes/sklearn.md#quando-a-verificacao-recusa)
  mostra o que fazer.
- **Um regressor de valor alto passa a ser aceito.** A `tolerance` é absoluta
  até 1 e relativa ao valor esperado acima disso.
- `edge_pipeline` que recusa um modelo deixa o pacote publicado como estava.
- `TensorSpec.dtype` do `analyze_onnx` é `"tensor(float)"`, e não `"1"`. O
  tamanho de um modelo com os pesos em outro arquivo conta os dois.
- `from tempest_modelops import *` não traz `fuse_detect_classify`: importe pelo
  nome.

O [CHANGELOG](https://github.com/mauriciobenjamin700/tempest-modelops/blob/main/CHANGELOG.md)
tem a lista inteira.
