# CLAUDE.md — tempest-modelops

Pacote PyPI público com o **núcleo de modelops** do `tempest-fastapi-sdk`
(`tempest_fastapi_sdk.modelops`), sem framework (issue #1238 do SDK). Segue as
regras do SDK — leia o `CLAUDE.md`, o `tests/CLAUDE.md` e o `docs/CLAUDE.md` do
repositório `tempest-fastapi-sdk` — e o global. Aqui fica só o que difere.
Irmãos que saíram do SDK do mesmo jeito: `tempest-common`, `tempest-geo` e
`tempest-agents`.

## O que é diferente do SDK

- **Nenhum import de framework, nem dentro de função.** Nada de `fastapi`,
  `starlette`, `sqlalchemy`, `alembic` ou `tempest_fastapi_sdk`. Guard:
  `tests/test_no_framework_import_guard.py` (subprocesso que recusa o import de
  cada módulo e varredura AST dos corpos de função).
- **A raiz importa sem extra nenhum.** Dependência pesada (numpy, onnx,
  onnxruntime, torch, skl2onnx...) é resolvida dentro da função que precisa
  dela, e a ausência levanta `ImportError` nomeando o extra **deste** pacote. O
  mesmo guard recusa as pesadas ao importar cada módulo.
- **Os nomes públicos são os do SDK**, e o SDK vai reexportar os mesmos
  objetos. Renomear aqui quebra o SDK: trate como quebra de API.
- **O que é borda fica no SDK:** `modelops/router.py` e a CLI `tempest model`.
- **`HardwareInfo` e `probe_hardware` vêm do `tempest-agents`**, `BaseSchema` e
  `BaseStrEnum` do `tempest-common`. Nada disso é copiado para cá.
- **`manifest.json` é contrato com o `tempest-react-sdk/tabular`**, e o formato
  TMC1 (`compact`), com ele e com o `tempestweb`. Mudou campo ou layout? Suba
  `MANIFEST_SCHEMA_VERSION`/`COMPACT_SCHEMA_VERSION` e coordene com os dois.

## Docs

Os blocos `python` de uma página rodam em ordem, numa pasta que
`tests/_docs_sandbox.py` preenche com os arquivos que o leitor teria
(`models/classify.onnx`, `artifacts/risk.pkl`...), e passam `mypy --strict`
(`tests/test_docs_examples_guard.py`). Exemplo que cita arquivo novo ganha a
fixture lá; `# docs-example: skip (<motivo>)` é o último recurso, e a lista dos
pulados é fixada em teste.

## Torch no lock

O `uv.lock` fixa o torch 2.14.1. Com o 2.16.0, `python -c "import torch;
torch.cuda.is_available()"` termina com segfault (código 139) num Linux x86_64
sob WSL2, medido em 2026-12-24, e derruba todo teste que chama
`probe_hardware`. Antes de um `uv lock --upgrade`, repita esse comando.

## Release

Igual ao `tempest-geo`, local: `make release VERSION=X.Y.Z SUBJECT="..."` →
`git push origin main && git push origin vX.Y.Z` → `make publish VERSION=X.Y.Z`
→ `make docs-deploy`. O `make publish` pede o token do PyPI e se recusa a rodar
com um exportado no ambiente. Sem `.github/workflows/`
(`tests/test_release_flow_guard.py`).

O repositório é público: o sdist não leva este arquivo, o `pyproject.toml` não
traz e-mail de autor e nenhum texto cita caminho da máquina de quem escreveu
(`tests/test_packaging_guard.py`).
