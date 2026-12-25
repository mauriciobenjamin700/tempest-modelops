---
description: "For users of tempest_fastapi_sdk.modelops: the import and extra mapping, what changed and what stayed in the SDK (router and command line)."
---

# Coming from tempest-fastapi-sdk

The core of `tempest_fastapi_sdk.modelops` lives here. The design is for the SDK
to depend on this package and keep exporting the same names, so a service that
already uses it changes no import. The behaviour changes in the points of
[What changed](#what-changed). Install `tempest-modelops` directly when the
project is not FastAPI.

| In the SDK | Here |
| --- | --- |
| `from tempest_fastapi_sdk.modelops import X` | `from tempest_modelops import X` |
| `tempest_fastapi_sdk.modelops.<module>` | `tempest_modelops.<module>` |
| extra `[modelops]` | `[modelops]` |
| extra `[modelops-onnx]` | `[onnx]` |
| extra `[modelops-sklearn]` | `[sklearn]` |
| extra `[modelops-compose]` | `[compose]` |
| extra `[prometheus]` | `[prometheus]` |

## What stayed in the SDK

- The router, which needs FastAPI: `make_prediction_router`,
  `RegistryModelSource`, `PredictRequestSchema`, `PredictResponseSchema` and
  `DEFAULT_MAX_PREDICT_ROWS`, its row limit.
- The `tempest model` command line.

## What changed

- `EdgeManifest.sdk_version` records the `tempest-modelops` version. The field
  keeps its name because `tempest-react-sdk/tabular` reads the same file.
- Missing-dependency messages give the command with the extra of this package
  and, in parentheses, the SDK extra that installs the same.
- **An export that passed may be refused.** The verification compares the graph
  with what the estimator answers for your rows, before rounding them to
  `float32`. The common case is a `HistGradientBoosting` fitted in `float64`:
  [When the check refuses](recipes/sklearn.md#when-the-check-refuses)
  shows what to do.
- **A regressor of large values is now accepted.** `tolerance` is absolute up to
  1 and relative to the expected value above that.
- An `edge_pipeline` that refuses a model leaves the published package as it
  was.
- `TensorSpec.dtype` from `analyze_onnx` is `"tensor(float)"`, not `"1"`. The
  size of a model with its weights in another file counts both.
- `from tempest_modelops import *` does not bring `fuse_detect_classify`: import
  it by name.

The [CHANGELOG](https://github.com/mauriciobenjamin700/tempest-modelops/blob/main/CHANGELOG.md)
has the whole list.
