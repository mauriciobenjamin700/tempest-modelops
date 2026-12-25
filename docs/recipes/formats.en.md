---
description: "Use to fuse a detector and a classifier into one `.onnx`, convert to `.ort`, optimize the graph and inspect without running; covers the PyTorch export and the report as JSON."
---

# Fuse, `.ort` and inspect

Use to fuse a detector and a classifier, export from PyTorch, convert `.onnx` to `.ort`, inspect without running and keep the report as JSON.

## Fusing a detector and a classifier

The rest of this page is the life cycle of **one** model. Composing
**two** is a different job, and the one this step covers: a detector at
640 finding the objects, a classifier at 224 judging each crop, and a
single `.onnx` that runs both.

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

Serving the resulting file is the
[Computer vision](https://mauriciobenjamin700.github.io/ort-vision-sdk/)
recipe, with `DetectClassify`.

!!! info "Why `onnx.compose.merge_models` does not do this"
    Between the two stages sits a **dynamic** crop: how many boxes there
    are, and where, is known only once the detector has run. Two graphs do
    not concatenate across that. The bridge is `RoiAlign`, and assembling
    it is exactly what `fuse_detect_classify` does.

!!! note "Two extras, because they are two machines"
    Fusing needs `[compose]` (which brings `onnx`); serving the
    fused graph needs only `ort-vision-sdk`. The production service never
    imports `onnx`.

    ```bash
    uv add "tempest-modelops[compose]"   # on the build machine
    uv add ort-vision-sdk                # in the service
    ```

!!! tip "It is a re-export, not a wrapper"
    `fuse_detect_classify` is `ort-vision-sdk`'s own symbol, re-exported
    lazily — touching the name imports the library and raises an
    `ImportError` naming the extra when it is missing. Its parameters are
    **not a fixed set**: measured, 18 at `ort-vision-sdk` 0.8.0 and 19 from
    0.9.0, which brought `normalization`, to 0.13.0. A wrapper written
    before 0.9.0 would have silently dropped that argument — so the
    signature you call is always theirs.

## Shipping to the edge: `.onnx` to `.ort`

`.ort` is ONNX Runtime's own serialized format. It matters on mobile and
embedded for two reasons: the graph optimizations are already applied, so
start-up does not pay for them, and the conversion emits a
`.required_operators.config` listing exactly which kernels the model uses —
feed that to a minimal ONNX Runtime build and the binary drops from tens of
megabytes to a few.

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

| Parameter | Effect |
| --- | --- |
| `optimization_style` | `FIXED` bakes the optimizations in (smallest, fastest to load — the mobile default); `RUNTIME` keeps the graph re-optimizable on the device. |
| `target_platform` | `"amd64"` or `"arm"` — restricts to optimizations valid there. Set it whenever the converting machine and the target differ, which for a mobile build is always. |
| `enable_type_reduction` | Also records **which data types** each operator needs, so a minimal build can drop unused implementations. |

Pass a directory instead of a file and the conversion is recursive, giving
you one `ExportResult` per `.ort` written.

### Coming from PyTorch

Besides torch, the export needs `onnxscript`: `uv add onnxscript`.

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

!!! warning "The model is two files"
    Torch's exporter moves the weights out of the graph, to
    `linear.onnx.data`. ONNX Runtime does not load `linear.onnx` without it:
    copy `output_path` **and** `extra_files` to the same folder.
    `output_size_mb` counts both. Measured with torch 2.14.1
    (`tests/modelops/test_export.py`).

!!! tip "Keep fixed whatever can stay fixed"
    A fixed dimension lets the runtime pick faster kernels. Only declare in
    `dynamic_axes` what genuinely has to vary.

!!! note "Opset is compatibility, not capability"
    A newer opset is more expressive; an older one is more portable. Mobile
    runtimes and third-party converters tend to lag, and `12` is still the
    safest floor for those.

    What you ask for may not be what you get. Torch's exporter writes 18 and
    converts down, and a model with an operator that the older opset cannot
    express, such as a resize with `antialias=True`, stays at 18.
    `result.opset` is the one in the file: compare it before publishing.

### Optimizing the graph without leaving `.onnx`

When `.ort` is not an option but start-up hurts, the same fusions can be
persisted into an `.onnx`:

```python
from tempest_modelops import optimize_onnx_graph

result = optimize_onnx_graph(
    "models/classify.onnx",
    "models/classify.opt.onnx",
)
print(result.size_ratio)
```

A model with its weights in another file, as a torch export is, comes out the
same way: `result.extra_files` names the file to ship with it.

!!! warning "An optimized graph is provider-specific"
    A model fused for CUDA can be slower — or fail to load — on a CPU-only
    host. Optimize per target.

## Inspecting without running

`analyze_onnx` reads the artifact and nothing else: instant, and it gives
the same number on any machine — which is what makes it the right thing to
quote next to a latency figure, which is comparable across no machines at
all.

```python
from tempest_modelops import analyze_onnx

metrics = analyze_onnx("models/classify.onnx")
print(metrics.n_parameters, metrics.disk_size_mb, metrics.opset)
for spec in metrics.inputs:
    print(spec.name, spec.shape, spec.dtype)
```

Parameters are summed from the initializer dimensions rather than from the
data — a multi-gigabyte model is inspected without loading a single weight.

The type comes out the way ONNX Runtime spells it, `tensor(float)`. A dimension
to which the graph gives neither a size nor a name comes out as `"?"`: that is
the batch of a model exported from scikit-learn.

`analyze_ort` reads the size, the inputs and the outputs of an `.ort`, spelled
the same way. The serialized format does not expose the initializer table, and
the session does not tell the opset: `n_parameters` stays `0` and `opset`,
`None`. Analyze the source `.onnx` when you need them.

## The report as JSON

`BenchmarkReport` is a Pydantic schema, with `None` instead of `NaN`
precisely so it can become JSON: `report.model_dump_json()` is your API's
response or your CI's artifact.

!!! warning "Benchmarking is CPU-bound and slow"
    Do not leave it behind an open endpoint: it holds the worker for seconds
    and distorts everyone's latency. Run it on a queue and return the saved
    report.

!!! info "The command line is in `tempest-fastapi-sdk`"
    `tempest model analyze`, `bench`, `export-ort`, `optimize`, `quantize`
    and `hardware` call the functions on this page and ship with
    `tempest-fastapi-sdk[cli]`. This package installs no command.
