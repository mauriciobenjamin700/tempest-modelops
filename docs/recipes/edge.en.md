---
description: "Use to serve the model at the edge on GPU or over HTTP and swap it without a redeploy; covers the edge bundle with its manifest and what is worth optimizing, measured."
---

# Serve at the edge and publish the bundle

Use to serve the model (with a GPU or over HTTP), swap it without a redeploy, publish the edge bundle and know what is worth optimizing.

## Serving the model on the device

Exporting produces the file. This is everything between that file and an
answer — code every consumer rewrites identically and gets wrong the same
way.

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

The predictor resolves what you would otherwise resolve by hand: **which
input is the input** (the name is not constant across exporters), **which
output is a label and which is a score** (indexing `[1]` works until you
serve a regressor), dtype coercion, and the warm-up — the first call pays
for allocation and kernel selection.

!!! danger "Threads: the rule is the shape of the workload, not the size of the device"
    The default here is `intra_op_threads=1`, and the reason is not the
    obvious one. It is not that threads "hurt on a small device" — it is
    that in a service with N concurrent requests, per-request threads
    oversubscribe the CPU and **every** request gets slower.

    Measured on a 12-core machine, a 300-tree forest over 20 features:

    | Threads | 1 row | 1000 rows |
    | --- | --- | --- |
    | 1 | 0.019 ms | 16.6 ms |
    | 2 | 0.013 ms | 8.2 ms |
    | 4 | 0.012 ms | 4.2 ms |
    | 8 | 0.010 ms | 2.3 ms |

    A batch scales nearly linearly. A small graph does not: the same
    measurement on a logistic regression gave 0.213 ms for 1000 rows at one
    thread and 0.214 ms at eight — there is no work to split.

    So: **a batch or a large ensemble wants threads**; one row at a time on
    a small graph does not care; a service serving many callers at once
    wants this default. Measure on the target device:

    ```python
    from tempest_modelops import benchmark_onnx

    profile = benchmark_onnx("dist/classifier.onnx", n_repetitions=200)
    print(profile.runtime.latency_ms_median)
    ```

### With a GPU

```python
from tempest_modelops import OnnxPredictor


predictor = OnnxPredictor(
    "dist/classifier.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
print(predictor.info.providers)
```

!!! warning "Always include the CPU fallback"
    Without it, a driver problem becomes a failed load rather than a slower
    answer. And check `info.providers`: ONNX Runtime **falls back to CPU
    silently**, so the device you believe is on the GPU may not be.

### Swapping the model without stopping

`reload` builds **and warms up** the new session (one throwaway inference)
before dropping the old one:

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from tempest_modelops import (
    OnnxPredictor,
    PredictionMonitor,
    export_sklearn_to_onnx,
)

X, y = load_iris(return_X_y=True)
fresh = LogisticRegression(max_iter=1000).fit(X, y)
export_sklearn_to_onnx(fresh, X[:10], "dist/classifier-v2.onnx")

predictor = OnnxPredictor("dist/classifier.onnx")
monitor = PredictionMonitor(model_version="v1")

predictor.reload("dist/classifier-v2.onnx")
monitor.reset(model_version="v2")
print(predictor.path)  # dist/classifier-v2.onnx
print(monitor.report().model_version)  # v2
```

The monitor does not know that the model changed. `reset(model_version=...)`
drops the numbers of the previous one and changes the name in the reports;
`reset()` alone keeps the name, and `v2` would be reported as `v1`.

`reload` loads the file it receives without comparing it with any digest. When
the file was downloaded, check its SHA-256 before calling, or publish the
[edge package](#the-edge-package-one-directory-two-runtimes) and load the new
version with `load_edge_package`, which checks it and brings the new model's
baseline along.

!!! check "A bad rollout degrades to the previous version, never to nothing"
    A corrupt file, or one that loads but cannot answer the input its own
    graph declares, makes `reload` raise and leaves the predictor serving the
    previous model (`tests/modelops/test_serving.py`).

### Serving over HTTP

`OnnxPredictor` knows no framework: call `predict` from the view or route you
already have. It takes any number of rows, converts them and answers them whole
in memory, so check how many the request brings **before** calling:

```python
from tempest_modelops import OnnxPredictor

MAX_ROWS = 10_000

predictor = OnnxPredictor("dist/classifier.onnx")


def predict_view(rows: list[list[float]]) -> tuple[int, dict[str, object]]:
    """Return the status and the body of the response."""
    if len(rows) > MAX_ROWS:
        return 422, {"detail": f"at most {MAX_ROWS} rows, got {len(rows)}"}
    try:
        result = predictor.predict(rows)
    except ValueError as error:
        return 422, {"detail": str(error)}
    return 200, {"labels": result.labels, "probabilities": result.probabilities}


flower = [5.1, 3.5, 1.4, 0.2]
print(predict_view([flower])[0])  # 200
print(predict_view([flower[:2]])[0])  # 422
print(predict_view([flower] * 10_001)[0])  # 422
```

The `ValueError` is a request with the wrong width, or with text where a number
goes: the client's mistake, not a `500`. The call is synchronous and holds the
thread, so in an async route hand it to one with `asyncio.to_thread`.

For FastAPI, the ready-made router (`make_prediction_router`) is in
[`tempest-fastapi-sdk`](https://mauriciobenjamin700.github.io/tempest-fastapi-sdk/en/recipes/modelops/edge/).
It takes care of three things that, outside it, are up to you:

- **The number of rows.** The router answers `422` above 10,000, a limit you
  change with `max_rows=`.
- **The model's path.** `predictor.info.path` has the folders of your server.
  The router sends only the file name out, and so should you:
  `Path(predictor.info.path).name`.
- **The digest.** When the version comes from the `ArtifactRegistry` and its row
  has a `sha256`, the router's source compares the download with it before the
  `reload`.

## The edge package: one directory, two runtimes

`edge_bundle` answers "what does each optimisation stage cost on my model".
The next question is: **what do I actually publish, and how does the thing
running it know what it got.**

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

The version is the start of the SHA-256 of the `.onnx`: same content, same
version. The converter writes its own version into the file, so updating
`skl2onnx` changes the version of the same model: the one above comes from
1.21.0, and 1.20.0 gave `55a78cb2a1d4`. To choose the name, pass
`version="v3"`.

`feature_names` needs one name per graph column. Passing five names for
iris's four raises before anything is published:
`ValueError: 5 feature names for a model of 4 features: the manifest would
record a column order no reader can apply.`

Four files come out, and you publish the whole directory:

```text
dist/risk/
├── risk.onnx          the graph
├── risk.onnx.gz       the same, at 10-13% of the size
├── baseline.json      drift reference, taken from training
└── manifest.json      the contract
```

They change together. `edge_pipeline` builds them in a hidden folder inside
`dist/risk/` and moves them into place only after the checks, the graph first
and the manifest last. A build that raises leaves the published package as it
was.

!!! note "In the middle of the exchange"
    Between the first rename and the last, the folder holds the new graph and
    the old manifest. Whoever loads in that instant, or after a process killed
    there, gets the digest error of `load_edge_package`: load again, or build
    again.

### Why a manifest

A published model is never one file. Whoever runs it needs the **column
order** that produced the training, the classes it can answer, the digest to
know the download arrived whole, and the version to know whether it already
has this one.

Without a manifest all of that lives in a wiki page that goes stale — and
the failure is silent: a model served with two columns swapped answers
confidently and wrongly.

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

One line gives you a predictor plus a monitor already wired to the package's
baseline, with the version stamped onto every report. To swap the version, load
the new package the same way: the three change together. `manifest.json` is
plain JSON and carries a `schema_version`: the same directory is served as
static assets to
[`tempest-react-sdk/tabular`](https://mauriciobenjamin700.github.io/tempest-react-sdk/en/tabular/),
which reads the same file in the browser.

!!! check "A truncated download fails as a digest mismatch, not as a parse error"
    `load_edge_package` checks the SHA-256 before loading. Half a model
    becomes a message that says so — instead of a protobuf error, or worse,
    nothing.

    It also refuses a manifest whose `schema_version` is newer than the one it
    knows, and one that names a file outside the folder. A manifest without a
    digest, or one whose `baseline.json` did not come along, loads with a
    `UserWarning`: the model was not checked, or drift will not be measured.

!!! danger "An export that does not reproduce the estimator does not pass"
    The pipeline verifies against the estimator's own predictions and
    **raises** when they disagree. It is the one outcome it refuses to let
    through quietly: a **binary** tree classifier used to answer wrongly —
    the probability came back as a score in `[-1, 1]` — while the graph ran
    smoothly regardless. Measured with `skl2onnx` 1.20.0, `sklearn` 1.9.0
    and `onnx` 1.22.0 held fixed and only the runtime moving, the culprit
    was clear: **`onnxruntime`**, not the converter. Error of 1.0 against
    `predict_proba` on 1.27.0, 9.5e-08 on 1.28.0. The package's floor is
    `onnxruntime>=1.29.0` — above the 1.28.0 that fixed the defect — and
    the export still warns if it finds an older runtime force-installed.

## What is actually worth optimising (measured)

I ran the stages on real forests of 10 to 300 trees exported from
scikit-learn. Three of the four do not pay:

| Stage | 10 trees | 50 trees | 300 trees |
| --- | --- | --- | --- |
| Exported `.onnx` | 381 KB | 1,955 KB | 12,061 KB |
| Graph optimisation | 381 KB | 1,955 KB | 12,061 KB |
| `.ort` conversion | 878 KB | 4,497 KB | 26,970 KB |
| **gzip** | **51 KB** | **226 KB** | **1,266 KB** |

- **Graph optimisation changes nothing** (0.1 KB): `ai.onnx.ml` operators
  are single nodes, there is nothing to fuse.
- **`.ort` more than doubles it**, at every scale. It is a loading format,
  not a compression one.
- **int8 quantisation does not apply**: tree and linear parameters are node
  attributes, not tensors.
- **gzip takes it to 10-13%** and costs one `Content-Encoding` header.

That is why `edge_pipeline` runs export → verify → baseline → manifest +
gzip, and nothing else. Use `edge_bundle` when you want those stages
measured on **your** model rather than trusting the table.

### Size is decided before you export

The estimator is the lever, not the post-processing. A 50-tree forest over
20 features, 3 classes, accuracy on a held-out test set:

| `max_depth` | Size | Accuracy | 1 row |
| --- | --- | --- | --- |
| 3 | 36 KB | 0.797 | 0.0073 ms |
| 6 | 257 KB | 0.881 | 0.0075 ms |
| 12 | 1,275 KB | 0.918 | 0.0078 ms |
| unlimited | 1,444 KB | 0.922 | 0.0079 ms |

`max_depth=6` fits in 1/5.6 of the space for 4 points of accuracy. And look
at the last column: **latency is not what you are trading** — it barely
moves. On the edge the cost is bytes, not milliseconds.

Same lesson in the tree count: 10 → 300 trees multiplies the file by 32
(381 KB → 12 MB) and the latency by 2.7 (0.0073 → 0.0199 ms/row).

!!! tip "Input: pass an array, not a list of lists"
    Measured over 1000 rows: `float32` 2.65 ms, `float64` 2.66 ms (the
    conversion costs nothing measurable), Python list-of-lists 2.99 ms. Only
    the last one shows up, and by ~12%.
