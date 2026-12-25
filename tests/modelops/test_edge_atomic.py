"""A failed build must leave the package that was there exactly as it was.

``edge_pipeline`` used to write the graph into the package folder before
checking it. A refusal over a good package replaced the model and kept the old
manifest, so the version in production stopped loading.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tempest_modelops import _fs
from tempest_modelops import edge as edge_module
from tempest_modelops.compact import UnsupportedEstimatorError
from tempest_modelops.edge import (
    MANIFEST_FILENAME,
    edge_pipeline,
    load_edge_package,
    read_manifest,
)
from tempest_modelops.pickled import edge_pipeline_from_pickle

pytest.importorskip("sklearn")
pytest.importorskip("skl2onnx")
pytest.importorskip("onnxruntime")
joblib = pytest.importorskip("joblib")


@pytest.fixture
def iris() -> tuple[Any, Any]:
    """Return the iris rows and labels."""
    from sklearn.datasets import load_iris

    features, target = load_iris(return_X_y=True)
    return features, target


@pytest.fixture
def newer(iris: tuple[Any, Any]) -> Any:
    """Return a model other than the published one, so the bytes differ."""
    from sklearn.linear_model import LogisticRegression

    features, target = iris
    return LogisticRegression(max_iter=1000).fit(features, (target + 1) % 3)


@pytest.fixture
def published(tmp_path: Path, iris: tuple[Any, Any]) -> Path:
    """Return the folder of a complete, loadable v1 package."""
    from sklearn.linear_model import LogisticRegression

    features, target = iris
    model = LogisticRegression(max_iter=1000).fit(features, target)
    package = edge_pipeline(
        model,
        features,
        tmp_path / "risk",
        name="risk",
        version="v1",
        labels=target,
        compact=True,
    )
    return Path(package.directory)


def contents(folder: Path) -> dict[str, bytes]:
    """Return every path under ``folder`` and what each file holds.

    Args:
        folder (Path): The package folder.

    Returns:
        dict[str, bytes]: Relative path to bytes; a directory holds ``b""``.
    """
    return {
        str(path.relative_to(folder)): b"" if path.is_dir() else path.read_bytes()
        for path in folder.rglob("*")
    }


class TestRefusedBuild:
    def test_a_failed_check_keeps_the_previous_package(
        self,
        published: Path,
        newer: Any,
        iris: tuple[Any, Any],
    ) -> None:
        features, target = iris
        before = contents(published)

        with pytest.raises(ValueError, match="does not reproduce"):
            edge_pipeline(
                newer,
                features,
                published,
                name="risk",
                labels=target,
                tolerance=-1.0,
            )

        assert contents(published) == before
        assert load_edge_package(published).manifest.version == "v1"

    def test_a_wrong_name_count_keeps_the_previous_package(
        self,
        published: Path,
        newer: Any,
        iris: tuple[Any, Any],
    ) -> None:
        features, _target = iris
        before = contents(published)

        with pytest.raises(ValueError, match="feature names"):
            edge_pipeline(
                newer,
                features,
                published,
                name="risk",
                feature_names=["only one"],
            )

        assert contents(published) == before

    def test_a_missing_compact_form_keeps_the_previous_package(
        self,
        published: Path,
        iris: tuple[Any, Any],
    ) -> None:
        """This one fails after the graph passed its check."""
        from sklearn.naive_bayes import GaussianNB

        features, target = iris
        before = contents(published)

        with pytest.raises(UnsupportedEstimatorError):
            edge_pipeline(
                GaussianNB().fit(features, target),
                features,
                published,
                name="risk",
                compact=True,
            )

        assert contents(published) == before

    def test_an_empty_folder_stays_empty(
        self,
        tmp_path: Path,
        newer: Any,
        iris: tuple[Any, Any],
    ) -> None:
        features, _target = iris
        with pytest.raises(ValueError, match="does not reproduce"):
            edge_pipeline(newer, features, tmp_path / "new", tolerance=-1.0)
        assert contents(tmp_path / "new") == {}

    def test_a_compact_refusal_does_not_promise_a_file(
        self,
        published: Path,
        newer: Any,
        iris: tuple[Any, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The exporter alone keeps the file to inspect; the pipeline does not."""
        from tempest_modelops import compact as compact_module

        features, _target = iris
        before = contents(published)
        monkeypatch.setattr(compact_module, "_verify", lambda *_, **__: (False, 0.5))

        with pytest.raises(ValueError, match="does not reproduce") as caught:
            edge_pipeline(newer, features, published, name="risk", compact=True)

        assert "for inspection" not in str(caught.value)
        assert contents(published) == before


class TestPublishing:
    @pytest.mark.parametrize("step", range(6))
    def test_a_rename_that_fails_puts_every_file_back(
        self,
        published: Path,
        newer: Any,
        iris: tuple[Any, Any],
        monkeypatch: pytest.MonkeyPatch,
        step: int,
    ) -> None:
        """Six files: graph, compact form, both compressed, baseline, manifest."""
        features, target = iris
        before = contents(published)
        replace: Callable[..., None] = os.replace
        calls: list[Path] = []

        def fail_once(source: Any, destination: Any) -> None:
            calls.append(Path(destination))
            if len(calls) == step + 1:
                raise OSError("no space left on device")
            replace(source, destination)

        monkeypatch.setattr(_fs.os, "replace", fail_once)
        with pytest.raises(OSError, match="no space left"):
            edge_pipeline(
                newer,
                features,
                published,
                name="risk",
                version="v2",
                labels=target,
                compact=True,
            )
        monkeypatch.undo()

        assert contents(published) == before
        assert load_edge_package(published).manifest.version == "v1"

    def test_the_graph_goes_first_and_the_manifest_last(
        self,
        published: Path,
        newer: Any,
        iris: tuple[Any, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The order that lets the digest catch a build cut in the middle."""
        features, target = iris
        replace: Callable[..., None] = os.replace
        order: list[str] = []

        def record(source: Any, destination: Any) -> None:
            order.append(Path(destination).name)
            replace(source, destination)

        monkeypatch.setattr(_fs.os, "replace", record)
        edge_pipeline(
            newer,
            features,
            published,
            name="risk",
            labels=target,
            compact=True,
        )

        assert order[0] == "risk.onnx"
        assert order[-1] == MANIFEST_FILENAME
        assert len(order) == 6

    def test_a_process_killed_in_the_middle_leaves_a_package_that_is_refused(
        self,
        published: Path,
        newer: Any,
        tmp_path: Path,
    ) -> None:
        """No exception runs here, so nothing can put the files back."""
        joblib.dump(newer, tmp_path / "newer.pkl")
        script = f"""
import os
import joblib
from sklearn.datasets import load_iris
from tempest_modelops import _fs, edge_pipeline

features, target = load_iris(return_X_y=True)
model = joblib.load({str(tmp_path / "newer.pkl")!r})
replace, calls = os.replace, []

def die_on_the_second(source, destination):
    calls.append(destination)
    if len(calls) == 2:
        os._exit(9)
    replace(source, destination)

_fs.os.replace = die_on_the_second
edge_pipeline(model, features, {str(published)!r}, name="risk", version="v2")
"""
        finished = subprocess.run([sys.executable, "-c", script], check=False)

        assert finished.returncode == 9
        assert read_manifest(published).version == "v1"
        with pytest.raises(ValueError, match="does not match the manifest digest"):
            load_edge_package(published)

    def test_a_good_build_replaces_the_package_and_leaves_nothing_else(
        self,
        published: Path,
        newer: Any,
        iris: tuple[Any, Any],
    ) -> None:
        features, target = iris
        names = set(contents(published))

        edge_pipeline(
            newer,
            features,
            published,
            name="risk",
            version="v2",
            labels=target,
            compact=True,
        )

        assert set(contents(published)) == names
        loaded = load_edge_package(published)
        assert loaded.manifest.version == "v2"
        assert (
            loaded.predictor.predict(features).labels
            == newer.predict(features).tolist()
        )

    def test_the_returned_paths_are_the_published_ones(
        self,
        published: Path,
        newer: Any,
        iris: tuple[Any, Any],
    ) -> None:
        features, target = iris
        package = edge_pipeline(
            newer,
            features,
            published,
            name="risk",
            labels=target,
            compact=True,
        )
        for path in (
            package.model_path,
            package.gzip_path,
            package.baseline_path,
            package.compact_path,
            package.manifest_path,
        ):
            assert path is not None
            assert Path(path).parent == published
            assert Path(path).is_file()

    @pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
    def test_a_file_keeps_the_permissions_it_had(
        self,
        published: Path,
        newer: Any,
        iris: tuple[Any, Any],
    ) -> None:
        """A rename brings a new file, which must not be more open than before."""
        features, target = iris
        (published / "risk.onnx").chmod(0o600)

        edge_pipeline(newer, features, published, name="risk", labels=target)

        mode = stat.S_IMODE((published / "risk.onnx").stat().st_mode)
        assert mode == 0o600

    @pytest.mark.parametrize("name", ["a/b", "../risk"])
    def test_a_name_that_is_not_a_file_name_is_refused(
        self,
        tmp_path: Path,
        newer: Any,
        iris: tuple[Any, Any],
        name: str,
    ) -> None:
        """It built a package whose manifest names a file that is not there."""
        features, _target = iris
        with pytest.raises(ValueError, match="name"):
            edge_pipeline(newer, features, tmp_path / "pkg", name=name)
        assert not (tmp_path / "pkg").exists()


class TestFromPickle:
    def test_the_source_is_in_the_only_manifest_written(
        self,
        tmp_path: Path,
        newer: Any,
        iris: tuple[Any, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The provenance came in a second write, outside the rollback."""
        features, _target = iris
        joblib.dump(newer, tmp_path / "risk.pkl")
        published: list[Any] = []
        real = edge_module.replace_together

        def record(staging: Path, directory: Path, names: Any) -> None:
            real(staging, directory, names)
            published.append(read_manifest(directory))

        monkeypatch.setattr(edge_module, "replace_together", record)
        package = edge_pipeline_from_pickle(
            tmp_path / "risk.pkl",
            features,
            tmp_path / "risk",
        )

        assert len(published) == 1
        assert published[0].source is not None
        assert published[0].source.file == "risk.pkl"
        assert read_manifest(package.directory) == package.manifest == published[0]
