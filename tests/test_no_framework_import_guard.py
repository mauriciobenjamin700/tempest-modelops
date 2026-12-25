"""Guard: no module of the package imports a web framework, an ORM or the SDK.

``tempest-modelops`` exists so a project without FastAPI can export, measure
and serve a model without installing ``tempest-fastapi-sdk`` (issue #1238
there). A single ``from fastapi import ...`` anywhere -- at module level, or
transitively through another package module or a dependency -- puts it back on
every consumer.

Each module is imported in a fresh interpreter whose ``sys.meta_path`` starts
with a finder that refuses :data:`BLOCKED`, so an installed copy in the dev
environment cannot hide the import. The finder also records every attempt, so
a module-level ``try: import fastapi / except ImportError`` -- which swallows
the refusal -- still fails: the attempt alone is the defect.

This package resolves its heavy dependencies **inside functions**, which the
probe never runs. :func:`static_framework_imports` reads the source instead
and covers those. The same probe with :data:`HEAVY` refused proves the other
half of that design: the root imports with no extra installed.

Blind spot: a framework loaded through ``importlib.import_module`` with a name
built at run time.
"""

from __future__ import annotations

import ast
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import tempest_modelops

ROOT: Path = Path(__file__).resolve().parent.parent

BLOCKED: tuple[str, ...] = (
    "fastapi",
    "starlette",
    "sqlalchemy",
    "alembic",
    "tempest_fastapi_sdk",
)
"""Top-level packages the probe refuses to import."""

HEAVY: tuple[str, ...] = (
    "numpy",
    "onnx",
    "onnxruntime",
    "ort_vision_sdk",
    "prometheus_client",
    "psutil",
    "pynvml",
    "skl2onnx",
    "sklearn",
    "torch",
    "transformers",
)
"""Optional dependencies no module may import at module level."""

PROBE: str = """
import importlib, importlib.abc, sys

BLOCKED = {blocked!r}

ATTEMPTS = []

class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".", 1)[0] in BLOCKED:
            ATTEMPTS.append(name)
            raise ImportError(f"blocked framework import: {{name}}")
        return None

sys.meta_path.insert(0, Refuse())
importlib.import_module({module!r})
leaked = sorted(m for m in sys.modules if m.split(".", 1)[0] in BLOCKED)
assert not leaked, leaked
assert not ATTEMPTS, f"blocked framework import attempted: {{ATTEMPTS}}"
"""
"""Script run in the child interpreter; ``{module}`` is the one to import."""


def package_modules() -> list[str]:
    """List every module of the package, subpackages included.

    Returns:
        list[str]: Dotted names, sorted.
    """
    names: list[str] = ["tempest_modelops"]
    names.extend(
        info.name
        for info in pkgutil.walk_packages(
            tempest_modelops.__path__, prefix="tempest_modelops."
        )
    )
    return sorted(names)


def static_framework_imports(root: Path) -> list[str]:
    """Find imports of :data:`BLOCKED` packages anywhere, function bodies too.

    Args:
        root (Path): Directory scanned for ``.py`` files.

    Returns:
        list[str]: ``"<file>:<line> <module>"`` for each import found.
    """
    found: list[str] = []
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            found.extend(
                f"{path.name}:{node.lineno} {name}"
                for name in names
                if name.split(".", 1)[0] in BLOCKED
            )
    return found


def probe(
    module: str,
    *,
    extra_path: Path | None = None,
    blocked: tuple[str, ...] = BLOCKED,
) -> subprocess.CompletedProcess[str]:
    """Import ``module`` in a child interpreter with ``blocked`` refused.

    Args:
        module (str): Dotted module name.
        extra_path (Path | None): Directory prepended to ``PYTHONPATH``.
        blocked (tuple[str, ...]): Top-level packages refused at import.

    Returns:
        subprocess.CompletedProcess[str]: The finished child.
    """
    paths: list[str] = [str(ROOT)]
    if extra_path is not None:
        paths.insert(0, str(extra_path))
    return subprocess.run(
        [sys.executable, "-c", PROBE.format(blocked=blocked, module=module)],
        env={"PYTHONPATH": ":".join(paths), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_walk_finds_every_subpackage() -> None:
    """The scan is not vacuous: every subpackage is in it."""
    modules = set(package_modules())
    for sub in (
        "bench",
        "compact",
        "compose",
        "edge",
        "energy",
        "export",
        "monitoring",
        "pickled",
        "protocols",
        "quantize",
        "ranking",
        "schemas",
        "serving",
        "sklearn",
        "static",
        "_quantize_export",
    ):
        assert f"tempest_modelops.{sub}" in modules


@pytest.mark.parametrize("module", package_modules())
def test_module_imports_without_frameworks(module: str) -> None:
    """Every module imports with the frameworks and every extra refused."""
    result = probe(module, blocked=BLOCKED + HEAVY)
    assert result.returncode == 0, result.stderr


def test_no_function_body_imports_a_framework() -> None:
    """No lazy import inside a function names a refused package."""
    assert static_framework_imports(ROOT / "tempest_modelops") == []


def test_the_static_scan_fires_inside_a_function(tmp_path: Path) -> None:
    """The version lookup ``edge.py`` had in the SDK is what the scan catches."""
    (tmp_path / "edge.py").write_text(
        "def _sdk_version() -> str:\n"
        "    from tempest_fastapi_sdk import __version__\n\n"
        "    return str(__version__)\n",
        encoding="utf-8",
    )
    assert static_framework_imports(tmp_path) == ["edge.py:2 tempest_fastapi_sdk"]


def test_the_guard_fires_on_a_framework_import(tmp_path: Path) -> None:
    """A module that does ``from fastapi import FastAPI`` fails the probe."""
    (tmp_path / "offender.py").write_text(
        "from fastapi import FastAPI\n", encoding="utf-8"
    )
    result = probe("offender", extra_path=tmp_path)
    assert result.returncode != 0
    assert "blocked framework import: fastapi" in result.stderr


def test_the_guard_fires_on_a_swallowed_import(tmp_path: Path) -> None:
    """A module-level ``try`` around the import still fails the probe."""
    (tmp_path / "hedged.py").write_text(
        "try:\n    import fastapi\nexcept ImportError:\n    fastapi = None\n",
        encoding="utf-8",
    )
    result = probe("hedged", extra_path=tmp_path)
    assert result.returncode != 0
    assert "blocked framework import attempted: ['fastapi']" in result.stderr


def test_the_guard_fires_on_the_router_of_the_sdk(tmp_path: Path) -> None:
    """``tempest_fastapi_sdk.modelops`` as it was: the root imported the router."""
    package = tmp_path / "fixture_modelops"
    package.mkdir()
    (package / "router.py").write_text(
        "from fastapi import APIRouter\n", encoding="utf-8"
    )
    (package / "__init__.py").write_text(
        "from fixture_modelops.router import APIRouter as APIRouter\n",
        encoding="utf-8",
    )
    result = probe("fixture_modelops", extra_path=tmp_path)
    assert result.returncode != 0
    assert "blocked framework import: fastapi" in result.stderr


def test_the_guard_fires_on_a_transitive_import(tmp_path: Path) -> None:
    """A module importing a module that imports SQLAlchemy fails too."""
    (tmp_path / "inner.py").write_text("import sqlalchemy.orm\n", encoding="utf-8")
    (tmp_path / "outer.py").write_text("import inner\n", encoding="utf-8")
    result = probe("outer", extra_path=tmp_path)
    assert result.returncode != 0
    assert "blocked framework import: sqlalchemy" in result.stderr
