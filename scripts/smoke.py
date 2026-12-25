"""Smoke test of an installed wheel, run by ``make smoke`` in a clean venv.

Run it with ``python -I`` from the venv the wheel went into, so the checkout
is not on ``sys.path`` and every import resolves from the installed copy.

Checks, in order: FastAPI, Starlette, SQLAlchemy, Alembic and
``tempest-fastapi-sdk`` are refused at import and none of them is installed;
every module of the wheel imports with no extra; every name in ``__all__``
resolves, which is what ``from tempest_modelops import *`` does; a drift report
runs on plain code; and a missing extra raises an ``ImportError`` naming this
package.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import pkgutil
import sys
from collections.abc import Sequence
from types import ModuleType

BLOCKED: frozenset[str] = frozenset(
    {"fastapi", "starlette", "sqlalchemy", "alembic", "tempest_fastapi_sdk"}
)
"""Top-level packages refused at import and required to be absent."""

MIN_MODULES: int = 21
"""Fewest modules the wheel must carry (the 0.1.0 count, measured)."""


class Refuse(importlib.abc.MetaPathFinder):
    """Meta-path finder that refuses every :data:`BLOCKED` package."""

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        """Refuse a blocked package, let anything else through.

        Args:
            fullname (str): Dotted name being imported.
            path (Sequence[str] | None): Parent package path.
            target (ModuleType | None): Module being reloaded.

        Returns:
            importlib.machinery.ModuleSpec | None: Always ``None`` for
            packages that are not blocked.

        Raises:
            ImportError: When ``fullname`` is under a blocked package.
        """
        if fullname.split(".", 1)[0] in BLOCKED:
            raise ImportError(f"blocked framework import: {fullname}")
        return None


def main() -> None:
    """Run every check and print the version.

    Raises:
        AssertionError: When a check fails.
    """
    assert all(importlib.util.find_spec(name) is None for name in BLOCKED), (
        "a framework is installed with the base wheel"
    )
    sys.meta_path.insert(0, Refuse())

    import tempest_modelops

    modules = [
        info.name
        for info in pkgutil.walk_packages(
            tempest_modelops.__path__, prefix="tempest_modelops."
        )
    ]
    for name in modules:
        importlib.import_module(name)
    assert len(modules) >= MIN_MODULES, modules
    missing = [
        name for name in tempest_modelops.__all__ if not hasattr(tempest_modelops, name)
    ]
    assert missing == [], missing

    from tempest_modelops import (
        DriftVerdictEnum,
        analyze_onnx,
        population_stability_index,
    )

    assert population_stability_index([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert DriftVerdictEnum.STABLE.value == "stable"
    try:
        analyze_onnx("missing.onnx")
    except ImportError as exc:
        assert "pip install tempest-modelops[onnx]" in str(exc), exc
    else:
        raise AssertionError("analyze_onnx ran without the [onnx] extra")
    leaked = sorted(BLOCKED & {name.split(".", 1)[0] for name in sys.modules})
    assert leaked == [], f"framework imported: {leaked}"
    print("Smoke OK (base) · version =", tempest_modelops.__version__)


if __name__ == "__main__":
    main()
