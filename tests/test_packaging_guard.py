"""Guard: nothing private to the maintainer ships or goes public.

The repository is public and the sdist is downloadable, so three things are
checked: the sdist leaves the agent guide out (``CLAUDE.md`` reached the
first build of 0.1.0), the author metadata carries a name and no e-mail, and
no text file names a home directory of the machine it was written on.

Blind spot: the first check reads the ``exclude`` list, not a built sdist.
``uv build`` followed by ``tar tzf dist/*.tar.gz`` is the check of the
artifact itself.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ROOT: Path = Path(__file__).resolve().parent.parent

AGENT_FILES: tuple[str, ...] = (".claude", ".agent-*.md", "CLAUDE.md")
"""Patterns the sdist has to exclude."""

SCANNED: tuple[str, ...] = (
    "CHANGELOG.md",
    "CLAUDE.md",
    "Makefile",
    "README.md",
    "docs",
    "mkdocs.yml",
    "pyproject.toml",
    "scripts",
    "tempest_modelops",
    "tests",
)
"""Tracked files and directories read by the home-directory check."""

TEXT_SUFFIXES: frozenset[str] = frozenset({"", ".md", ".py", ".toml", ".yml"})
"""Suffixes read as text; ``Makefile`` has none."""

_HOME: re.Pattern[str] = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+/")
"""A Linux or macOS home directory followed by something inside it."""


def packaging_problems(pyproject: Mapping[str, Any]) -> list[str]:
    """List what the packaging metadata would publish by mistake.

    Args:
        pyproject (Mapping[str, Any]): The parsed ``pyproject.toml``.

    Returns:
        list[str]: One message per problem, empty when there is none.
    """
    excluded = pyproject["tool"]["hatch"]["build"]["targets"]["sdist"]["exclude"]
    problems = [
        f"sdist does not exclude {pattern}"
        for pattern in AGENT_FILES
        if pattern not in excluded
    ]
    problems.extend(
        f"author {author.get('name', '?')} publishes an e-mail"
        for author in pyproject["project"]["authors"]
        if "email" in author
    )
    return problems


def home_paths(root: Path) -> list[str]:
    """List the lines that name a home directory.

    Args:
        root (Path): Repository root.

    Returns:
        list[str]: ``path:line`` per occurrence, in path order.
    """
    found: list[str] = []
    for entry in SCANNED:
        start = root / entry
        candidates = [start] if start.is_file() else sorted(start.rglob("*"))
        for path in candidates:
            if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
                continue
            lines = path.read_text(encoding="utf-8").splitlines()
            found.extend(
                f"{path.relative_to(root).as_posix()}:{number}"
                for number, line in enumerate(lines, start=1)
                if _HOME.search(line)
            )
    return found


def test_the_metadata_publishes_nothing_private() -> None:
    """The committed ``pyproject.toml`` excludes the guide and the e-mail."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert packaging_problems(tomllib.loads(text)) == []


def test_no_file_names_a_home_directory() -> None:
    """A path of the maintainer's machine means nothing to anyone else."""
    assert home_paths(ROOT) == []


def test_the_guard_fires_on_the_shape_that_was_built(tmp_path: Path) -> None:
    """The exclude list, the author and the path of the first 0.1.0 build."""
    pyproject: dict[str, Any] = {
        "project": {"authors": [{"name": "Someone", "email": "someone@example.com"}]},
        "tool": {
            "hatch": {
                "build": {"targets": {"sdist": {"exclude": [".claude", ".agent-*.md"]}}}
            }
        },
    }
    assert packaging_problems(pyproject) == [
        "sdist does not exclude CLAUDE.md",
        "author Someone publishes an e-mail",
    ]

    local = "/".join(("", "home", "someone", "projects", "sdk"))
    (tmp_path / "CLAUDE.md").write_text(f"Leia:\n`{local}`\n", encoding="utf-8")
    assert home_paths(tmp_path) == ["CLAUDE.md:2"]
