"""Filesystem helpers shared by the export, quantize and analysis paths."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def size_mb(path: str | Path) -> float:
    """Return the size of ``path`` in MB.

    A directory is summed recursively, because a HuggingFace export is a
    directory of shards plus a tokenizer and only the total is meaningful.

    Args:
        path (str | Path): File or directory to measure.

    Returns:
        float: Size in MB, or ``0.0`` when the path does not exist — a
        missing side artifact should not crash a report.
    """
    target = Path(path)
    if target.is_file():
        return target.stat().st_size / 1024.0**2
    if target.is_dir():
        total = sum(item.stat().st_size for item in target.rglob("*") if item.is_file())
        return total / 1024.0**2
    return 0.0


def size_ratio(source_mb: float, output_mb: float) -> float:
    """Return ``source_mb / output_mb``, guarding against a zero divisor.

    Args:
        source_mb (float): Size before the transformation.
        output_mb (float): Size after it.

    Returns:
        float: Ratio above 1.0 when the output shrank; ``1.0`` when either
        size is zero and the comparison would be meaningless.
    """
    if source_mb <= 0.0 or output_mb <= 0.0:
        return 1.0
    return source_mb / output_mb


def replace_together(
    staging: Path,
    directory: Path,
    names: Sequence[str],
) -> None:
    """Move files into ``directory`` over their namesakes: all of them or none.

    Copies what is there first, then renames one file at a time. When a
    rename raises, the files already replaced get their previous content
    back, the ones that had no namesake are removed, and the exception goes
    on. A file keeps the permissions of the one it replaces.

    A set of renames is not one operation. A process killed between two of
    them leaves files of two builds side by side and nothing here can undo
    it, so ``names`` has to put first the file a reader can check against
    the last one.

    Args:
        staging (Path): Folder holding the new files, on the same
            filesystem as ``directory``. The previous ones are copied into it
            as well, so remove it only after this returns.
        directory (Path): Where the files go.
        names (Sequence[str]): File names, in the order to replace them.

    Raises:
        OSError: When a copy or a rename fails.
    """
    previous = staging / ".previous"
    previous.mkdir()
    for name in names:
        if (directory / name).exists():
            shutil.copy2(directory / name, previous / name)
            shutil.copymode(directory / name, staging / name)

    moved: list[str] = []
    try:
        for name in names:
            moved.append(name)
            os.replace(staging / name, directory / name)
    except BaseException:
        for name in moved:
            if (previous / name).exists():
                os.replace(previous / name, directory / name)
            else:
                (directory / name).unlink(missing_ok=True)
        raise


__all__: list[str] = ["replace_together", "size_mb", "size_ratio"]
