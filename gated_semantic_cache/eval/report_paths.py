from __future__ import annotations

from pathlib import Path


def portable_report_path(path: Path | str) -> str:
    """Return a reproducible report path without leaking a developer home path."""

    candidate = Path(path)
    if not candidate.is_absolute():
        return candidate.as_posix()

    repository_root = Path(__file__).resolve().parents[2]
    try:
        return candidate.resolve().relative_to(repository_root).as_posix()
    except ValueError:
        return candidate.name
