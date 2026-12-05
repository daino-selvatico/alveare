"""Versione di Alveare: unica fonte è il file VERSION nella root del repository."""
from pathlib import Path

_VERSION_FILE = Path(__file__).resolve().parents[2] / "VERSION"


def get_version() -> str:
    try:
        return _VERSION_FILE.read_text().strip() or "0.0.0-unknown"
    except OSError:
        return "0.0.0-unknown"


__version__ = get_version()
