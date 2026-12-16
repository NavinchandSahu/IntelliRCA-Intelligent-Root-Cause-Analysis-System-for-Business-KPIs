"""Safe file storage for uploaded datasets.

Fixes two problems in the original project:
  * user-supplied file names were used directly in paths (path traversal);
  * a second upload with the same name silently overwrote the first.

Files are stored as ``<sha256 prefix>_<sanitised name>`` and are only ever
looked up through the database id, never through a user-supplied path.
"""
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

import pandas as pd

_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


class StorageError(ValueError):
    """Raised for rejected uploads or unsafe paths."""


def sanitize_filename(name: str) -> str:
    """Return a harmless base name (no directories, no odd characters)."""
    base = Path(str(name).replace("\\", "/")).name  # drop any directory part
    base = _SAFE_CHARS.sub("_", base).strip("._")
    return base[:100] or "dataset"


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_upload(name: str, data: bytes, allowed: tuple[str, ...], max_mb: int) -> None:
    ext = Path(name).suffix.lower()
    if ext not in allowed:
        raise StorageError(f"Unsupported file type '{ext}'. Allowed: {', '.join(allowed)}")
    if not data:
        raise StorageError("The uploaded file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise StorageError(f"File is larger than the {max_mb} MB limit.")


def save_bytes(upload_dir: Path, original_name: str, data: bytes) -> tuple[str, str]:
    """Store *data* and return ``(stored_name, sha256)``. Idempotent per content."""
    upload_dir = Path(upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    digest = file_hash(data)
    stored_name = f"{digest[:16]}_{sanitize_filename(original_name)}"
    path = resolve_path(upload_dir, stored_name)
    if not path.exists():
        path.write_bytes(data)
    return stored_name, digest


def resolve_path(upload_dir: Path, stored_name: str) -> Path:
    """Resolve *stored_name* inside *upload_dir*, refusing anything that escapes it."""
    if (
        not stored_name
        or "/" in stored_name
        or "\\" in stored_name
        or stored_name in (".", "..")
        or "\x00" in stored_name
    ):
        raise StorageError("Invalid file path.")
    root = Path(upload_dir).resolve()
    path = (root / stored_name).resolve()
    if path.parent != root:
        raise StorageError("Invalid file path.")
    return path


def read_dataframe(path: Path) -> pd.DataFrame:
    """Read a stored CSV/XLSX into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise StorageError("The stored file no longer exists on disk.")
    try:
        if path.suffix.lower() == ".csv":
            raw = path.read_bytes()
            for enc in ("utf-8-sig", "latin-1"):
                try:
                    return pd.read_csv(io.BytesIO(raw), encoding=enc)
                except UnicodeDecodeError:
                    continue
            raise StorageError("Could not decode the CSV file.")
        return pd.read_excel(path)  # needs openpyxl
    except StorageError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface a friendly message
        raise StorageError(f"Could not read the file: {exc}") from exc
