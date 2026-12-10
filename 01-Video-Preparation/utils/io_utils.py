"""Filesystem and JSON I/O utilities for Phase 1: Video Preparation."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Iterable, List, Optional

from config.settings import SUPPORTED_VIDEO_EXTENSIONS


def ensure_dir(directory: Path) -> Path:
    """Create a directory (and parents) if it does not exist."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_video_files(
    directory: Path,
    extensions: Iterable[str] = SUPPORTED_VIDEO_EXTENSIONS,
    recursive: bool = False,
) -> List[Path]:
    """Return sorted video files in a directory matching supported extensions."""
    root = Path(directory)
    if not root.exists() or not root.is_dir():
        return []

    normalized_exts = {ext.lower() for ext in extensions}
    iterator = root.rglob("*") if recursive else root.iterdir()
    return sorted(
        item
        for item in iterator
        if item.is_file()
        and not item.name.startswith(".")
        and item.suffix.lower() in normalized_exts
    )


def copy_file(source: Path, destination_dir: Path, new_name: Optional[str] = None) -> Path:
    """Copy a file into a target directory without modifying the original."""
    src = Path(source)
    dest_dir = ensure_dir(destination_dir)
    dest_path = dest_dir / (new_name if new_name else src.name)
    if src.resolve() != dest_path.resolve():
        shutil.copy2(str(src), str(dest_path))
    return dest_path


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hash of a file to verify file integrity."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _json_default(obj: Any) -> Any:
    """Convert non-standard JSON types (Path, numpy scalars) safely."""
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item") and callable(obj.item):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(data: Any, output_path: Path, indent: int = 2) -> Path:
    """Serialize data to a JSON file."""
    path = Path(output_path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=indent, ensure_ascii=False, default=_json_default)
    return path


def load_json(input_path: Path) -> Any:
    """Load and return data from a JSON file."""
    path = Path(input_path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
