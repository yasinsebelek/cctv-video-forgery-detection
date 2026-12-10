"""I/O utilities for loading Phase 1 prepared video bundles and saving Ground-Truth JSON."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.settings import AUTHENTIC_SUBDIR, METADATA_SUBDIR, PHASE1_OUTPUT_DIR, PREPARATION_SUBDIR, VIDEOS_SUBDIR


def ensure_dir(directory: Path) -> Path:
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item") and callable(obj.item):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(data: Any, output_path: Path, indent: int = 2) -> Path:
    path = Path(output_path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=indent, ensure_ascii=False, default=_json_default)
    return path


def load_json(input_path: Path) -> Any:
    with Path(input_path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _find_video_bundle_in_folder(folder: Path) -> Optional[Dict[str, Path]]:
    """Locate `<stem>.mp4` in `videos/authentic/` and metadata files in `metadata/preparation/`."""
    if not folder.is_dir():
        return None
    stem = folder.name
    auth_dir = folder / VIDEOS_SUBDIR / AUTHENTIC_SUBDIR
    prep_dir = folder / METADATA_SUBDIR / PREPARATION_SUBDIR

    analysis_path = prep_dir / f"{stem}_analysis.json"
    if not analysis_path.is_file():
        return None

    video_path = None
    for ext in (".mp4", ".avi", ".mov", ".mkv"):
        cand = auth_dir / f"{stem}{ext}"
        if cand.is_file():
            video_path = cand
            break
    if video_path is None:
        return None

    bg_path = prep_dir / f"{stem}_background.png"
    return {
        "stem": Path(stem),
        "folder": folder.resolve(),
        "video_path": video_path.resolve(),
        "analysis_path": analysis_path.resolve(),
        "background_path": bg_path.resolve() if bg_path.is_file() else Path(""),
    }


def resolve_input_root(input_dir: Optional[Path] = None) -> Path:
    """Resolve input directory: explicit override -> Phase 1 dataset/output."""
    if input_dir is not None:
        return Path(input_dir).resolve()
    return PHASE1_OUTPUT_DIR.resolve()


def list_prepared_bundles(input_root: Path) -> List[Dict[str, Path]]:
    """Return all valid Phase 1 video bundles inside input_root."""
    root = Path(input_root)
    if not root.is_dir():
        return []
    bundles: List[Dict[str, Path]] = []
    for item in sorted(root.iterdir()):
        bundle = _find_video_bundle_in_folder(item)
        if bundle is not None:
            bundles.append(bundle)
    return bundles


def resolve_target_bundles(
    input_root: Path,
    video_names: Optional[List[str]] = None,
    process_all: bool = False,
) -> Tuple[Path, List[Dict[str, Path]]]:
    """Resolve requested video bundle(s) by name (e.g. 'video-1' or 'video-1.mp4') or --all."""
    root = Path(input_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Girdi klasörü bulunamadı: {root}")

    if process_all:
        return root, list_prepared_bundles(root)

    if not video_names:
        return root, []

    bundles: List[Dict[str, Path]] = []
    seen = set()
    for raw_name in video_names:
        stem = Path(raw_name).stem if Path(raw_name).suffix else raw_name
        folder = (root / stem).resolve()
        try:
            folder.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Geçersiz video adı '{raw_name}': Girdi klasörü içinde olmalıdır ({root}).") from exc

        bundle = _find_video_bundle_in_folder(folder)
        if bundle is None:
            raise FileNotFoundError(
                f"'{stem}' için hazır Faz 1 çıktısı bulunamadı ({folder}). "
                f"Klasörde '{stem}.mp4' ve '{stem}_analysis.json' bulunmalıdır."
            )
        if stem not in seen:
            seen.add(stem)
            bundles.append(bundle)

    return root, bundles
