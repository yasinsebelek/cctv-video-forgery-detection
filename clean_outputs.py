"""Clean generated outputs and build/Python caches while strictly preserving Dataset/raw/, docs, and source code."""

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "Dataset"
RAW_DIR = (DATASET_DIR / "raw").resolve()
OUTPUT_DIR = DATASET_DIR / "output"
REJECTED_DIR = DATASET_DIR / "rejected"
FEATURES_DIR = DATASET_DIR / "features"
EVALUATION_DIR = DATASET_DIR / "evaluation"

PHASE3_DIR = PROJECT_ROOT / "03-Forgery-Detection"
PHASE4_DIR = PROJECT_ROOT / "04-Decision-Engine"

PHASE2_METHODS = ("temporal_looping", "frame_freezing", "region_freezing")
CACHE_SKIP_ROOTS = {".venv", "venv", ".git"}


def _path_size_bytes(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for child in path.rglob("*"):
        if child.is_file() and not child.is_symlink():
            try:
                total += child.stat().st_size
            except OSError:
                pass
    return total


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"


def _is_inside_raw(path: Path) -> bool:
    try:
        path.resolve().relative_to(RAW_DIR)
        return True
    except ValueError:
        return False


def collect_targets(phase: str, include_caches: bool) -> List[Tuple[Path, int, str]]:
    """Collect generated output items and build/bytecode caches to remove (deduplicated)."""
    targets: List[Tuple[Path, int, str]] = []
    seen_resolved: List[Path] = []

    def _already_covered(path: Path) -> bool:
        resolved = path.resolve()
        for parent in seen_resolved:
            if resolved == parent:
                return True
            try:
                resolved.relative_to(parent)
                return True
            except ValueError:
                continue
        return False

    def _add(path: Path, kind: str) -> None:
        if not path.exists() and not path.is_symlink():
            return
        if _is_inside_raw(path) or _already_covered(path):
            return
        seen_resolved.append(path.resolve())
        targets.append((path, _path_size_bytes(path), kind))

    selected = ("1", "2", "3", "4") if phase == "all" else (phase,)

    if phase == "all":
        for folder, label in (
            (OUTPUT_DIR, "Dataset/output"),
            (REJECTED_DIR, "Dataset/rejected"),
            (FEATURES_DIR, "Dataset/features"),
            (EVALUATION_DIR, "Dataset/evaluation"),
        ):
            if folder.is_dir():
                for item in sorted(folder.iterdir()):
                    if item.name == ".gitkeep":
                        continue
                    _add(item, f"{label} çıktısı")
    else:
        if "1" in selected:
            if REJECTED_DIR.is_dir():
                for item in sorted(REJECTED_DIR.iterdir()):
                    if item.name != ".gitkeep":
                        _add(item, "Faz 1 reddedilen")
            _add(OUTPUT_DIR / "pipeline_summary.json", "Faz 1 özeti")
            if OUTPUT_DIR.is_dir():
                for vid_dir in sorted(OUTPUT_DIR.iterdir()):
                    if not vid_dir.is_dir():
                        continue
                    _add(vid_dir / "videos" / "authentic", "Faz 1 videosu")
                    _add(vid_dir / "metadata" / "preparation", "Faz 1 verisi")

        if "2" in selected:
            _add(OUTPUT_DIR / "manipulation_summary.json", "Faz 2 özeti")
            if OUTPUT_DIR.is_dir():
                for vid_dir in sorted(OUTPUT_DIR.iterdir()):
                    if not vid_dir.is_dir():
                        continue
                    for method in PHASE2_METHODS:
                        _add(vid_dir / "videos" / method, f"Faz 2 videosu ({method})")
                        _add(vid_dir / "metadata" / method, f"Faz 2 verisi ({method})")

        if "3" in selected and FEATURES_DIR.is_dir():
            for item in sorted(FEATURES_DIR.iterdir()):
                if item.name not in (".gitkeep", ".DS_Store"):
                    _add(item, "Faz 3 özellik CSV çıktısı")

        if "4" in selected and EVALUATION_DIR.is_dir():
            for item in sorted(EVALUATION_DIR.iterdir()):
                if item.name not in (".gitkeep", ".DS_Store"):
                    _add(item, "Faz 4 değerlendirme çıktısı")

    if "3" in selected and PHASE3_DIR.is_dir():
        _add(PHASE3_DIR / "build", "Faz 3 CMake derleme önbelleği")

    if "4" in selected and PHASE4_DIR.is_dir():
        mods_dir = PHASE4_DIR / "modules"
        if mods_dir.is_dir():
            for mod in sorted(mods_dir.iterdir()):
                if mod.is_dir():
                    _add(mod / "build", f"Faz 4 CMake önbelleği ({mod.name})")

    if include_caches:
        root_ds = PROJECT_ROOT / ".DS_Store"
        if root_ds.is_file():
            _add(root_ds, "macOS .DS_Store")
        for root_item in sorted(PROJECT_ROOT.iterdir()):
            if root_item.name in CACHE_SKIP_ROOTS:
                continue
            if root_item.is_dir():
                for pycache in sorted(root_item.rglob("__pycache__")):
                    _add(pycache, "Python önbelleği")
                for ds in sorted(root_item.rglob(".DS_Store")):
                    _add(ds, "macOS .DS_Store")

    return targets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Üretilen çıktıları ve derleme/Python önbelleklerini temizle (Dataset/raw/, teknik dokümanlar ve kaynak kodlar korunur).",
        epilog=(
            "Örnekler:\n"
            "  python clean_outputs.py --dry-run         # Silmeden nelerin temizleneceğini önizle\n"
            "  python clean_outputs.py                   # Onay sorarak tüm faz çıktılarını temizle\n"
            "  python clean_outputs.py --phase 3         # Sadece Faz 3 build & Dataset/features/ çıktılarını temizle\n"
            "  python clean_outputs.py --phase 4         # Sadece Faz 4 build & Dataset/evaluation/ çıktılarını temizle\n"
            "  python clean_outputs.py --yes             # Onay sormadan doğrudan temizle\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--phase",
        default="all",
        choices=("1", "2", "3", "4", "all"),
        help="Temizlenecek faz çıktıları (varsayılan: all).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="__pycache__ ve .DS_Store önbellek dosyalarına dokunma.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Hiçbir şey silmeden nelerin silineceğini ve kazanılacak alanı göster.",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Onay istemeden doğrudan temizle.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    targets = collect_targets(phase=args.phase, include_caches=not args.no_cache)

    if not targets:
        print("Temizlenecek çıktı veya önbellek bulunamadı (Dataset/raw/ ve proje kodları güvende).")
        return

    total_bytes = sum(size for _, size, _ in targets)
    print(f"\nTemizlenecek öğe sayısı: {len(targets)} | Toplam alan: {_format_size(total_bytes)}")
    print("Korunanlar: Dataset/raw/, .venv/, models/yolo11n.pt, docs/ teknik raporları ve tüm kaynak kodlar.\n")
    for path, size, kind in targets:
        rel = path.relative_to(PROJECT_ROOT)
        print(f"  - [{kind}] {rel} ({_format_size(size)})")

    if args.dry_run:
        print("\n[--dry-run] Hiçbir dosya silinmedi.")
        return

    if not args.yes:
        answer = input("\nBu öğeler kalıcı olarak silinsin mi? [e/H]: ").strip().lower()
        if answer not in ("e", "evet", "y", "yes"):
            print("İptal edildi.")
            sys.exit(0)

    removed = 0
    for path, _size, _kind in targets:
        if _is_inside_raw(path):
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        elif path.exists() or path.is_symlink():
            path.unlink()
        removed += 1

    print(f"\nTemizleme tamamlandı: {removed} öğe silindi ({_format_size(total_bytes)} alan açıldı).")


if __name__ == "__main__":
    main()
