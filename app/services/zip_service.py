"""Safe ZIP extraction and packing."""
from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import List

from app.utils.errors import InvalidZipError
from app.utils.logger import get_logger

log = get_logger(__name__)

IMAGE_EXTENSIONS = {".png", ".webp"}


def _is_within_directory(directory: Path, target: Path) -> bool:
    try:
        directory = directory.resolve()
        target = target.resolve()
    except FileNotFoundError:
        return False
    return os.path.commonpath([str(directory), str(target)]) == str(directory)


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> List[Path]:
    """Extract a ZIP guarding against zip-slip. Returns list of image file paths (png/webp)."""
    log.info("Extracting %s -> %s", zip_path, dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    if not zipfile.is_zipfile(zip_path):
        raise InvalidZipError("Provided file is not a valid ZIP archive")

    extracted: List[Path] = []
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.infolist():
                # Skip directories and macOS metadata
                if member.is_dir():
                    continue
                if member.filename.startswith("__MACOSX/") or os.path.basename(
                    member.filename
                ).startswith("._"):
                    continue

                target_path = dest_dir / member.filename
                if not _is_within_directory(dest_dir, target_path):
                    raise InvalidZipError(
                        f"Unsafe path in ZIP (zip-slip): {member.filename}"
                    )

                target_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as source, open(target_path, "wb") as out:
                    out.write(source.read())

                if target_path.suffix.lower() in IMAGE_EXTENSIONS:
                    extracted.append(target_path)
    except zipfile.BadZipFile as exc:
        raise InvalidZipError(f"Corrupt ZIP file: {exc}") from exc

    if not extracted:
        raise InvalidZipError("ZIP does not contain any PNG/WebP files")

    log.info("Extracted %d image file(s)", len(extracted))
    return extracted


def pack_directory(src_dir: Path, zip_path: Path) -> Path:
    """Pack `src_dir` into a deflated ZIP at `zip_path`."""
    log.info("Packing %s -> %s", src_dir, zip_path)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _dirs, files in os.walk(src_dir):
            for f in files:
                abs_path = Path(root) / f
                rel_path = abs_path.relative_to(src_dir)
                zf.write(abs_path, arcname=str(rel_path))
    log.info("Packed ZIP size = %d bytes", zip_path.stat().st_size)
    return zip_path
