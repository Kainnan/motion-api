"""Image loading + light validation.

For the video-diffusion pipeline we don't need the trim/center normalization
the old cutout pipeline used — the diffusion model handles framing. We just
validate that the file opens and return it.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.utils.errors import InvalidImageError
from app.utils.logger import get_logger

log = get_logger(__name__)


def load_image(path: Path) -> Image.Image:
    """Open an image file. Supports PNG, WebP, JPEG — anything Pillow reads."""
    try:
        img = Image.open(path)
        img.load()
    except Exception as exc:
        raise InvalidImageError(f"Cannot open image {path.name}: {exc}") from exc
    return img
