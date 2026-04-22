"""HTTP download/upload helpers.

Upload supports a real PUT to a pre-signed URL. When no upload_url is provided
we fall back to a simulated upload that just stores the file under
/tmp/motion-api-uploads/ and returns a `file://` URL — useful for local
development and Runpod runs without an object store configured.
"""
from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

import httpx

from app.utils.errors import DownloadError, UploadError
from app.utils.logger import get_logger

log = get_logger(__name__)

DOWNLOAD_TIMEOUT = httpx.Timeout(60.0, connect=15.0)
UPLOAD_TIMEOUT = httpx.Timeout(120.0, connect=15.0)
MOCK_UPLOAD_DIR = Path(os.environ.get("MOCK_UPLOAD_DIR", "/tmp/motion-api-uploads"))


def download_zip(url: str, dest_path: Path) -> Path:
    """Stream-download a ZIP file to dest_path. Supports http(s):// and file://."""
    parsed = urlparse(url)
    if parsed.scheme in ("file", ""):
        src = Path(unquote(parsed.path))
        log.info("Loading ZIP from local path %s", src)
        if not src.is_file():
            raise DownloadError(f"Local ZIP not found: {src}")
        shutil.copy2(src, dest_path)
        size = dest_path.stat().st_size
        log.info("Loaded local ZIP (%d bytes) -> %s", size, dest_path)
        if size == 0:
            raise DownloadError("Local ZIP is empty")
        return dest_path

    log.info("Downloading ZIP from %s", url)
    try:
        with httpx.stream("GET", url, timeout=DOWNLOAD_TIMEOUT, follow_redirects=True) as response:
            if response.status_code >= 400:
                raise DownloadError(
                    f"Failed to download ZIP: HTTP {response.status_code}"
                )
            with open(dest_path, "wb") as f:
                for chunk in response.iter_bytes(chunk_size=64 * 1024):
                    if chunk:
                        f.write(chunk)
    except httpx.HTTPError as exc:
        raise DownloadError(f"Network error downloading ZIP: {exc}") from exc

    size = dest_path.stat().st_size
    log.info("Downloaded ZIP (%d bytes) -> %s", size, dest_path)
    if size == 0:
        raise DownloadError("Downloaded ZIP is empty")
    return dest_path


def upload_zip(local_path: Path, upload_url: Optional[str]) -> str:
    """Upload the resulting ZIP. Returns the public URL of the stored file.

    If `upload_url` is None we simulate the upload by copying the file to a
    local mock storage directory and returning a file:// URL.
    """
    if upload_url:
        log.info("Uploading result ZIP to %s", upload_url)
        try:
            with open(local_path, "rb") as f:
                response = httpx.put(
                    upload_url,
                    content=f.read(),
                    timeout=UPLOAD_TIMEOUT,
                    headers={"Content-Type": "application/zip"},
                )
            if response.status_code >= 400:
                raise UploadError(
                    f"Upload failed: HTTP {response.status_code} - {response.text[:200]}"
                )
        except httpx.HTTPError as exc:
            raise UploadError(f"Network error uploading ZIP: {exc}") from exc
        log.info("Upload OK")
        return upload_url

    # --- Simulated upload (mock) ------------------------------------------------
    MOCK_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    target_name = f"{uuid.uuid4().hex}-{local_path.name}"
    target = MOCK_UPLOAD_DIR / target_name
    shutil.copy2(local_path, target)
    mock_url = f"file://{target.resolve()}"
    log.info("Simulated upload -> %s", mock_url)
    return mock_url
