"""Image-to-video via a diffusion model backend.

Current backend: Runway Gen-4 (best available via API for control + quality).
Future backends slot in behind the same `generate_video()` signature — e.g.
`wan` (local model on Runpod GPU), `kling`, `luma`. Select via VIDEO_BACKEND
env var.

Output: a path to a downloaded MP4 (RGB, no alpha — diffusion models produce
flat video). Callers can pipe the MP4 through a bg-removal service if they
need alpha-preserving WebM.
"""
from __future__ import annotations

import base64
import io
import os
import tempfile
import time
from pathlib import Path
from typing import Optional, Tuple

import httpx
from PIL import Image

from app.utils.errors import MotionAPIError
from app.utils.logger import get_logger

log = get_logger(__name__)


class VideoDiffusionError(MotionAPIError):
    status_code = 502


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEFAULT_BACKEND = os.environ.get("VIDEO_BACKEND", "runway").lower()

# Runway
RUNWAY_BASE = os.environ.get("RUNWAY_BASE_URL", "https://api.dev.runwayml.com/v1")
RUNWAY_API_VERSION = os.environ.get("RUNWAY_API_VERSION", "2024-11-06")
RUNWAY_MODEL = os.environ.get("RUNWAY_MODEL", "gen4_turbo")
RUNWAY_POLL_INTERVAL = float(os.environ.get("RUNWAY_POLL_INTERVAL", "5"))
RUNWAY_MAX_WAIT = float(os.environ.get("RUNWAY_MAX_WAIT", "600"))  # 10 min

# Runway accepts a fixed set of aspect ratios; we snap the input image to the
# closest one to minimize distortion.
_RUNWAY_RATIOS: Tuple[Tuple[float, str], ...] = (
    (16 / 9, "1280:720"),
    (9 / 16, "720:1280"),
    (4 / 3, "1104:832"),
    (3 / 4, "832:1104"),
    (1.0,    "960:960"),
    (21 / 9, "1584:672"),
)


# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------
def _flatten_to_rgb(image: Image.Image, bg_color: Tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Drop alpha by compositing on a neutral background. Video diffusion
    models expect RGB; transparent areas confuse them."""
    if image.mode == "RGB":
        return image
    bg = Image.new("RGB", image.size, bg_color)
    if image.mode == "RGBA":
        bg.paste(image, mask=image.split()[-1])
    else:
        bg.paste(image.convert("RGB"))
    return bg


def _image_to_data_url(image: Image.Image) -> str:
    rgb = _flatten_to_rgb(image)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _pick_runway_ratio(image: Image.Image) -> str:
    w, h = image.size
    aspect = w / max(1, h)
    return min(_RUNWAY_RATIOS, key=lambda r: abs(r[0] - aspect))[1]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def generate_video(
    image: Image.Image,
    prompt: str,
    duration_sec: float,
    *,
    seed: Optional[int] = None,
) -> Tuple[Path, dict]:
    """Generate a video from an image. Returns (mp4_path, metadata_dict).

    The caller is responsible for deleting the mp4_path when done.
    """
    backend = DEFAULT_BACKEND
    if backend == "runway":
        return _runway_generate(image, prompt, duration_sec, seed=seed)
    if backend == "wan":
        raise VideoDiffusionError(
            "VIDEO_BACKEND=wan is not implemented yet. Currently supported: runway"
        )
    raise VideoDiffusionError(f"Unknown VIDEO_BACKEND: {backend!r}")


# ---------------------------------------------------------------------------
# Runway backend
# ---------------------------------------------------------------------------
def _runway_generate(
    image: Image.Image,
    prompt: str,
    duration_sec: float,
    *,
    seed: Optional[int] = None,
) -> Tuple[Path, dict]:
    api_key = os.environ.get("RUNWAY_API_KEY")
    if not api_key:
        raise VideoDiffusionError("RUNWAY_API_KEY is not set")

    # Runway Gen-3/4 only accept 5 or 10 second durations
    runway_duration = 5 if duration_sec <= 7 else 10
    ratio = _pick_runway_ratio(image)
    data_url = _image_to_data_url(image)

    # Trim prompt — Runway enforces a hard limit (~1000 chars)
    safe_prompt = (prompt or "").strip()[:1000]
    if not safe_prompt:
        safe_prompt = "smooth, natural animation; subtle motion; cinematic"

    payload = {
        "model": RUNWAY_MODEL,
        "promptImage": data_url,
        "promptText": safe_prompt,
        "duration": runway_duration,
        "ratio": ratio,
    }
    if seed is not None:
        payload["seed"] = int(seed)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "X-Runway-Version": RUNWAY_API_VERSION,
        "Content-Type": "application/json",
    }

    log.info(
        "Runway submit: model=%s duration=%ds ratio=%s prompt=%r",
        RUNWAY_MODEL, runway_duration, ratio, safe_prompt[:120],
    )

    try:
        resp = httpx.post(
            f"{RUNWAY_BASE}/image_to_video",
            json=payload,
            headers=headers,
            timeout=30,
        )
    except httpx.HTTPError as exc:
        raise VideoDiffusionError(f"Runway submit failed: {exc}") from exc
    if resp.status_code >= 400:
        raise VideoDiffusionError(
            f"Runway HTTP {resp.status_code}: {resp.text[:400]}"
        )
    task_id = resp.json().get("id")
    if not task_id:
        raise VideoDiffusionError(f"Runway response missing task id: {resp.text[:200]}")
    log.info("Runway task %s queued, polling...", task_id)

    # Poll until done
    video_url = _runway_poll(task_id, headers)

    # Download
    log.info("Runway task %s succeeded, downloading video", task_id)
    try:
        vr = httpx.get(video_url, timeout=120, follow_redirects=True)
    except httpx.HTTPError as exc:
        raise VideoDiffusionError(f"Download error: {exc}") from exc
    if vr.status_code >= 400:
        raise VideoDiffusionError(f"Download HTTP {vr.status_code}")

    tmp = Path(tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name)
    tmp.write_bytes(vr.content)
    log.info("Runway video saved: %s (%d bytes)", tmp, len(vr.content))

    metadata = {
        "backend": "runway",
        "model": RUNWAY_MODEL,
        "task_id": task_id,
        "duration": runway_duration,
        "ratio": ratio,
        "prompt": safe_prompt,
        "seed": seed,
    }
    return tmp, metadata


def _runway_poll(task_id: str, headers: dict) -> str:
    """Poll the task until SUCCEEDED or FAILED. Returns the output video URL."""
    start = time.time()
    last_status = None
    while True:
        elapsed = time.time() - start
        if elapsed > RUNWAY_MAX_WAIT:
            raise VideoDiffusionError(
                f"Runway task {task_id} timed out after {elapsed:.0f}s"
            )
        try:
            resp = httpx.get(
                f"{RUNWAY_BASE}/tasks/{task_id}", headers=headers, timeout=15,
            )
        except httpx.HTTPError as exc:
            log.warning("Poll error (retrying): %s", exc)
            time.sleep(RUNWAY_POLL_INTERVAL)
            continue
        if resp.status_code >= 400:
            raise VideoDiffusionError(
                f"Runway poll HTTP {resp.status_code}: {resp.text[:300]}"
            )
        data = resp.json()
        status = data.get("status")
        if status != last_status:
            log.info("Runway task %s status=%s (%.0fs)", task_id, status, elapsed)
            last_status = status
        if status == "SUCCEEDED":
            outputs = data.get("output") or []
            if not outputs:
                raise VideoDiffusionError(
                    f"Runway SUCCEEDED but output missing: {data}"
                )
            return outputs[0]
        if status in ("FAILED", "CANCELLED"):
            failure = data.get("failure") or data.get("failureCode") or data
            raise VideoDiffusionError(f"Runway task {status}: {failure}")
        # PENDING / RUNNING / THROTTLED — keep polling
        time.sleep(RUNWAY_POLL_INTERVAL)
