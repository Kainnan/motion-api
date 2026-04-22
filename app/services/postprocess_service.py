"""Post-processing pipeline: Runway MP4 (RGB, opaque) → WebM with alpha.

Steps:
    1. ffmpeg extracts frames at OUTPUT_FPS, optionally downscaled to OUTPUT_MAX_DIM
    2. Each frame is sent (in parallel) to your bg-removal API as multipart/form-data
    3. Returned RGBA frames are piped into ffmpeg → libvpx-vp9 + yuva420p WebM

Result: a small (~1-2MB), alpha-preserving asset ready to drop into the slot
game bundle.
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import httpx
from PIL import Image

from app.utils.errors import MotionAPIError
from app.utils.logger import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BG_REMOVAL_URL = os.environ.get("BG_REMOVAL_URL", "").strip()
BG_REMOVAL_FIELD_NAME = os.environ.get("BG_REMOVAL_FIELD_NAME", "file")
# Per-request timeout. bg-api itself is ~0.5s/frame on GPU, but when several
# requests are inflight they queue behind each other inside bg-api's single
# GPU, so individual calls can sit for 5-20s before getting served. Plus
# Cloudflare adds network latency. 60s covers the realistic worst case.
BG_REMOVAL_TIMEOUT = float(os.environ.get("BG_REMOVAL_TIMEOUT", "60"))
# Lowered default from 4 → 2. bg-api is GPU-serial, so 4 concurrent requests
# just queue behind each other (inside bg-api AND inside Cloudflare), causing
# long idle-connection windows that Cloudflare likes to kill. 2 keeps the GPU
# fed without idle fan-out.
BG_REMOVAL_PARALLEL = int(os.environ.get("BG_REMOVAL_PARALLEL", "2"))
# Retry transient failures (broken pipe, read timeout, 502/503/504 from
# Cloudflare proxy). Exponential-ish backoff.
BG_REMOVAL_MAX_ATTEMPTS = int(os.environ.get("BG_REMOVAL_MAX_ATTEMPTS", "4"))
BG_REMOVAL_RETRY_BACKOFF = float(os.environ.get("BG_REMOVAL_RETRY_BACKOFF", "1.5"))

# Defaults calibrated for slot-game asset bundles (target ~1-2MB per 3s clip).
# All overridable via env vars.
OUTPUT_FPS = int(os.environ.get("OUTPUT_FPS", "20"))        # 15-20 is smooth enough for idle/loop; 24 is cinematic but +20% bytes
OUTPUT_MAX_DIM = int(os.environ.get("OUTPUT_MAX_DIM", "384"))  # 384 is plenty for slot symbols; 512 only if you need crisp zoom

# Animated WebP encode params.
#   method: 0 (fastest, larger) ... 6 (slowest, smallest). 4 = good balance.
#     method=6 can take 3+ minutes for a 5s/120-frame clip — only worth it
#     if you're shipping the same asset many times.
#   quality: 1..100. 72 is a strong balance for slot-game sprites.
WEBP_QUALITY = int(os.environ.get("WEBP_QUALITY", "72"))
WEBP_METHOD = int(os.environ.get("WEBP_METHOD", "4"))
WEBP_LOSSLESS = os.environ.get("WEBP_LOSSLESS", "false").lower() in ("1", "true", "yes")
# minimize_size=True tells libwebp to reuse blocks across frames aggressively.
# Saves ~20% bytes but can cause "picotado"/stuttering perception when motion
# is subtle (frames are too similar, the encoder drops meaningful deltas).
# Default off for smoother playback; enable if your motion has big changes.
WEBP_MINIMIZE_SIZE = os.environ.get("WEBP_MINIMIZE_SIZE", "false").lower() in ("1", "true", "yes")


class PostprocessError(MotionAPIError):
    status_code = 502


# ---------------------------------------------------------------------------
# ffmpeg wrappers
# ---------------------------------------------------------------------------
def _ensure_bin(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise PostprocessError(f"{name} binary not found in PATH")
    return path


def _probe_dimensions(mp4_path: Path) -> Tuple[int, int]:
    ffprobe = _ensure_bin("ffprobe")
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height",
         "-of", "csv=p=0:s=x", str(mp4_path)],
        capture_output=True, timeout=10,
    )
    out = proc.stdout.decode().strip()
    if "x" not in out:
        raise PostprocessError(f"ffprobe could not read dimensions: {out!r}")
    w, h = out.split("x")
    return int(w), int(h)


def _build_extract_filter(
    src_size: Tuple[int, int], target_fps: int, max_dim: int,
) -> str:
    """Build the ffmpeg `-vf` value: fps cap + downscale (preserving aspect)."""
    w, h = src_size
    parts = [f"fps={target_fps}"]
    if max(w, h) > max_dim:
        # `force_original_aspect_ratio=decrease` + scale=...:flags=lanczos
        if w >= h:
            parts.append(f"scale={max_dim}:-2:flags=lanczos")
        else:
            parts.append(f"scale=-2:{max_dim}:flags=lanczos")
    return ",".join(parts)


def extract_frames(mp4_path: Path) -> List[Image.Image]:
    """Extract frames as RGB PIL images. Applies OUTPUT_FPS + OUTPUT_MAX_DIM."""
    ffmpeg = _ensure_bin("ffmpeg")
    src_size = _probe_dimensions(mp4_path)
    vf = _build_extract_filter(src_size, OUTPUT_FPS, OUTPUT_MAX_DIM)

    out_dir = Path(tempfile.mkdtemp(prefix="motion_api_frames_"))
    try:
        # Filename intentionally avoids 'frame' / 'background' tokens to dodge
        # filename-based heuristics in some bg-removal services (e.g. our bg-api
        # treats 'frame_*.png' as slot-grid frames and uses connected components
        # instead of BiRefNet — wrong path for video frames).
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(mp4_path),
            "-vf", vf,
            str(out_dir / "img_%05d.png"),
        ]
        log.info("ffmpeg extract: %s -> %s (vf=%s)", mp4_path.name, out_dir, vf)
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            raise PostprocessError(
                f"ffmpeg extract failed: {proc.stderr.decode('utf-8', errors='replace')[:400]}"
            )

        frames: List[Image.Image] = []
        for f in sorted(out_dir.glob("img_*.png")):
            img = Image.open(f).convert("RGB")
            img.load()
            frames.append(img)
        if not frames:
            raise PostprocessError("ffmpeg produced no frames")
        log.info("Extracted %d frames at %dx%d", len(frames), *frames[0].size)
        return frames
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Background removal (with retry + pooled client)
# ---------------------------------------------------------------------------
# Transient errors we retry on: broken pipe, connection reset, read timeout,
# and 5xx from the proxy (Cloudflare likes to return 502/503/504 under load).
_RETRYABLE_HTTP_STATUS = {500, 502, 503, 504, 520, 521, 522, 523, 524}


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (httpx.RemoteProtocolError, httpx.ReadError,
                        httpx.WriteError, httpx.ConnectError,
                        httpx.ReadTimeout, httpx.WriteTimeout,
                        httpx.PoolTimeout)):
        return True
    # "Broken pipe" from the OS layer shows up as OSError with errno 32
    if isinstance(exc, OSError) and getattr(exc, "errno", None) == 32:
        return True
    # httpx wraps underlying OSError in RequestError sometimes
    if isinstance(exc, httpx.RequestError):
        cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
        if cause and _is_transient_error(cause):
            return True
    return False


import time as _time
import random as _random


def _remove_bg_one(
    image: Image.Image,
    idx: int = 0,
    *,
    client: Optional[httpx.Client] = None,
) -> Image.Image:
    if not BG_REMOVAL_URL:
        raise PostprocessError("BG_REMOVAL_URL is not set")

    # Serialize the image once; resend on retry
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    payload_bytes = buf.getvalue()

    poster = client.post if client is not None else httpx.post
    last_error: Optional[Exception] = None

    for attempt in range(1, BG_REMOVAL_MAX_ATTEMPTS + 1):
        try:
            kwargs = dict(
                files={BG_REMOVAL_FIELD_NAME: (f"img_{idx:05d}.png",
                                               io.BytesIO(payload_bytes),
                                               "image/png")},
            )
            if client is None:
                kwargs["timeout"] = BG_REMOVAL_TIMEOUT
            resp = poster(BG_REMOVAL_URL, **kwargs)
        except Exception as exc:
            if _is_transient_error(exc) and attempt < BG_REMOVAL_MAX_ATTEMPTS:
                wait = BG_REMOVAL_RETRY_BACKOFF * (2 ** (attempt - 1)) + _random.random() * 0.3
                log.warning(
                    "bg-removal transient error on frame %d (attempt %d/%d): %s — retry in %.1fs",
                    idx, attempt, BG_REMOVAL_MAX_ATTEMPTS, exc, wait,
                )
                _time.sleep(wait)
                last_error = exc
                continue
            raise PostprocessError(
                f"bg-removal request failed for frame {idx} after {attempt} attempt(s): {exc}"
            ) from exc

        if resp.status_code in _RETRYABLE_HTTP_STATUS and attempt < BG_REMOVAL_MAX_ATTEMPTS:
            wait = BG_REMOVAL_RETRY_BACKOFF * (2 ** (attempt - 1)) + _random.random() * 0.3
            log.warning(
                "bg-removal HTTP %d on frame %d (attempt %d/%d) — retry in %.1fs",
                resp.status_code, idx, attempt, BG_REMOVAL_MAX_ATTEMPTS, wait,
            )
            _time.sleep(wait)
            last_error = RuntimeError(f"HTTP {resp.status_code}")
            continue

        if resp.status_code >= 400:
            raise PostprocessError(
                f"bg-removal HTTP {resp.status_code} for frame {idx}: {resp.text[:200]}"
            )

        # Success
        try:
            out = Image.open(io.BytesIO(resp.content))
            out.load()
        except Exception as exc:
            raise PostprocessError(
                f"bg-removal returned unparseable bytes for frame {idx}: {exc}"
            ) from exc
        if out.mode != "RGBA":
            out = out.convert("RGBA")
        if out.size != image.size:
            out = out.resize(image.size, Image.LANCZOS)
        return out

    # Loop exited without returning — retries exhausted
    raise PostprocessError(
        f"bg-removal exhausted {BG_REMOVAL_MAX_ATTEMPTS} attempts for frame {idx}: {last_error}"
    )


def remove_bg_batch(frames: List[Image.Image]) -> List[Image.Image]:
    if not BG_REMOVAL_URL:
        raise PostprocessError(
            "BG_REMOVAL_URL is not set — required when producing alpha WebP"
        )
    log.info(
        "BG removal: %d frames via %s (parallel=%d, max_attempts=%d)",
        len(frames), BG_REMOVAL_URL, BG_REMOVAL_PARALLEL, BG_REMOVAL_MAX_ATTEMPTS,
    )
    # Shared client with connection pool + keepalive + HTTP/2 off (Cloudflare
    # can be flaky with h2 for multipart). Shared across all worker threads.
    limits = httpx.Limits(
        max_connections=max(2, BG_REMOVAL_PARALLEL * 2),
        max_keepalive_connections=BG_REMOVAL_PARALLEL,
    )
    timeout = httpx.Timeout(BG_REMOVAL_TIMEOUT, connect=15.0)
    with httpx.Client(
        limits=limits,
        timeout=timeout,
        http2=False,
        headers={"Connection": "keep-alive"},
    ) as client:
        with ThreadPoolExecutor(max_workers=BG_REMOVAL_PARALLEL) as pool:
            results = list(pool.map(
                lambda pair: _remove_bg_one(pair[1], pair[0], client=client),
                enumerate(frames),
            ))
    return results


# ---------------------------------------------------------------------------
# Encode WebM with alpha (VP9 + yuva420p) — primary production format
# ---------------------------------------------------------------------------
# This is the preferred output: significantly smaller than animated WebP at
# equivalent visual quality for video-like loops. Requires ffmpeg with a
# working libvpx-vp9 alpha implementation.
#
# Known bug: Homebrew's ffmpeg 8.1 (macOS) silently drops alpha during
# libvpx-vp9 yuva420p encoding — the output file has `alpha_mode=1` tag but
# the actual alpha plane is missing. Linux builds (Runpod, Debian/Ubuntu
# containers) work fine. Tracked via _verify_webm_alpha below which warns
# if the output has no alpha data.
def encode_alpha_webm(
    frames_rgba: List[Image.Image], fps: int, out_path: Path,
) -> None:
    if not frames_rgba:
        raise PostprocessError("No frames to encode")
    ffmpeg = _ensure_bin("ffmpeg")
    w, h = frames_rgba[0].size
    # libvpx-vp9 needs even dimensions for yuva420p
    if w % 2 or h % 2:
        new_w = w + (w % 2)
        new_h = h + (h % 2)
        log.warning("Padding %dx%d -> %dx%d for yuva420p compat", w, h, new_w, new_h)
        padded: List[Image.Image] = []
        for f in frames_rgba:
            canvas = Image.new("RGBA", (new_w, new_h), (0, 0, 0, 0))
            canvas.paste(f, (0, 0))
            padded.append(canvas)
        frames_rgba = padded
        w, h = new_w, new_h

    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libvpx-vp9",
        "-pix_fmt", "yuva420p",
        "-b:v", "0", "-crf", "32",
        "-row-mt", "1", "-deadline", "good", "-cpu-used", "4",
        "-auto-alt-ref", "0",
        str(out_path),
    ]
    log.info(
        "ffmpeg encode WebM: %dx%d @ %dfps -> %s", w, h, fps, out_path.name,
    )
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for f in frames_rgba:
            if f.mode != "RGBA":
                f = f.convert("RGBA")
            try:
                proc.stdin.write(f.tobytes())
            except BrokenPipeError:
                break
    finally:
        try:
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
    stderr = proc.stderr.read() if proc.stderr else b""
    proc.wait()
    if proc.returncode != 0:
        raise PostprocessError(
            f"ffmpeg encode failed ({proc.returncode}): "
            f"{stderr.decode('utf-8', errors='replace')[:400]}"
        )
    sz = out_path.stat().st_size
    per_frame = sz / max(1, len(frames_rgba))
    log.info(
        "WebM size: %d bytes total (%.1f KB, %.1f KB/frame) — %d frames %dx%d @ %dfps",
        sz, sz / 1024, per_frame / 1024, len(frames_rgba), w, h, fps,
    )
    _verify_webm_alpha(out_path)


def _verify_webm_alpha(webm_path: Path) -> None:
    """Best-effort sanity check: does the encoded WebM actually carry alpha?
    If not, log a loud warning — on macOS Homebrew ffmpeg 8.1 this silently
    fails and the output looks opaque."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return
    try:
        # alphaextract fails with "Requested planes not available" if no alpha
        check = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(webm_path),
             "-vf", "alphaextract", "-frames:v", "1", "-f", "null", "-"],
            capture_output=True, timeout=15,
        )
        stderr = check.stderr.decode("utf-8", errors="replace")
        if check.returncode != 0 or "Requested planes not available" in stderr:
            log.warning(
                "WebM alpha verification FAILED — the file was encoded without an "
                "alpha plane. This usually means your ffmpeg build has a broken "
                "libvpx-vp9 alpha path (known issue on Homebrew ffmpeg 8.1). "
                "Use output_format='webp' as fallback, or re-encode on Linux."
            )
    except Exception as exc:
        log.debug("alpha verification skipped: %s", exc)


# ---------------------------------------------------------------------------
# Encode animated WebP with alpha — fallback / alternative format
# ---------------------------------------------------------------------------
# We use animated WebP (via Pillow) instead of WebM/VP9 because:
#   1. Pillow's WebP encoder handles alpha reliably across platforms — no
#      ffmpeg/libvpx version drama (current ffmpeg builds have known issues
#      with libvpx-vp9 yuva420p output where alpha gets silently dropped).
#   2. Browser support is universal (Chromium, Firefox, Safari).
#   3. Game engines: Cocos Creator native; Pixi.js/Phaser via image-element
#      animation; Unity needs a tiny plugin.
#   4. File sizes are competitive with VP9+alpha for short loops (~5s).
def encode_animated_webp(
    frames_rgba: List[Image.Image], fps: int, out_path: Path,
) -> None:
    if not frames_rgba:
        raise PostprocessError("No frames to encode")

    # Normalize all frames to RGBA + same size as the first frame
    base_size = frames_rgba[0].size
    normalized: List[Image.Image] = []
    for f in frames_rgba:
        if f.mode != "RGBA":
            f = f.convert("RGBA")
        if f.size != base_size:
            f = f.resize(base_size, Image.LANCZOS)
        normalized.append(f)

    # Per-frame duration in milliseconds (WebP stores integer ms)
    duration_ms = max(1, int(round(1000.0 / max(1, fps))))

    log.info(
        "Encoding animated WebP: %d frames %dx%d @ %dfps (q=%d method=%d lossless=%s) -> %s",
        len(normalized), base_size[0], base_size[1], fps,
        WEBP_QUALITY, WEBP_METHOD, WEBP_LOSSLESS, out_path.name,
    )

    save_kwargs = dict(
        format="WebP",
        save_all=True,
        append_images=normalized[1:],
        duration=duration_ms,
        loop=0,                # 0 = loop forever
        method=max(0, min(6, WEBP_METHOD)),
        minimize_size=WEBP_MINIMIZE_SIZE,
        allow_mixed=True,      # per-frame lossy/lossless autoselect
    )
    if WEBP_LOSSLESS:
        save_kwargs["lossless"] = True
        save_kwargs["quality"] = 100
    else:
        save_kwargs["lossless"] = False
        save_kwargs["quality"] = max(1, min(100, WEBP_QUALITY))

    try:
        normalized[0].save(out_path, **save_kwargs)
    except Exception as exc:
        raise PostprocessError(f"WebP encode failed: {exc}") from exc

    sz = out_path.stat().st_size
    per_frame = sz / max(1, len(normalized))
    log.info(
        "WebP size: %d bytes total (%.1f KB total, %.1f KB/frame) — %d frames %dx%d @ %dfps",
        sz, sz / 1024, per_frame / 1024, len(normalized), base_size[0], base_size[1], fps,
    )


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def to_alpha_outputs(
    mp4_path: Path,
    *,
    webm_path: Optional[Path] = None,
    webp_path: Optional[Path] = None,
) -> dict:
    """End-to-end MP4 → one or both alpha-preserving outputs.

    Runs the expensive parts (frame extract + bg-removal) once, then encodes
    into whichever format(s) were requested. At least one of webm_path/webp_path
    must be non-None.
    """
    if webm_path is None and webp_path is None:
        raise PostprocessError("to_alpha_outputs: at least one output path required")

    frames = extract_frames(mp4_path)
    rgba = remove_bg_batch(frames)
    w, h = rgba[0].size

    meta: dict = {
        "frame_count": len(rgba),
        "fps": OUTPUT_FPS,
        "width": w,
        "height": h,
    }

    if webm_path is not None:
        encode_alpha_webm(rgba, OUTPUT_FPS, webm_path)
        meta["webm_size_bytes"] = webm_path.stat().st_size
    if webp_path is not None:
        encode_animated_webp(rgba, OUTPUT_FPS, webp_path)
        meta["webp_size_bytes"] = webp_path.stat().st_size

    return meta
