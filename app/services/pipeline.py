"""End-to-end orchestration of the /process pipeline.

Flow:
    1. Download the input ZIP
    2. Extract PNG/WebP images
    3. For each image: submit to the video-diffusion backend, wait, download MP4
    4. Pack results + manifest into output ZIP
    5. Upload (or mock-store) the output
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import List

from app.models.schemas import (
    ManifestResult,
    ProcessOptions,
    ProcessRequest,
    ProcessResponse,
    ProcessedItem,
)
from app.services import image_service, postprocess_service, transport, video_diffusion_service, zip_service
from app.utils.errors import InvalidImageError, MotionAPIError
from app.utils.logger import get_logger

log = get_logger(__name__)


def _safe_stem(path: Path) -> str:
    return path.stem.replace(" ", "_")


def _build_prompt(options: ProcessOptions) -> str:
    """Compose the prompt sent to the diffusion model.

    `style` is a short tag; `direction` is the richer creative input.
    Both are concatenated so the model sees everything.
    """
    parts = [p.strip() for p in (options.style, options.direction) if p and p.strip()]
    return ". ".join(parts) if parts else "smooth, natural animation; subtle motion; cinematic lighting"


def run_pipeline(req: ProcessRequest) -> ProcessResponse:
    options = req.options
    log.info(
        "Pipeline start: zip=%s duration=%.1fs style=%r",
        req.zip_url, options.duration_sec, options.style,
    )

    backend = os.environ.get("VIDEO_BACKEND", "runway").lower()
    backend_model = os.environ.get("RUNWAY_MODEL", "gen4_turbo") if backend == "runway" else ""

    with tempfile.TemporaryDirectory(prefix="motion_api_") as tmp:
        tmp_dir = Path(tmp)
        input_zip = tmp_dir / "input.zip"
        extract_dir = tmp_dir / "input"
        out_dir = tmp_dir / "output"
        out_zip = tmp_dir / "output.zip"

        # 1. Download
        transport.download_zip(str(req.zip_url), input_zip)

        # 2. Extract
        image_paths = zip_service.safe_extract_zip(input_zip, extract_dir)

        # 3. Prepare output structure
        animations_dir = out_dir / "animations"
        previews_dir = out_dir / "previews"
        motion_dir = out_dir / "motion"
        animations_dir.mkdir(parents=True, exist_ok=True)
        motion_dir.mkdir(parents=True, exist_ok=True)
        if options.keep_preview_mp4:
            previews_dir.mkdir(parents=True, exist_ok=True)

        prompt = _build_prompt(options)
        items: List[ProcessedItem] = []

        for image_path in image_paths:
            stem = _safe_stem(image_path)
            try:
                img = image_service.load_image(image_path)
            except InvalidImageError as exc:
                log.warning("Skipping %s: %s", image_path.name, exc)
                continue

            want_webm = options.produce_alpha and options.output_format in ("webm", "both")
            want_webp = options.produce_alpha and options.output_format in ("webp", "both")
            webm_path = animations_dir / f"{stem}.webm" if want_webm else None
            webp_path = animations_dir / f"{stem}.webp" if want_webp else None
            preview_path = previews_dir / f"{stem}.mp4" if options.keep_preview_mp4 else None
            motion_path = motion_dir / f"{stem}.json" if options.generate_motion_json else None

            # 4. Diffusion API call (blocking, polls until done)
            video_tmp, meta = video_diffusion_service.generate_video(
                image=img,
                prompt=prompt,
                duration_sec=options.duration_sec,
                seed=options.seed,
            )

            postprocess_meta: dict = {}
            try:
                # 5a. Optional: post-process to alpha-preserving format(s)
                if webm_path is not None or webp_path is not None:
                    postprocess_meta = postprocess_service.to_alpha_outputs(
                        video_tmp, webm_path=webm_path, webp_path=webp_path,
                    )

                # 5b. Optional: keep the raw MP4 as preview (debug)
                if preview_path is not None:
                    shutil.copy2(str(video_tmp), str(preview_path))
            finally:
                if video_tmp.exists():
                    video_tmp.unlink(missing_ok=True)

            if motion_path:
                motion_path.write_text(json.dumps({
                    "name": stem,
                    "prompt": prompt,
                    "style": options.style,
                    "direction": options.direction,
                    "duration_sec": options.duration_sec,
                    "seed": options.seed,
                    **meta,
                    **postprocess_meta,
                }, indent=2))

            items.append(ProcessedItem(
                name=stem,
                alpha_webm=f"animations/{webm_path.name}" if webm_path else None,
                alpha_webp=f"animations/{webp_path.name}" if webp_path else None,
                preview_mp4=f"previews/{preview_path.name}" if preview_path else None,
                motion_json=f"motion/{motion_path.name}" if motion_path else None,
                prompt=prompt,
                model=meta.get("model", ""),
                task_id=meta.get("task_id", ""),
                frame_count=postprocess_meta.get("frame_count"),
                fps=postprocess_meta.get("fps"),
                webm_size_bytes=postprocess_meta.get("webm_size_bytes"),
                webp_size_bytes=postprocess_meta.get("webp_size_bytes"),
            ))

        if not items:
            raise MotionAPIError(
                "No valid images could be processed from the ZIP", status_code=400,
            )

        # 5. Manifest
        manifest = ManifestResult(
            status="ok",
            duration_sec=options.duration_sec,
            backend=backend,
            model=backend_model,
            processed_count=len(items),
            items=items,
        )
        (out_dir / "manifest.result.json").write_text(
            json.dumps(manifest.model_dump(), indent=2)
        )

        # 6. Pack + upload
        zip_service.pack_directory(out_dir, out_zip)
        output_url = transport.upload_zip(
            out_zip, str(req.upload_url) if req.upload_url else None,
        )

        log.info("Pipeline done: %d item(s) -> %s", len(items), output_url)

        return ProcessResponse(
            status="ok",
            output_zip_url=output_url,
            processed_count=len(items),
            items=items,
        )
