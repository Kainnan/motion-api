from fastapi import APIRouter, HTTPException

from app.models.schemas import ProcessRequest, ProcessResponse
from app.services.pipeline import run_pipeline
from app.utils.errors import MotionAPIError
from app.utils.logger import get_logger

router = APIRouter()
log = get_logger(__name__)


@router.post("/process", response_model=ProcessResponse)
def process(req: ProcessRequest) -> ProcessResponse:
    try:
        return run_pipeline(req)
    except MotionAPIError as exc:
        log.error("Pipeline error: %s", exc.message)
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception as exc:  # pragma: no cover - defensive catch-all
        log.exception("Unexpected pipeline failure")
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}") from exc
