import psutil
import torch
from fastapi import APIRouter
from app.ml.loader import (
    get_model,
    get_device_obj,
    get_model_version,
    get_uptime,
    get_request_count,
    get_calibration,
)
from app.schemas.health import HealthResponse, MemoryInfo

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="API health check",
    description="Returns model status, device info, memory usage, and uptime.",
)
async def health_check():
    model = get_model()
    device = get_device_obj()
    mem = psutil.virtual_memory()

    calibration = get_calibration()

    return HealthResponse(
        status="healthy" if model is not None else "down",
        model_loaded=model is not None,
        model_version=get_model_version(),
        device=str(device),
        threshold=calibration.get("threshold", 0.5),
        uptime_seconds=round(get_uptime(), 2),
        memory=MemoryInfo(
            total_gb=round(mem.total / 1e9, 2),
            used_gb=round(mem.used / 1e9, 2),
            available_gb=round(mem.available / 1e9, 2),
            percent_used=mem.percent,
        ),
        requests_served=get_request_count(),
    )
