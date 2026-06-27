from pydantic import BaseModel
from typing import Optional


class MemoryInfo(BaseModel):
    total_gb: float
    used_gb: float
    available_gb: float
    percent_used: float


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str                        # "healthy" | "degraded" | "down"
    model_loaded: bool
    model_version: str
    device: str                        # "mps" | "cuda" | "cpu"
    threshold: float = 0.5             # Calibrated AI detection threshold
    uptime_seconds: float
    memory: MemoryInfo
    requests_served: int
    api_version: str = "v1"
