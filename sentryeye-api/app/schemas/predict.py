from pydantic import BaseModel, Field
from typing import Optional
import base64


class PredictionResult(BaseModel):
    """Single image prediction result."""
    model_config = {"protected_namespaces": ()}

    label: str = Field(..., description="'AI_GENERATED' or 'REAL_PHOTO'")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in the predicted label (0-1)")
    is_ai_generated: bool = Field(..., description="True if image is AI-generated")
    ai_probability: float = Field(..., ge=0.0, le=1.0, description="Probability image is AI-generated")
    real_probability: float = Field(..., ge=0.0, le=1.0, description="Probability image is a real photo")
    raw_score: float = Field(..., description="Raw AI-class logit before threshold")
    threshold_used: float = Field(..., description="Calibrated decision threshold")
    raw_ai_probability: Optional[float] = Field(None, ge=0.0, le=1.0, description="Unadjusted model AI probability")
    raw_real_probability: Optional[float] = Field(None, ge=0.0, le=1.0, description="Unadjusted model real probability")
    ensemble_ai_probability: Optional[float] = Field(None, ge=0.0, le=1.0, description="Fused ensemble AI score used for classification")
    fft_artifact_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="FFT frequency-domain artifact score")
    hard_ai_similarity: Optional[float] = Field(None, ge=0.0, le=1.0, description="Perceptual-hash similarity to known hard AI cases")
    gradcam_overlay: Optional[str] = Field(
        None, description="Base64-encoded Grad-CAM heatmap (PNG)"
    )
    inference_ms: float = Field(..., description="Inference time in milliseconds")
    model_version: str = Field(..., description="Model version used (v3/v2/v1)")


class BatchPredictionItem(BaseModel):
    """One item in a batch prediction response."""
    filename: str
    result: Optional[PredictionResult] = None
    error: Optional[str] = None


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    total: int
    successful: int
    failed: int
    results: list[BatchPredictionItem]


class ErrorResponse(BaseModel):
    """Structured error response."""
    error: str
    detail: Optional[str] = None
    status_code: int
