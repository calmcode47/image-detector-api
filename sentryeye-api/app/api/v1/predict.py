import logging
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from app.ml.inference import run_inference
from app.ml.loader import increment_request_count
from app.core.auth import verify_api_key
from app.schemas.predict import PredictionResult, BatchPredictionResponse, BatchPredictionItem
from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/predict",
    response_model=PredictionResult,
    summary="Predict single image",
    description="Upload one image (JPEG, PNG, WEBP). Returns label, confidence, and optional Grad-CAM heatmap.",
)
async def predict_single(
    file: UploadFile = File(..., description="Image file to classify"),
    gradcam: bool = Query(True, description="Include Grad-CAM overlay in response"),
    tta: bool = Query(True, description="Use Test-Time Augmentation for better accuracy"),
    _: str = Depends(verify_api_key),
):
    # Validate file type
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type: {file.content_type}. Use JPEG, PNG, or WEBP.",
        )

    # Validate file size
    image_bytes = await file.read()
    size_mb = len(image_bytes) / (1024 * 1024)
    if size_mb > settings.MAX_IMAGE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"Image too large: {size_mb:.1f}MB. Limit is {settings.MAX_IMAGE_SIZE_MB}MB.",
        )

    try:
        result = run_inference(image_bytes, use_tta=tta, generate_gradcam=gradcam)
        increment_request_count()
        return result
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"Inference failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Inference failed. Check server logs.")


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    summary="Predict multiple images",
    description="Upload up to 16 images at once. Processes each independently.",
)
async def predict_batch(
    files: list[UploadFile] = File(...),
    gradcam: bool = Query(False, description="Include Grad-CAM (disabled by default for batch)"),
    tta: bool = Query(True),
    _: str = Depends(verify_api_key),
):
    if len(files) > settings.MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"Batch too large: {len(files)} images. Max is {settings.MAX_BATCH_SIZE}.",
        )

    results = []
    successful = 0
    failed = 0

    for f in files:
        try:
            image_bytes = await f.read()
            result = run_inference(image_bytes, use_tta=tta, generate_gradcam=gradcam)
            results.append(BatchPredictionItem(filename=f.filename, result=result))
            successful += 1
            increment_request_count()
        except Exception as e:
            results.append(BatchPredictionItem(filename=f.filename, error=str(e)))
            failed += 1

    return BatchPredictionResponse(
        total=len(files),
        successful=successful,
        failed=failed,
        results=results,
    )
