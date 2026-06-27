"""
api/server.py
─────────────────────────────────────────────────────────────────────
FastAPI Backend Server for the AI Image Detector.

Provides:
  - Root route (/) serving the premium static frontend HTML
  - Prediction API (/api/predict) executing model inference and returning
    class probabilities along with a base64-encoded Grad-CAM explanation heatmap.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional
import asyncio
import base64
import hashlib
import io
import os
import sys
import json
import logging
from pathlib import Path
import psutil

# Record server start time for uptime calculation
_startup_time = datetime.now(timezone.utc)

# Configure once at module level (before app = FastAPI(...))
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger("sentrye.api")

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from PIL import Image, ImageEnhance
from torchvision import transforms

# Add project root to path for model imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Setup constants
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# ADD these TTA transforms:
_TTA_TFS = [
    transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
    transforms.Compose([transforms.Resize((224,224)), transforms.RandomHorizontalFlip(p=1.0),
                        transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
    transforms.Compose([transforms.Resize((256,256)), transforms.CenterCrop(224),
                        transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
    transforms.Compose([transforms.Resize((256,256)),
                        transforms.Lambda(lambda i: i.crop((0,0,224,224))),
                        transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
    transforms.Compose([transforms.Resize((256,256)),
                        transforms.Lambda(lambda i: i.crop((32,32,256,256))),
                        transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
]

WEIGHTS_V4  = "weights/detector_v4_best.pth"
CALIBRATION = "weights/calibration.json"

# Global variables for model, classes, and threshold config
model = None
idx_to_class = {}
ai_class_idx = 0
model_version = "v1"
threshold = 0.5
temperature = 1.0
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def load_config():
    """Load calibrated threshold. Fall back to 0.35 if not calibrated."""
    cal_path = Path(CALIBRATION)
    if cal_path.exists():
        with open(cal_path) as f:
            cfg = json.load(f)
        return cfg.get("threshold", 0.35), cfg.get("weights", WEIGHTS_V4)
    # Fallback: use v4 weights with a conservative threshold
    if Path(WEIGHTS_V4).exists():
        return 0.35, WEIGHTS_V4
    return 0.5, "weights/detector_best.pth"


def _load_model():
    """Loads the model and class mapping."""
    global model, idx_to_class, ai_class_idx, threshold, model_version, temperature
    
    threshold, weights_path = load_config()
    
    # Load temperature from calibration
    temperature = 1.0
    cal_path = Path(CALIBRATION)
    if cal_path.exists():
        try:
            with open(cal_path) as f:
                cfg = json.load(f)
            temperature = cfg.get("temperature", 1.0)
        except Exception:
            pass
            
    weights_path = Path(weights_path)
    
    if not weights_path.exists():
        # Try a general fallback
        if Path("weights/detector_best.pth").exists():
            weights_path = Path("weights/detector_best.pth")
            model_version = "v1"
            threshold = 0.5
        else:
            logger.error("No weights files found. Please run training first!")
            return
        
    try:
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
        model_version = ckpt.get("model_version", "v1")
        
        # v2, v3, v4 all share the same dual-branch SentryEyeV2 architecture.
        # v4 = SentryEyeV3 (which is just a renamed SentryEyeV2 subclass),
        # trained on the expanded multi-generator dataset.
        if model_version in ["v2", "v3", "v4"]:
            from model.architecture_v2 import SentryEyeV2
            model = SentryEyeV2().to(device)
        else:
            from model.architecture import AIDetector
            model = AIDetector().to(device)
            
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        idx_to_class = {v: k for k, v in ckpt["class_to_idx"].items()}
        ai_class_idx = int(ckpt["class_to_idx"]["ai"])
        logger.info("Model %s loaded successfully on %s (Class mapping: %s, ai_idx=%d)",
                    model_version, device, idx_to_class, ai_class_idx)
        logger.info("Calibrated Threshold: %.2f | Temperature: %.2f", threshold, temperature)
    except Exception as e:
        logger.error("Error loading model: %s", e, exc_info=True)


def _warmup():
    """Run one dummy inference to pre-compile MPS kernels.
    Eliminates the ~2 second delay on the first real request."""
    global model, device
    if model is None:
        return
    try:
        dummy = torch.zeros(1, 3, 224, 224, device=device)
        with torch.no_grad():
            model(dummy)
        logger.info("Warm-up pass complete.")
    except Exception as e:
        logger.warning("Warm-up failed (non-critical): %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Loading SentryEye V3 model...")
    _load_model()
    # Warm-up pass — eliminates slow first request
    _warmup()
    logger.info("Model ready ✅")
    yield
    # Shutdown (add any cleanup here if needed)
    logger.info("Shutting down SentryEye API.")


limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="SentryEye API",
    version="3.0.0",
    lifespan=lifespan
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS — allow the Vite frontend and any localhost origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite dev server
        "http://localhost:8000",   # FastAPI itself
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Constants
MAX_UPLOAD_BYTES    = 10 * 1024 * 1024   # 10 MB
MAX_IMAGE_DIMENSION = 4096               # reject images larger than this


def generate_gradcam_overlay(img_pil: Image.Image, input_tensor: torch.Tensor, pred_idx: int) -> str:
    """
    Computes a Grad-CAM focus heatmap, blends it with the original image,
    and returns a base64 data URL.
    """
    global model, model_version
    if model is None:
        return ""
        
    try:
        # Clone tensor and enable gradients
        input_tensor = input_tensor.clone().detach().requires_grad_(True)
        
        if model_version in ["v2", "v3", "v4"]:
            # Forward pass for dual-branch architecture (v2/v3/v4)
            features = model.get_spatial_features(input_tensor)
            features.retain_grad()
            
            sp = model.spatial_pool(features).flatten(1)
            fr = model.freq_branch(input_tensor)
            fused = torch.cat([sp, fr], dim=1)
            out = model.head(fused)
        else:
            # Forward pass V1
            features = model.backbone(input_tensor)
            features.retain_grad()
            
            pooled = model.pool(features)
            flat = pooled.flatten(1)
            out = model.head(flat)
            
        # Class score
        score = out[0, pred_idx]
        
        # Backward pass
        model.zero_grad()
        score.backward()
        
        # Retrieve gradients and feature maps
        grads = features.grad[0]       # (1280, 7, 7)
        f_maps = features[0].detach()  # (1280, 7, 7)
        
        # Calculate weights (global average pooling of gradients)
        weights = grads.mean(dim=(1, 2))  # (1280,)
        
        # Weighted combination of feature maps
        cam = torch.zeros(f_maps.shape[1:], dtype=torch.float32, device=device)
        for i, w in enumerate(weights):
            cam += w * f_maps[i]
            
        # Apply ReLU to keep positive contributions
        cam = torch.clamp(cam, min=0)
        
        # Scale to [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()
            
        cam_np = cam.cpu().numpy()
        
        # Prepare original image in OpenCV BGR format
        orig_np = np.array(img_pil)
        # Handle grayscale or RGBA conversions
        if len(orig_np.shape) == 2:
            orig_np = cv2.cvtColor(orig_np, cv2.COLOR_GRAY2RGB)
        elif orig_np.shape[2] == 4:
            orig_np = cv2.cvtColor(orig_np, cv2.COLOR_RGBA2RGB)
            
        orig_bgr = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
        h, w, _ = orig_bgr.shape
        
        # Resize heatmap and convert to Jet colormap
        heatmap_resized = cv2.resize(cam_np, (w, h))
        heatmap_color = np.uint8(255 * heatmap_resized)
        heatmap_color = cv2.applyColorMap(heatmap_color, cv2.COLORMAP_JET)
        
        # Blend: 60% original image, 40% heatmap color
        overlay = cv2.addWeighted(orig_bgr, 0.6, heatmap_color, 0.4, 0)
        
        # Encode as PNG bytes and convert to base64 string
        _, encoded_img = cv2.imencode(".png", overlay)
        b64_data = base64.b64encode(encoded_img).decode("utf-8")
        
        return f"data:image/png;base64,{b64_data}"
    except Exception as e:
        logger.warning("Error in Grad-CAM generation: %s", e)
        return ""
def _predict(pil_img: Image.Image) -> dict:
    global model, device, threshold, ai_class_idx, temperature
    _device = device
    _model = model
    _threshold = threshold
    _temp = temperature if 'temperature' in globals() else 1.0
    ai_idx = ai_class_idx
    
    ai_probs = []
    with torch.no_grad():
        for tf in _TTA_TFS:
            x = tf(pil_img.convert("RGB")).unsqueeze(0).to(_device)
            probs = F.softmax(_model(x) / _temp, dim=1)[0]
            ai_probs.append(probs[ai_idx].item())

    ai_p   = sum(ai_probs) / len(ai_probs)
    real_p = 1 - ai_p
    return {
        "verdict":          "AI_GENERATED" if ai_p >= _threshold else "REAL_PHOTO",
        "confidence":       round(max(ai_p, real_p) * 100, 1),
        "ai_probability":   round(ai_p * 100, 1),
        "real_probability": round(real_p * 100, 1),
    }


def _predict_sync(img_pil: Image.Image, explain: bool) -> dict:
    """Synchronous inference — runs in thread pool via asyncio.to_thread."""
    global model, ai_class_idx, threshold, device
    
    # Classification prediction using TTA
    res = _predict(img_pil)
    
    ai_idx = ai_class_idx
    real_idx = 1 - ai_idx
    
    ai_p = round(res["ai_probability"] / 100.0, 3)
    real_p = round(res["real_probability"] / 100.0, 3)
    
    # Determine prediction class using the calibrated threshold
    if ai_p >= threshold:
        pred_class = "ai"
        pred_idx = ai_idx
        confidence = ai_p
    else:
        pred_class = "real"
        pred_idx = real_idx
        confidence = real_p
        
    # Prepare breakdown dictionary
    breakdown = {
        "ai": ai_p,
        "real": real_p
    }
    
    # Generate visual explanation (Grad-CAM) only if requested
    gradcam_url = None
    if explain:
        try:
            input_tensor = _TTA_TFS[0](img_pil).unsqueeze(0).to(device)
            gradcam_url = generate_gradcam_overlay(img_pil, input_tensor, pred_idx)
        except Exception as e:
            logger.warning("Error in Grad-CAM generation: %s", e)
            
    # Return response dict
    return {
        "prediction": pred_class,
        "verdict": "AI_GENERATED" if pred_class == "ai" else "REAL_PHOTO",
        "confidence": round(confidence * 100, 1),
        "breakdown": breakdown,
        "ai_probability": round(ai_p * 100, 1),
        "real_probability": round(real_p * 100, 1),
        "gradcam": gradcam_url,
        "gradcam_image": gradcam_url,
        "success": True
    }


def _log_prediction(contents: bytes, result: dict):
    """Log prediction metadata for drift detection. No image content stored."""
    image_hash = hashlib.sha256(contents).hexdigest()[:16]
    entry = {
        "ts":          datetime.utcnow().isoformat(),
        "image_hash":  image_hash,
        "verdict":     result["verdict"],
        "confidence":  result["confidence"],
        "ai_prob":     result["ai_probability"],
        "real_prob":   result["real_probability"],
    }
    log_path = Path("logs/predictions.jsonl")
    log_path.parent.mkdir(exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")


@app.post("/api/predict")
@limiter.limit("30/minute")    # 30 requests per minute per IP
async def predict_image(request: Request, file: UploadFile = File(...), explain: Optional[bool] = False):
    """Accepts an image upload, returns predictions and a Grad-CAM overlay."""
    global model
    
    if model is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Model weights are not loaded. Run training first!"}
        )
        
    try:
        # File size check
        contents = await file.read()
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum allowed size is 10MB."
            )

        # Decode image
        try:
            img_pil = Image.open(io.BytesIO(contents)).convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid image file.")

        # Dimension check — reject ultra-high-res inputs
        w, h = img_pil.size
        if w > MAX_IMAGE_DIMENSION or h > MAX_IMAGE_DIMENSION:
            # Auto-resize instead of rejecting
            img_pil.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION),
                              Image.LANCZOS)
        
        # Run blocking inference in a thread pool — keeps event loop free
        result = await asyncio.to_thread(_predict_sync, img_pil, explain)
        _log_prediction(contents, result)
        return result
        
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error("Error processing request: %s", e)
        return JSONResponse(
            status_code=500,
            content={"error": f"Internal server error: {str(e)}", "success": False}
        )


@app.get("/api/status")
def get_status():
    global model, device
    return {
        "model_loaded": model is not None,
        "device": str(device)
    }


@app.get("/api/health")
async def health():
    """
    Detailed health check for monitoring systems.
    Returns model state, memory usage, and uptime.
    Suitable for Docker HEALTHCHECK and Kubernetes liveness probes.
    """
    global model, device, threshold
    _model = model
    _device = device
    _threshold = threshold

    process      = psutil.Process(os.getpid())
    mem_info     = process.memory_info()
    uptime_secs  = (datetime.now(timezone.utc) - _startup_time).total_seconds()

    return {
        "status":           "ok" if _model is not None else "degraded",
        "model_loaded":     _model is not None,
        "model_version":    "v3",
        "device":           str(_device) if _device else "unknown",
        "threshold":        _threshold,
        "uptime_seconds":   round(uptime_secs),
        "uptime_human":     _format_uptime(uptime_secs),
        "memory_rss_mb":    round(mem_info.rss / 1e6, 1),
        "memory_vms_mb":    round(mem_info.vms / 1e6, 1),
        "timestamp":        datetime.now(timezone.utc).isoformat(),
    }


def _format_uptime(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h}h {m}m {s}s"


from pathlib import Path as FilePath

FRONTEND_DIST = FilePath(__file__).parent.parent / "frontend" / "dist"

# Serve static assets (JS, CSS, images)
if FRONTEND_DIST.exists():
    app.mount(
        "/assets",
        StaticFiles(directory=str(FRONTEND_DIST / "assets")),
        name="assets",
    )

    # Catch-all: serve index.html for all non-API routes
    # This enables React Router client-side navigation
    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        # Check if the requested file exists in FRONTEND_DIST (e.g. favicon.svg, icons.svg)
        if full_path:
            requested_file = FRONTEND_DIST / full_path
            if requested_file.is_file():
                return FileResponse(str(requested_file))
                
        index = FRONTEND_DIST / "index.html"
        if index.exists():
            return FileResponse(str(index))
        raise HTTPException(404, "Frontend not built. Run: npm run build")
else:
    logger.warning("Frontend dist not found. Run: cd frontend && npm run build")
