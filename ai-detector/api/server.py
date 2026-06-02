"""
api/server.py
─────────────────────────────────────────────────────────────────────
FastAPI Backend Server for the AI Image Detector.

Provides:
  - Root route (/) serving the premium static frontend HTML
  - Prediction API (/api/predict) executing model inference and returning
    class probabilities along with a base64-encoded Grad-CAM explanation heatmap.
"""

import base64
import io
import os
import sys
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
from torchvision import transforms

# Add project root to path for model imports
sys.path.insert(0, str(Path(__file__).parent.parent))

app = FastAPI(title="AI Image Detector API", version="2.0.0")

# Setup constants
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

WEIGHTS_V2  = "weights/detector_v2_best.pth"
CALIBRATION = "weights/calibration.json"

# Global variables for model, classes, and threshold config
model = None
idx_to_class = {}
model_version = "v1"
threshold = 0.5
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def load_config():
    """Load calibrated threshold. Fall back to 0.35 if not calibrated."""
    cal_path = Path(CALIBRATION)
    if cal_path.exists():
        with open(cal_path) as f:
            cfg = json.load(f)
        return cfg.get("threshold", 0.35), cfg.get("weights", WEIGHTS_V2)
    # Fallback if V2 best weights exist but no calibration file
    if Path(WEIGHTS_V2).exists():
        return 0.35, WEIGHTS_V2
    return 0.5, "weights/detector_best.pth"


@app.on_event("startup")
def startup_event():
    """Loads the model and class mapping on startup."""
    global model, idx_to_class, threshold, model_version
    
    threshold, weights_path = load_config()
    weights_path = Path(weights_path)
    
    if not weights_path.exists():
        # Try a general fallback
        if Path("weights/detector_best.pth").exists():
            weights_path = Path("weights/detector_best.pth")
            model_version = "v1"
            threshold = 0.5
        else:
            print(f"❌  Error: No weights files found. Please run training first!")
            return
        
    try:
        ckpt = torch.load(weights_path, map_location=device)
        model_version = ckpt.get("model_version", "v1")
        
        if model_version in ["v2", "v3"]:
            from model.architecture_v2 import SentryEyeV2
            model = SentryEyeV2().to(device)
        else:
            from model.architecture import AIDetector
            model = AIDetector().to(device)
            
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        idx_to_class = {v: k for k, v in ckpt["class_to_idx"].items()}
        print(f"✅  Model {model_version} loaded successfully on {device} (Class mapping: {idx_to_class})")
        print(f"🎯  Calibrated Threshold: {threshold:.2f}")
    except Exception as e:
        print(f"❌  Error loading model: {e}")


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
        
        if model_version in ["v2", "v3"]:
            # Forward pass V2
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
        print(f"⚠️  Error in Grad-CAM generation: {e}")
        return ""


@app.post("/api/predict")
async def predict_image(file: UploadFile = File(...)):
    """Accepts an image upload, returns predictions and a Grad-CAM overlay."""
    global model, idx_to_class, threshold
    
    if model is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Model weights are not loaded. Run training first!"}
        )
        
    try:
        # Read uploaded image bytes
        contents = await file.read()
        img_pil = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Resize and normalize for classification
        tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
        input_tensor = tf(img_pil).unsqueeze(0).to(device)
        
        # Classification prediction
        with torch.no_grad():
            out = model(input_tensor)
            probs = F.softmax(out, dim=1)[0]
            
        ai_idx = 0 if idx_to_class.get(0) == "ai" else 1
        real_idx = 1 - ai_idx
        
        ai_p = probs[ai_idx].item()
        real_p = probs[real_idx].item()
        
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
        
        # Generate visual explanation (Grad-CAM)
        gradcam_url = generate_gradcam_overlay(img_pil, input_tensor, pred_idx)
        
        # Return response
        return {
            "prediction": pred_class,
            "verdict": pred_class,
            "confidence": confidence,
            "breakdown": breakdown,
            "ai_probability": ai_p,
            "real_probability": real_p,
            "gradcam": gradcam_url,
            "gradcam_image": gradcam_url,
            "success": True
        }
        
    except Exception as e:
        print(f"❌  Error processing request: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": f"Internal server error: {str(e)}", "success": False}
        )


@app.get("/", response_class=HTMLResponse)
def read_root():
    """Serves the static frontend page."""
    html_path = Path(__file__).parent / "index.html"
    if not html_path.exists():
        return HTMLResponse(
            content="<h1>Frontend HTML file not found</h1><p>Please create index.html in the api directory.</p>",
            status_code=404
        )
        
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/status")
def get_status():
    global model, device
    return {
        "model_loaded": model is not None,
        "device": str(device)
    }
