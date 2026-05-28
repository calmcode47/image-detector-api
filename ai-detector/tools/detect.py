"""
tools/detect.py
─────────────────────────────────────────────────────────────────────
Classifies a single image as REAL or AI-generated using the trained model.

Outputs:
  - Prediction label and confidence score
  - Grad-CAM heatmap visualization showing which region triggered the decision

Usage:
  python tools/detect.py --image path/to/image.jpg
  python tools/detect.py --image path/to/image.jpg --weights weights/detector_best.pth
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent.parent))
from model.architecture import AIDetector

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


def load_model(weights_path: str, device):
    ckpt  = torch.load(weights_path, map_location=device)
    model = AIDetector().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    idx_to_class = {v: k for k, v in ckpt["class_to_idx"].items()}
    return model, idx_to_class


def generate_gradcam(model, input_tensor, pred_idx, device):
    """
    Generates a Grad-CAM heatmap for the target class prediction.
    Uses native PyTorch retain_grad on the backbone features.
    """
    # We need gradients for Grad-CAM
    input_tensor = input_tensor.clone().detach().requires_grad_(True)
    
    # Forward pass
    features = model.backbone(input_tensor)
    features.retain_grad()
    
    pooled = model.pool(features)
    flat = pooled.flatten(1)
    out = model.head(flat)
    
    # Target score
    score = out[0, pred_idx]
    
    # Backward pass
    model.zero_grad()
    score.backward()
    
    # Retrieve gradients and feature maps
    grads = features.grad[0]       # (1280, 7, 7)
    f_maps = features[0].detach()  # (1280, 7, 7)
    
    # Global average pooling of gradients to get importance weights
    weights = grads.mean(dim=(1, 2))  # (1280,)
    
    # Weighted sum of feature maps
    cam = torch.zeros(f_maps.shape[1:], dtype=torch.float32, device=device)
    for i, w in enumerate(weights):
        cam += w * f_maps[i]
        
    # ReLU to keep only positive contributing features
    cam = torch.clamp(cam, min=0)
    
    # Min-max scale
    if cam.max() > 0:
        cam = cam / cam.max()
        
    return cam.cpu().numpy()


def save_visualization(image_path: str, heatmap: np.ndarray, pred_class: str, confidence: float, out_path: Path):
    """Overlays the Grad-CAM heatmap onto the original image and saves it."""
    orig_img = cv2.imread(image_path)
    if orig_img is None:
        return None
        
    h, w, _ = orig_img.shape
    
    # Resize heatmap to match original image size
    heatmap_resized = cv2.resize(heatmap, (w, h))
    
    # Convert to 8-bit image and apply colormap
    heatmap_color = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_color, cv2.COLORMAP_JET)
    
    # Overlay heatmap on original image (60% original, 40% heatmap)
    overlay = cv2.addWeighted(orig_img, 0.6, heatmap_color, 0.4, 0)
    
    # Add label text on the image
    text = f"Pred: {pred_class.upper()} ({confidence:.1f}%)"
    color = (0, 0, 255) if pred_class == "ai" else (0, 255, 0)
    
    # Elegant text background
    cv2.rectangle(overlay, (10, 10), (int(w * 0.6), 55), (0, 0, 0), -1)
    cv2.putText(overlay, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    
    cv2.imwrite(str(out_path), overlay)
    return out_path


def detect(image_path: str, weights_path: str):
    image_path_obj = Path(image_path)
    if not image_path_obj.exists():
        print(f"❌  Error: Image not found at {image_path}")
        sys.exit(1)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")

    model, idx_to_class = load_model(weights_path, device)
    
    # Load and preprocess image
    img = Image.open(image_path).convert("RGB")
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    input_tensor = tf(img).unsqueeze(0).to(device)

    # Standard forward pass for prediction
    with torch.no_grad():
        out = model(input_tensor)
        probs = F.softmax(out, dim=1)[0]
        pred_idx = out.argmax(dim=1).item()
    
    pred_class = idx_to_class[pred_idx]
    confidence = probs[pred_idx].item() * 100

    # Output detailed results to console
    print(f"\n{'='*55}")
    print(f"  🔍  AI IMAGE DETECTOR — INFERENCE")
    print(f"{'='*55}")
    print(f"  Image File  : {image_path_obj.name}")
    print(f"  Prediction  : {pred_class.upper()}")
    print(f"  Confidence  : {confidence:.2f}%")
    print(f"  Breakdown   :")
    for i, cls in idx_to_class.items():
        print(f"    - {cls:<6} : {probs[i]*100:.2f}%")
    print(f"{'='*55}")

    # Generate Explainable AI (XAI) Grad-CAM heatmap
    try:
        heatmap = generate_gradcam(model, input_tensor, pred_idx, device)
        
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        vis_path = results_dir / f"detect_{image_path_obj.stem}.jpg"
        
        saved_path = save_visualization(image_path, heatmap, pred_class, confidence, vis_path)
        if saved_path:
            print(f"  💡  Visual explanation (Grad-CAM) saved to:")
            print(f"      → {saved_path}")
            print(f"      (Red areas show where the model focused most)")
            print(f"{'='*55}\n")
    except Exception as e:
        print(f"  (Could not generate Grad-CAM visualization: {e})\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to the image to classify")
    parser.add_argument("--weights", default="weights/detector_best.pth", help="Path to trained weights")
    args = parser.parse_args()
    detect(args.image, args.weights)
