import torch
import torch.nn.functional as F
import numpy as np
import cv2
import base64
import io
from PIL import Image
from torchvision import transforms


def generate_gradcam_overlay(
    model,
    device,
    pil_image: Image.Image,
    transform,
    target_class_idx: int = 0,
) -> str:
    """
    Generate a Grad-CAM heatmap and return as a base64-encoded PNG string.
    
    Assumes the model has a convolutional layer accessible as model.backbone.layer4
    (adjust to your actual V3 architecture attribute name).
    """
    model.eval()
    tensor = transform(pil_image).unsqueeze(0).to(device)
    tensor.requires_grad_(True)

    # ── Hook setup ─────────────────────────────────────────────────────────────
    activations = []
    gradients = []

    # IMPORTANT: Update 'model.backbone.layer4' to match your V3 architecture
    target_layer = model.spatial_backbone.layer4  # Adjusted for architecture_v3.py (SentryEyeV3)

    def forward_hook(_, __, output):
        activations.append(output.detach())

    def backward_hook(_, __, grad_output):
        gradients.append(grad_output[0].detach())

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    # ── Forward + backward on the predicted class logit ─────────────────────
    output = model(tensor)
    class_score = output[0, target_class_idx]
    model.zero_grad()
    class_score.backward()

    fwd_handle.remove()
    bwd_handle.remove()

    # ── CAM computation ────────────────────────────────────────────────────────
    grads = gradients[0]
    acts = activations[0]
    weights = grads.mean(dim=[2, 3], keepdim=True)
    cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    # ── Overlay on original image ──────────────────────────────────────────────
    original = np.array(pil_image.resize((224, 224)))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (0.5 * original + 0.5 * heatmap).astype(np.uint8)

    # ── Encode to base64 ───────────────────────────────────────────────────────
    pil_overlay = Image.fromarray(overlay)
    buffer = io.BytesIO()
    pil_overlay.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
