# SentryEye: A High-Performance Dual-Branch Deep Learning System for Real-vs-AI Image Classification

SentryEye is an end-to-end, highly optimized computer vision pipeline designed to classify photographs as either authentic physical exposures (**REAL**) or synthetic generations (**AI-generated**). 

With the release of **SentryEye V3**, the system achieves maximum generalization by expanding training across a highly diverse **multi-generator dataset** while maintaining its advanced **spatio-frequency dual-branch network architecture**. By analyzing both spatial cues and invisible, high-frequency grid artifacts left by generative upsampling layers in the Fourier domain, SentryEye V3 represents a state-of-the-art defense against modern photorealistic generations (including SDXL and customized Diffusion models).

---

## Project Status Summary & Key Upgrades

The SentryEye framework has transitioned from a purely spatial model (V1) to a robust dual-branch spatio-frequency system (V2), and finally to a highly generalized multi-generator detector (V3). Below is a comparative overview of the current status:

| Feature | SentryEye V1 (Legacy) | SentryEye V2 (Intermediate) | SentryEye V3 (Latest / Current Status) | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Backbone Architecture** | EfficientNet-V2-S (Spatial only) | EfficientNet-V2-S + Custom FFT CNN (Dual-Branch) | **EfficientNet-V2-S + Custom FFT CNN (SentryEyeV3 wrapper)** | Inherits the spatio-frequency model while generalizing parameters over complex boundaries. |
| **Domain Analysis** | RGB Spatial | RGB Spatial + 2D FFT Log-Magnitude Frequency | **RGB Spatial + 2D FFT Log-Magnitude Frequency** | Captures spatial details alongside high-frequency generative upsampling grids. |
| **Generative Sources** | Stable Diffusion v1.5 only | Stable Diffusion v1.5 only | **4 Diverse Generators: SDXL-Turbo, DreamShaper-8, SD 2.1, SD 1.5 DDIM** | Prevents overfitting to a single generator's signature and ensures real-world robustness. |
| **Dataset Size** | Capped at 2,000 images | Capped at 4,000 images (50/50 splits) | **Capped at 4,000 images (Strict 50/50 splits, diverse sources)** | Guarantees balanced class priors across training, validation, and test partitions. |
| **Loss Function** | Cross-Entropy with Label Smoothing | Focal Loss ($\gamma=2.0$, $\alpha=0.75$) | **Focal Loss ($\gamma=2.0$, $\alpha=0.75$) with Gradient Clipping** | Concentrates gradients on hard, boundary-defying samples while avoiding gradient explosions. |
| **JPEG Robustness** | None | Random JPEG Compression Augmentation | **Random JPEG Compression Augmentation ($60$-$95$ quality in $30\%$ of cases)** | Ensures frequency features survive social media platform compression. |
| **Decision Threshold** | Hardcoded 0.50 | Calibrated Validation Threshold (0.65) | **Calibrated Validation Threshold (0.55)** | Mathematically optimized threshold to maximize F1-score and handle cost-asymmetry. |
| **Validation F1-Score** | ~98.0% | 99.1% *(Overfitted to SD 1.5)* | **98.3%** *(Broadly generalized F1)* | Achieves robust, real-world generalized accuracy across highly photorealistic generators. |

---

## Technical Architecture Overview (SentryEye V3)

SentryEye V3 divides concerns between spatial visual cues and mathematical frequency components, fusing them prior to classification:

```mermaid
graph TD
    A[Raw RGB Image] -->|Spatial Branch| B[EfficientNet-V2-S Features]
    A -->|Frequency Branch| C[2D Fast Fourier Transform]
    C -->|Shift & Log-Scale| D[FFT Magnitude Spectrum]
    D -->|Frequency Branch CNN| E[Frequency Feature Map]
    B -->|Adaptive AvgPool| F[Spatial Vector: 1280-dim]
    E -->|Adaptive AvgPool + Head| G[Frequency Vector: 256-dim]
    F & G -->|Concatenate| H[Fused Feature Vector: 1536-dim]
    H -->|Fused Classification Head| I[Logits: 2-dim]
    I -->|Calibrated Threshold Sweep: 0.55| J[Final Verdict: AI or Real]
```

---

## 1. Multi-Generator Dataset Engineering (`data/generate_diverse_v3.py`)

Single-generator detectors suffer from a fatal flaw: they overfit to the exact upsampling grid or interpolation math of that single source (e.g. Bilinear interpolation in Stable Diffusion 1.5). When presented with a modern generator like SDXL, they fail completely.

To solve this, **SentryEye V3** expands the **AI** class with four distinct generative families:

1. **SDXL-Turbo** (`sdxl`):
   - *Characteristics*: Modern, highly photorealistic outputs using Latent Consistency Models (LCM) and adversarial training.
   - *Sampling*: 4 fast inference steps, guidance scale 0.0. Matches the modern "clean" artifact profiles.
2. **DreamShaper-8** (`ds8`):
   - *Characteristics*: Fine-tuned photorealism and artistic styling. Uses advanced DPM++ 2M Karras sampling.
   - *Sampling*: 22 inference steps, guidance scale 7.5.
3. **Stable Diffusion 2.1-base** (`sd21`):
   - *Characteristics*: Utilizes a different CLIP text encoder (OpenCLIP) and native $512\times512$ training resolution.
   - *Sampling*: 25 inference steps, guidance scale 7.5.
4. **Stable Diffusion 1.5 DDIM** (`sd15ddim`):
   - *Characteristics*: Original SD 1.5 weights but with a deterministic DDIM scheduler.
   - *Sampling*: 50 inference steps, guidance scale 7.5.

### Strict 50/50 Splits & Balance (`data/balance_and_prepare.py`)
- **Source Material**: Oxford IIIT Pets (animal closeups) + MS COCO 2017 (diverse natural scenes) for the **REAL** class. The diverse generative mix described above for the **AI** class.
- **Equal Capping**: Capped at exactly **2,000 images per class** (4,000 total images).
- **Split Partitions**:
  * **Train Set ($70\%$)**: 1,400 Real / 1,400 AI
  * **Val Set ($15\%$)**: 300 Real / 300 AI (Used exclusively for threshold calibration and validation monitoring)
  * **Test Set ($15\%$)**: 300 Real / 300 AI (Held-out; strictly touched once for final testing)

---

## 2. Spatio-Frequency Domain Architecture (`model/architecture_v3.py`)

Neural network upsamplers leave characteristic repeating grid patterns (invisible to human eyes) in the frequency spectrum. Real camera sensors, lens diffraction, and physical noise produce completely different, continuous frequency signatures.

SentryEye V3 captures these signatures using a dual-branch neural network:

### Branch 1: Spatial Domain
- **Module**: `EfficientNet-V2-S` features.
- **Input**: Normalised RGB tensor $(B, 3, 224, 224)$.
- **Output**: Pooled feature vector of size $1280$.

### Branch 2: Frequency Domain
- **Fourier Preprocessing Pipeline**:
  1. Grayscale conversion: 
     $$\text{Gray} = 0.299 \cdot R + 0.587 \cdot G + 0.114 \cdot B$$
  2. Compute 2D Fast Fourier Transform: 
     $$\mathcal{F}(x,y) = \text{FFT2}(\text{Gray})$$
  3. Centering: Shift the low-frequency components to the center using `fftshift`.
  4. Magnitude extraction and compression: 
     $$\text{Mag} = \log(1 + |\mathcal{F}(x,y)|)$$
  5. Min-max normalization: Scale the log-magnitude map to the range $[0, 1]$.
- **Convolutional Structure**: A 4-stage convolutional sequence (Conv2D $\to$ BatchNorm $\to$ SiLU $\to$ MaxPool) transforms the $(B, 1, 224, 224)$ frequency map down to $128 \times 4 \times 4$, followed by a fully-connected projection head yielding a $256$-dimensional feature vector.

### Feature Fusion and Classification
The spatial vector ($1280$) and frequency vector ($256$) are concatenated to form a $1536$-dimensional representation. This fused vector is processed by a premium Multi-Layer Perceptron (MLP) classification head:
- `Dropout (p=0.35)` $\to$ `Linear (1536 -> 512)` $\to$ `BatchNorm1d` $\to$ `SiLU` $\to$ `Dropout (p=0.21)` $\to$ `Linear (512 -> 128)` $\to$ `BatchNorm1d` $\to$ `SiLU` $\to$ `Linear (128 -> 2)`.

---

## 3. Stateful Loss & Training Optimization (`model/train_v3.py`)

SentryEye V3 incorporates a stateful, two-phase fine-tuning schedule designed to optimize classification boundaries:

### Focal Loss
Standard Cross-Entropy is swapped out for **Focal Loss** (Lin et al. 2017) to prevent well-classified background samples from dominating the gradient updates:
$$\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
- **Gamma ($\gamma = 2.0$)**: Focuses the model on hard, boundary-defying samples.
- **Alpha ($\alpha = 0.75$)**: Up-weights the AI class relative to the Real class, balancing gradient steps when local variance shifts.

### Two-Phase Training Schedule
- **Phase 1 (Epochs 1-5)**: The spatial backbone is frozen. Only the custom frequency branch and fused classification head are trained (1,619,810 trainable parameters out of 21,797,298) at a learning rate of $3 \times 10^{-4}$ with a Cosine Annealing scheduler.
- **Phase 2 (Epochs 6-20)**: The spatial backbone is unfrozen. The entire network is trained end-to-end. Differential learning rates are used:
  - Spatial Backbone: $3 \times 10^{-5}$ (for subtle adjustments)
  - Frequency Branch & Head: $3 \times 10^{-4}$ (for classification alignment)
- **Gradient Clipping**: Applied with `max_norm=1.0` to stabilize end-to-end optimization.

### V3 Training Performance (`logs/training_v3_log.json`)
The 20-epoch training history shows extremely stable convergence:

* **Epoch 1**: Loss: `0.0343` | Train Acc: `87.07%` | Val Acc: `88.00%`
* **Epoch 5 (End of Phase 1)**: Loss: `0.0184` | Train Acc: `92.50%` | Val Acc: `90.67%`
* **Epoch 6 (Unfrozen Backbone)**: Loss: `0.0154` | Train Acc: `94.39%` | Val Acc: `96.00%`
* **Epoch 10 (Peak Performance)**: Loss: `0.0068` | Train Acc: `98.39%` | Val Acc: **`98.33%`** (Saved as `detector_v3_best.pth`)
* **Epoch 20 (Final Convergence)**: Loss: `0.0011` | Train Acc: `99.57%` | Val Acc: `98.17%`

---

## 4. Decision Threshold Calibration (`tools/calibrate.py`)

Using a rigid $0.50$ decision threshold is often sub-optimal for complex classification boundaries. To solve this, SentryEye V3 includes a post-training calibration stage on the validation split (keeping the test set untouched):

- **Method**: The model predicts the probability of the AI class on all 600 validation images. We sweep the decision threshold from $0.05$ to $0.95$ (incrementing by $0.05$) to find the threshold that maximizes the **F1-Score**.
- **Results**:
  - **Optimal Calibrated Threshold**: **`0.55`**
  - **F1 Score**: **`98.3%`**
  - **Precision**: **`98.0%`**
  - **Recall**: **`98.7%`**
  - **Validation Accuracy**: **`98.3%`**

### Calibration Results Sweep Table:
```text
   Threshold |  AI Prec | AI Recall |   AI F1 |    Acc
  ----------------------------------------------------
        0.05 |    73.3% |    100.0% |   84.6% |  81.8% 
        0.10 |    82.9% |    100.0% |   90.6% |  89.7% 
        0.15 |    87.5% |    100.0% |   93.3% |  92.8% 
        0.20 |    91.2% |    100.0% |   95.4% |  95.2% 
        0.25 |    92.6% |     99.7% |   96.0% |  95.8% 
        0.30 |    94.6% |     99.7% |   97.1% |  97.0% 
        0.35 |    95.5% |     99.7% |   97.6% |  97.5% 
        0.40 |    96.4% |     99.3% |   97.9% |  97.8% 
        0.45 |    97.4% |     98.7% |   98.0% |  98.0% 
        0.50 |    97.7% |     98.7% |   98.2% |  98.2% 
        0.55 |    98.0% |     98.7% |   98.3% |  98.3% ← best F1
        0.60 |    98.0% |     98.0% |   98.0% |  98.0%
        0.65 |    98.0% |     98.0% |   98.0% |  98.0%
        0.70 |    98.3% |     98.0% |   98.2% |  98.2%
        0.75 |    99.0% |     97.0% |   98.0% |  98.0%
        0.80 |    99.0% |     95.3% |   97.1% |  97.2%
        0.85 |    98.9% |     91.7% |   95.2% |  95.3%
        0.90 |    98.9% |     86.3% |   92.2% |  92.7%
        0.95 |    99.1% |     75.0% |   85.4% |  87.2%
```

The calibration metrics are saved to `weights/calibration.json` and loaded automatically by the inference engine and server.

---

## 5. Explainable AI (XAI) & Grad-CAM Integration

To support explainability, SentryEye V3 integrates **Grad-CAM** (Gradient-weighted Class Activation Mapping):
1. Predictions are computed through the fused spatio-frequency head.
2. The gradient of the target class score is computed backwards through the fusion layers and pooled features.
3. The gradients flow directly into the final feature maps of the spatial backbone:
   ```python
   features = model.get_spatial_features(input_tensor)
   # ... spatial pool & frequency branches forward ...
   out = model.head(fused)
   score = out[0, pred_idx]
   score.backward()
   ```
4. The gradients are pooled and applied to the spatial activations, generating a 2D activation heatmap. This map is upsampled and overlaid at $40\%$ opacity, highlighting the spatial cues that supported the decision.

---

## 6. Server & UI Updates (`api/`)

The website server (`api/server.py`) has been fully upgraded to support SentryEye V3:
- **Dynamic Model Loader**: Automatically reads metadata from checkpoint parameters and instantiates `SentryEyeV3` when `model_version == "v3"`.
- **Threshold Loading**: Restores the optimal `0.55` decision threshold from `weights/calibration.json`.
- **Upgraded Grad-CAM Overlay**: Computes gradients across the dual-branch structure on the fly, outputting a base64 Data URL.
- **Cyberpunk UI**: Fully compatible with the existing frontend (`api/index.html`), updating verdict displays, confidence percentages, and supporting the visual drag-and-drop uploader and swipe slider overlay in real-time.

---

## Technical Maintenance Commands

### 1. Balance and Rebuild Dataset
```bash
PYTHONPATH=. venv/bin/python data/balance_and_prepare.py --per_class 2000
```

### 2. Run Model V3 Training
```bash
PYTHONPATH=. venv/bin/python model/train_v3.py --epochs 20 --batch 32
```

### 3. Calibrate Decision Threshold
```bash
PYTHONPATH=. venv/bin/python tools/calibrate.py --weights weights/detector_v3_best.pth
```

### 4. Run the Web Server
```bash
PYTHONPATH=. venv/bin/python -m uvicorn api.server:app --reload --host 127.0.0.1 --port 8000
```
