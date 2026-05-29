# SentryEye: A High-Performance Dual-Branch Deep Learning System for Real-vs-AI Image Classification

SentryEye is an end-to-end, highly optimized computer vision pipeline designed to classify photographs as either authentic physical exposures (REAL) or synthetic generations (AI-generated). 

With the release of **SentryEye V2**, the architecture expands beyond traditional spatial analysis into the **frequency domain**, capturing invisible, high-frequency grid artifacts left by generative upsampling layers. By training on a strictly balanced dataset, utilizing **Focal Loss** with **Balanced Batch Sampling**, and calibrating decision thresholds on the validation set, SentryEye V2 establishes a robust defense against advanced deepfakes and artificial generations.

---

## Project Status Summary & Key Upgrades (V2)

The SentryEye framework has transitioned from a purely spatial model (V1) to a robust dual-branch spatio-frequency system (V2). Below is a summary of the current implementation and results:

| Feature | SentryEye V1 (Legacy) | SentryEye V2 (Current Status) | Rationale |
| :--- | :--- | :--- | :--- |
| **Backbone Architecture** | EfficientNet-V2-S (Spatial only) | **EfficientNet-V2-S + Custom FFT CNN (Dual-Branch)** | Combines spatial cues with high-frequency grid signatures. |
| **Domain Analysis** | RGB Spatial | **RGB Spatial + 2D FFT Log-Magnitude Frequency** | Neural network generators leave repeating grids invisible in RGB space. |
| **Dataset Balance** | Imbalanced (85% Real) | **Strict 50/50 Balanced Splits & Weighted Batching** | Prevents shortcuts where the model biases towards the majority class. |
| **Loss Function** | Cross-Entropy with Label Smoothing | **Focal Loss ($\gamma=2.0$, $\alpha=0.75$)** | Down-weights easy background cases and concentrates on hard samples. |
| **JPEG Robustness** | None | **Random JPEG Compression Augmentation** | Maintains performance when images are compressed on social media. |
| **Decision Threshold** | Hardcoded 0.50 | **Calibrated Validation Threshold (0.65)** | Maximizes the F1-Score instead of assuming symmetric cost. |
| **Validation F1-Score** | ~98.0% | **99.1%** | Substantial gain in classification accuracy on diverse generations. |

---

## Technical Architecture Overview (SentryEye V2)

SentryEye V2 divides concerns between spatial visual cues and mathematical frequency components, fusing them prior to classification:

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
    I -->|Calibrated Threshold Sweep| J[Final Verdict: AI or Real]
```

---

## 1. Dataset Engineering & Strict Balancing (`data/balance_and_prepare.py`)

A model trained on an imbalanced dataset (e.g. 85% real images) easily falls into a trivial trap: predicting "real" almost always yields a high accuracy, avoiding genuine feature learning. To correct this, the dataset splits were rebuilt from scratch:

### Strict 50/50 Splits
- **Source Material**: Oxford IIIT Pets (authentic photographs) + MS COCO 2017 (diverse natural scenes) for the **REAL** class. Stable Diffusion v1.5 (generated locally using a DPM++ 2M Karras sampler on MPS hardware) for the **AI** class.
- **Image Caps**: Both classes are capped at exactly **2,000 images** to establish strict equality (4,000 total images).
- **Splits Partitioning**:
  * **Train Set ($70\%$)**: 1,400 Real / 1,400 AI
  * **Val Set ($15\%$)**: 300 Real / 300 AI (Used exclusively for threshold calibration and validation monitoring)
  * **Test Set ($15\%$)**: 300 Real / 300 AI (Held-out; strictly touched once for final testing)

### Data Preprocessing & Custom Augmentation
To make the model resilient in real-world conditions (such as social media uploads), the training data is augmented with:
1. **Geometric Shifts**: Random cropping, flips (horizontal and vertical), and rotations.
2. **Color Augmentation**: Color jitter (brightness, contrast, saturation, hue) and random grayscale conversion.
3. **JPEG Compression Simulation**: Images are randomly compressed with a JPEG quality between $60$ and $95$ in $30\%$ of cases. This forces SentryEye V2 to learn frequency representations that survive compression, rather than overfitting to pristine pixel settings.

---

## 2. Spatio-Frequency Domain Architecture (`model/architecture_v2.py`)

Generative artificial models (GANs, Diffusion models, VAEs) use convolutional upsampling layers (e.g., transposed convolutions or nearest-neighbor interpolation). These leave characteristic repeating grid patterns (invisible to human eyes) in the frequency spectrum. Real camera sensors produce completely different, continuous frequency signatures.

SentryEye V2 captures these signatures using a dual-branch neural network:

### Branch 1: Spatial Domain
- **Module**: `EfficientNet-V2-S` features.
- **Input**: Normalised RGB tensor $(B, 3, 224, 224)$.
- **Output**: Pooled feature vector of size $1280$.

### Branch 2: Frequency Domain
- **Module**: `FrequencyBranch` CNN.
- **Input**: 2D Fast Fourier Transform (FFT) log-magnitude spectrum.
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

## 3. Stateful Loss & Training Optimization (`model/train_v2.py`)

SentryEye V2 is trained using a refined protocol tailored for deep classification:

### Focal Loss
Instead of standard Cross-Entropy, training uses **Focal Loss** (Lin et al. 2017):
$$\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
- **Gamma ($\gamma = 2.0$)**: Reduces the relative loss contribution of easy, well-classified examples, forcing the model to concentrate its gradient updates on difficult, ambiguous samples.
- **Alpha ($\alpha = 0.75$)**: Up-weights the AI class relative to the Real class, balancing gradient steps when local variance shifts.

### Balanced Sampling (`WeightedRandomSampler`)
Even if the raw training directory contains imbalances, SentryEye V2 incorporates a sample-level frequency weight inside the `DataLoader`. Every training batch is guaranteed to contain a balanced 50/50 class ratio, preventing local bias accumulation.

### Two-Phase Fine-Tuning
- **Phase 1 (Epochs 1-5)**: The spatial backbone is frozen. Only the custom frequency branch and fused classification head are trained (1,619,810 trainable parameters out of 21,797,298) at a learning rate of $3 \times 10^{-4}$ with a Cosine Annealing scheduler.
- **Phase 2 (Epochs 6-20)**: The spatial backbone is unfrozen. The entire network is trained end-to-end. Differential learning rates are used:
  - Spatial Backbone: $3 \times 10^{-5}$ (for subtle adjustments)
  - Frequency Branch & Head: $3 \times 10^{-4}$ (for classification alignment)

---

## 4. Decision Threshold Calibration (`tools/calibrate.py`)

Using a rigid $0.50$ decision threshold is often sub-optimal for complex classification boundaries. To solve this, SentryEye V2 includes a post-training calibration stage on the validation split (keeping the test set untouched):

- **Method**: The model predicts the probability of the AI class on all 600 validation images. We sweep the decision threshold from $0.05$ to $0.95$ (incrementing by $0.05$) to find the threshold that maximizes the **F1-Score**.
- **Results**:
  - **Optimal Calibrated Threshold**: **`0.65`**
  - **F1 Score**: **`99.1%`**
  - **Precision**: **`99.1%`**
  - **Recall**: **`99.1%`**
  - **Validation Accuracy**: **`99.1%`**

The calibration metrics are saved to `weights/calibration.json` and loaded automatically by the inference engine and server.

---

## 5. Explainable AI (XAI) & Grad-CAM Integration

To support explainability, SentryEye V2 generalizes **Grad-CAM** (Gradient-weighted Class Activation Mapping) to its dual-branch architecture:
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

The website server (`api/server.py`) has been fully upgraded to support SentryEye V2:
- **Dynamic Model Loader**: Automatically reads metadata from checkpoint parameters and instantiates `SentryEyeV2` when `model_version == "v2"`.
- **Threshold Loading**: Restores the optimal `0.65` decision threshold from `weights/calibration.json`.
- **Upgraded Grad-CAM Overlay**: Computes gradients across the dual-branch structure on the fly, outputting a base64 Data URL.
- **Cyberpunk UI**: Fully compatible with the existing frontend (`api/index.html`), updating verdict displays, confidence percentages, and supporting the visual drag-and-drop uploader and swipe slider overlay in real-time.

---

## Technical Maintenance Commands

### 1. Balance and Rebuild Dataset
```bash
PYTHONPATH=. venv/bin/python data/balance_and_prepare.py --per_class 2000
```

### 2. Run Model V2 Training
```bash
PYTHONPATH=. venv/bin/python model/train_v2.py --epochs 20 --batch 32
```

### 3. Calibrate Decision Threshold
```bash
PYTHONPATH=. venv/bin/python tools/calibrate.py --weights weights/detector_v2_best.pth
```

### 4. Run the Web Server
```bash
PYTHONPATH=. venv/bin/uvicorn api.server:app --reload --host 127.0.0.1 --port 8000
```
