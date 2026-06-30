# SentryEye — AI Image Detector
## Project Status Report

**Document version:** 2.0  
**Report date:** June 30, 2026  
**Repository:** [calmcode47/image-detector-api](https://github.com/calmcode47/image-detector-api)  
**Branch:** `main` (latest commit `bea414a`)

---

## Executive Summary

SentryEye is a production-grade system for classifying images as **AI-generated** or **real photographs**. The project combines a dual-branch deep learning model (spatial + frequency analysis), ensemble decision logic, a REST API, and a React web interface.

The system is actively deployed in development on **SentryEye V4**, a ~21M-parameter classifier built on EfficientNet-V2-S with an FFT frequency branch. Recent work focused on improving detection of modern AI outputs—particularly Gemini collages, illustrated scenes, and synthetic composites—that were previously misclassified as real photos.

**Current operational posture:**

| Metric | Value |
|--------|-------|
| Production model | V4 (`detector_v4_best.pth`) |
| Decision threshold | **0.38** (ensemble AI-priority mode) |
| Validation F1 | **73.81%** |
| AI recall (validation) | **82.67%** |
| Real recall (validation) | **58.67%** |
| Test set accuracy (held-out) | **68.70%** |

The classifier is tuned to **prioritize catching AI-generated images**. This reduces false negatives on AI content but increases the risk of flagging borderline real photos as AI-generated. Further fine-tuning on hard failure cases is the recommended path to improve both sides.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [System Architecture](#3-system-architecture)
4. [Machine Learning Pipeline](#4-machine-learning-pipeline)
5. [Inference and Decision Logic](#5-inference-and-decision-logic)
6. [Performance Metrics](#6-performance-metrics)
7. [API Services](#7-api-services)
8. [Frontend Application](#8-frontend-application)
9. [Data Pipeline](#9-data-pipeline)
10. [Training and Deployment Workflow](#10-training-and-deployment-workflow)
11. [Testing and CI/CD](#11-testing-and-cicd)
12. [Recent Development History](#12-recent-development-history)
13. [Known Limitations and Risks](#13-known-limitations-and-risks)
14. [Roadmap and Recommendations](#14-roadmap-and-recommendations)

---

## 1. Project Overview

### 1.1 Purpose

SentryEye addresses the growing need to distinguish AI-synthesized images from authentic camera photographs. The system targets:

- **Consumer-facing detection** via a web upload interface with visual explanations (Grad-CAM heatmaps)
- **Programmatic integration** via a versioned REST API with authentication and batch support
- **Research and iteration** via a full ML toolchain for training, calibration, and evaluation

### 1.2 Core Capabilities

- Binary classification: `AI_GENERATED` vs `REAL_PHOTO`
- Test-Time Augmentation (5 views) with logit averaging
- Frequency-domain artifact analysis (FFT branch)
- Ensemble scoring with perceptual-hash hard-case guardrails
- Grad-CAM visual explanations
- Batch prediction (up to 16 images per request)
- Docker deployment support

### 1.3 Technology Stack

| Layer | Technologies |
|-------|-------------|
| ML framework | PyTorch ≥2.1, torchvision, EfficientNet-V2-S |
| Production API | FastAPI 0.115, Uvicorn, Pydantic v2, SlowAPI |
| Dev API | FastAPI (integrated SPA server in `ai-detector/api/`) |
| Frontend | React 19, TypeScript 6, Vite 5, Tailwind CSS 4, Three.js |
| Computer vision | OpenCV, Grad-CAM, Pillow |
| Data science | NumPy, SciPy, scikit-learn |
| CI | GitHub Actions (Python 3.11, Node 20) |
| Inference devices | Apple MPS, CUDA, CPU (auto-detected) |

---

## 2. Repository Structure

The repository is a **monorepo** with two primary packages:

```
image-detector-api/
├── ai-detector/          # ML research, training, tools, dev API, frontend
│   ├── model/            # Architectures (v1–v4), training scripts, inference utils
│   ├── data/             # Dataset ingestion, generation, hard cases
│   ├── tools/            # Calibrate, evaluate, detect, diagnose
│   ├── api/              # Development FastAPI + SPA server
│   ├── frontend/         # React web application
│   ├── scripts/          # Retrain, deploy, fine-tune automation
│   ├── tests/            # Pytest suite
│   ├── weights/          # Model checkpoints + calibration (gitignored)
│   ├── logs/             # Training logs (gitignored)
│   └── results/          # Evaluation reports (gitignored)
│
├── sentryeye-api/        # Production REST API
│   ├── app/              # FastAPI application (api, ml, schemas, core)
│   ├── weights/          # Deployed production weights
│   ├── data/hard_cases/  # Runtime hard-case image library
│   ├── scripts/          # run_api.sh
│   ├── Dockerfile        # Container build
│   └── docker-compose.yml
│
└── .github/workflows/    # CI pipeline
```

### Package Responsibilities

| Package | Role |
|---------|------|
| `ai-detector` | End-to-end ML lifecycle: data → train → calibrate → evaluate → deploy |
| `sentryeye-api` | Hardened production API with API-key auth, rate limiting, Docker support |

---

## 3. System Architecture

### 3.1 High-Level Data Flow

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────────────────────┐
│   Client    │────▶│  FastAPI Server  │────▶│  Inference Pipeline         │
│ (Web / API) │     │  sentryeye-api   │     │  TTA → Model → Ensemble     │
└─────────────┘     └──────────────────┘     └──────────────┬──────────────┘
                                                            │
                    ┌───────────────────────────────────────┼───────────────────────┐
                    │                                       ▼                       │
                    │  ┌─────────────────┐   ┌──────────────────────┐              │
                    │  │ Spatial Branch  │   │  Frequency Branch    │              │
                    │  │ EfficientNet-V2 │   │  FFT Magnitude CNN   │              │
                    │  │      -S         │   │  (grid artifact det.)│              │
                    │  └────────┬────────┘   └──────────┬───────────┘              │
                    │           │         concatenate   │                          │
                    │           └──────────┬────────────┘                          │
                    │                      ▼                                       │
                    │              Classification Head                             │
                    │              (AI vs Real logits)                             │
                    └──────────────────────────────────────────────────────────────┘
                                            │
                    ┌───────────────────────┼───────────────────────┐
                    ▼                       ▼                       ▼
            ┌──────────────┐      ┌──────────────┐       ┌─────────────────┐
            │ FFT Artifact │      │ Hard-Case    │       │ Threshold       │
            │ Heuristic    │      │ Hash Match   │       │ Decision        │
            └──────────────┘      └──────────────┘       └─────────────────┘
                                            │
                                            ▼
                              AI_GENERATED  or  REAL_PHOTO
                              (+ confidence, Grad-CAM, diagnostics)
```

### 3.2 Model Architecture Evolution

| Version | File | Architecture | Status |
|---------|------|-------------|--------|
| **V1** | `model/architecture.py` | EfficientNet-V2-S only (~20M params) | Legacy |
| **V2** | `model/architecture_v2.py` | Spatial + FFT dual-branch (~21–22M params) | Fallback |
| **V3** | `model/architecture_v3.py` | Same as V2, trained on diverse multi-generator data | Fallback |
| **V4** | `model/train_v4.py` | Same architecture as V3, expanded dataset + stronger augmentations | **Production** |

### 3.3 Dual-Branch Design (V2–V4)

**Spatial branch:** EfficientNet-V2-S processes the RGB image at 224×224, extracting semantic visual features.

**Frequency branch:** A 2D FFT magnitude spectrum is computed from the grayscale image. A small CNN processes this spectrum to detect periodic upsampling artifacts characteristic of GAN and diffusion model outputs. These artifacts are invisible to the human eye but prominent in the frequency domain.

**Fusion:** Features from both branches are concatenated (1536 dimensions) and passed through a classification head producing two-class logits (`ai`, `real`).

---

## 4. Machine Learning Pipeline

### 4.1 Training (V4)

**Script:** `ai-detector/model/train_v4.py`

| Parameter | Value |
|-----------|-------|
| Epochs | 20 |
| Batch size | 32 |
| Phase 1 | Epochs 1–3: frozen backbone |
| Phase 2 | Epochs 4–20: full fine-tune |
| Loss | Focal Loss with label smoothing |
| Sampling | Weighted random (50/50 AI/real per batch) |
| Augmentations | JPEG compression, Gaussian noise, random erasing |
| Checkpoint selection | Best validation balanced accuracy |
| Best epoch | 14 (validation accuracy: **82.53%**) |

**Output weights:**
- `detector_v4_best.pth` — primary production checkpoint (~88 MB)
- `detector_v4_final.pth` — end-of-training snapshot
- `detector_v4_finetuned.pth` — hard-case fine-tune (not yet deployed to production)

### 4.2 Fine-Tuning on Hard Cases

**Script:** `ai-detector/model/fine_tune_v4.py`  
**Automation:** `ai-detector/scripts/fine_tune_hard_cases.sh`

Oversamples filenames matching hard-case prefixes (`gemini_`, `collage_`, `hard_`, `defactify_`) to teach the model modern composite AI images that resemble real flat-lay or lifestyle photos.

### 4.3 Calibration

**Script:** `ai-detector/tools/calibrate.py`

Calibration runs the full production inference pipeline (TTA + ensemble) on the validation set and sweeps decision thresholds from 0.20 to 0.54. The selected mode (`ensemble_ai_priority`) optimizes:

```
score = 0.75 × AI_recall + 0.25 × real_recall
```

with a penalty if real recall falls below 50%.

Results are written to `weights/calibration.json` and automatically synced to `sentryeye-api/weights/calibration.json`.

### 4.4 Current Calibration Configuration

**File:** `ai-detector/weights/calibration.json`

```json
{
  "threshold": 0.38,
  "decision_mode": "ensemble_ai_priority",
  "temperature": 1.0,
  "use_tta": true,
  "ensemble_weights": { "model": 0.82, "fft": 0.13, "hard": 0.05 },
  "best_f1": 73.81,
  "balanced_accuracy": 58.67,
  "ai_recall": 82.67,
  "real_recall": 58.67,
  "weights": "weights/detector_v4_best.pth",
  "model_version": "v4"
}
```

**Threshold comparison (validation set):**

| Threshold | AI Recall | Real Recall | F1 | Accuracy |
|-----------|-----------|-------------|-----|----------|
| 0.30 | 91.1% | 33.5% | 70.7% | 62.3% |
| 0.34 | 88.5% | 43.1% | 72.1% | 65.8% |
| **0.38** | **82.7%** | **58.7%** | **73.8%** | **70.7%** |
| 0.40 | 79.3% | 65.0% | 74.0% | 72.2% |
| 0.44 | 75.0% | 74.3% | 74.8% | 74.7% |
| 0.50 | 69.4% | 82.0% | 74.1% | 75.8% |

---

## 5. Inference and Decision Logic

### 5.1 Inference Pipeline

All prediction paths use `predict_probs()` from `model/inference_utils.py` as the single source of truth.

**Step 1 — Test-Time Augmentation (5 views):**
1. Resize 224×224 (baseline)
2. Resize 224×224 + horizontal flip
3. Resize 256×256 + center crop 224
4. Resize 256×256 + top-left crop
5. Resize 256×256 + offset crop

**Step 2 — Logit averaging:** Logits from all 5 views are averaged (not probabilities), then divided by temperature (1.0), then a single softmax is applied.

**Step 3 — Ensemble scoring:**

| Signal | Weight | Description |
|--------|--------|-------------|
| Model probability | Base score | Dual-branch classifier output |
| FFT artifact score | +0.13 boost | Frequency-domain grid artifact heuristic |
| Hard-case hash similarity | +0.05 boost | Perceptual hash (dHash) match against known failures |

Auxiliary signals **only boost** the model score; they never dilute it. This prevents borderline AI images from being pushed below the decision threshold when secondary signals are absent.

**Step 4 — Classification (`classify_ensemble`):**

```
decision_score = max(model_ai_prob, ensemble_ai_prob)

if decision_score >= threshold → AI_GENERATED
if hard_score >= 0.45              → AI_GENERATED  (guardrail)
if fft_score >= 0.55 AND model_ai_prob >= threshold × 0.60 → AI_GENERATED
else                               → REAL_PHOTO
```

**Step 5 — Confidence remapping:** Raw probabilities are mapped so the decision boundary aligns with 50% displayed confidence, keeping UI scores consistent with the returned label.

### 5.2 Grad-CAM Explanations

Grad-CAM heatmaps highlight spatial regions that most influenced the model's decision. Generated on demand via the `gradcam=true` query parameter. Overlaid at 60% original / 40% heatmap blend using the Jet colormap.

### 5.3 Hard-Case Guardrail Library

Six reference images are stored in `data/hard_cases/ai/` (mirrored in `sentryeye-api/data/hard_cases/ai/`):

| Image | Type |
|-------|------|
| `gemini_batman_collage.png` | Gemini collage |
| `Gemini_Generated_Image_w61wmtw61wmtw61w-...png` | Spider-Man Gemini collage |
| `____crock_board_____-...png` | DC Comics cork board composite |
| `496DEC4F-...png` | Annotated home office AI portrait |
| `b9057562...png` | Lo-fi illustrated workstation |
| `81d77056...png` | Anime-style gamer den illustration |

These images previously fooled the model. They are now used for runtime perceptual-hash matching and as fine-tuning training data (150 augmented copies ingested via `ingest_hard_ai.py`).

---

## 6. Performance Metrics

### 6.1 Validation Set (Current Production Config, Threshold 0.38)

| Metric | Value |
|--------|-------|
| F1 score | 73.81% |
| Balanced accuracy | 58.67% |
| AI recall | 82.67% |
| Real recall | 58.67% |
| Overall accuracy | 70.65% |

### 6.2 Test Set (Held-Out, 1,230 Images)

*Note: This evaluation used threshold 0.30 (pre-recalibration). Re-evaluation at 0.38 is recommended.*

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| AI | 63.7% | 87.2% | 73.6% | 615 |
| Real | 79.6% | 50.2% | 61.6% | 615 |
| **Overall** | | | | **68.7% accuracy** |

**Confusion matrix (rows = true, columns = predicted):**

|  | Predicted AI | Predicted Real |
|--|-------------|----------------|
| **True AI** | 536 | 79 |
| **True Real** | 306 | 309 |

### 6.3 Training Convergence (V4)

| Milestone | Epoch | Validation Accuracy |
|-----------|-------|-------------------|
| Phase 2 start (backbone unfrozen) | 4 | 66.2% |
| Best checkpoint saved | 14 | **82.53%** |
| Training complete | 20 | 81.27% |

Total training time: ~7.5 hours on Apple Silicon (MPS).

### 6.4 Inference Latency

| Environment | Approximate Time |
|-------------|-----------------|
| Apple MPS (M-series) | ~2–3 seconds per image (with TTA + Grad-CAM) |
| CPU | ~10–12 seconds per image |
| CUDA GPU | ~1–2 seconds per image (estimated) |

---

## 7. API Services

### 7.1 Production API (`sentryeye-api`)

**Start command:**
```bash
cd sentryeye-api
./scripts/run_api.sh
# → http://127.0.0.1:8000
```

**Endpoints:**

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/` | No | API metadata and documentation links |
| `GET` | `/api/v1/health` | No | Model status, device, memory, uptime |
| `POST` | `/api/v1/predict` | API Key | Single image classification |
| `POST` | `/api/v1/predict/batch` | API Key | Batch classification (max 16 images) |
| `GET` | `/docs` | No | Swagger UI |
| `GET` | `/redoc` | No | ReDoc documentation |

**Request parameters (`/predict`):**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `gradcam` | `true` | Include Grad-CAM heatmap in response |
| `tta` | `true` | Use Test-Time Augmentation |

**Response fields:**

| Field | Type | Description |
|-------|------|-------------|
| `label` | string | `AI_GENERATED` or `REAL_PHOTO` |
| `confidence` | float | Threshold-aware confidence (0–1) |
| `is_ai_generated` | bool | Binary classification result |
| `ai_probability` | float | Display AI probability |
| `real_probability` | float | Display real probability |
| `ensemble_ai_probability` | float | Fused ensemble score |
| `fft_artifact_score` | float | Frequency artifact heuristic (0–1) |
| `hard_ai_similarity` | float | Hard-case hash match (0–1) |
| `gradcam_overlay` | string | Base64 PNG heatmap (optional) |
| `inference_ms` | float | Wall-clock inference time |
| `model_version` | string | Model version used (e.g. `v4`) |

**Limits:**

| Constraint | Value |
|------------|-------|
| Max image size | 10 MB |
| Max batch size | 16 images |
| Rate limit | 30 requests/minute |
| Supported formats | JPEG, PNG, WEBP |

**Authentication:** `X-API-Key` header (configured via `.env`).

### 7.2 Development API (`ai-detector/api/server.py`)

Integrated server that serves both the ML API and the built React frontend from `frontend/dist/`. Used for local development without the production auth layer.

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/predict` | Predict with optional Grad-CAM |
| `GET` | `/api/health` | Detailed health with memory telemetry |
| `GET` | `/api/status` | Model loaded, version, threshold |
| `GET` | `/*` | SPA catch-all (serves frontend) |

### 7.3 Docker Deployment

```bash
cd sentryeye-api
docker compose up --build
```

- Base image: Python 3.11-slim
- Non-root user (`appuser`)
- Volume mount: `./weights:/app/weights`
- Health check: `GET /api/v1/health` every 30 seconds
- Single Uvicorn worker

---

## 8. Frontend Application

**Location:** `ai-detector/frontend/`  
**Stack:** React 19, TypeScript 6, Vite 5, Tailwind CSS 4, Three.js, Framer Motion

### Pages

| Route | Component | Purpose |
|-------|-----------|---------|
| `/` | `Landing.tsx` | Marketing page with 3D hero scenes |
| `/about` | `About.tsx` | Architecture and pipeline explanation |
| `/generate` | `Generate.tsx` | Image upload, detection, Grad-CAM display |

### Detection UI (`/generate`)

- Drag-and-drop and clipboard paste support
- Real-time inference with animated progress indicators
- Binary verdict display: **AI GENERATED** or **REAL PHOTO** (no uncertain state)
- Confidence percentage and probability breakdown
- Grad-CAM forensic heatmap overlay
- Save analysis result as PNG

### 3D Visual Components

`HeroScene`, `HologramOrb`, `DiffusionAnimation`, `Background3D`, `AboutScene`, `LatentNoise3D` — WebGL scenes for marketing and loading animations.

### Build and Development

```bash
cd ai-detector/frontend
npm install
npm run dev      # Development server (proxies API to :8000)
npm run build    # Production build → frontend/dist/
```

---

## 9. Data Pipeline

### 9.1 Dataset Composition

**Raw data** (`data/raw/`, gitignored):

| Class | Approximate Count |
|-------|-------------------|
| Real photographs | ~11,000 |
| AI-generated images | ~8,675 |

**Processed splits** (`data/processed/`, 4,000 per class):

| Split | Per Class | Total |
|-------|-----------|-------|
| Train | 2,800 | 5,600 |
| Validation | 600 | 1,200 |
| Test | 600 | 1,200 |

Split ratio: 70% / 15% / 15% via `data/balance_and_prepare.py`.

### 9.2 Data Sources

| Source | Script | Content |
|--------|--------|---------|
| CIFAKE | `download_hf_datasets.py` | CIFAR-10 real + Stable Diffusion 1.4 AI |
| ArtiFact | `download_hf_datasets.py` | Midjourney, DALL-E, SDXL |
| Flickr30k | `download_hf_datasets.py` | Professional real photos |
| Defactify | `download_hf_datasets.py` | DALL-E 3, SD3, SDXL (optional) |
| Local SD generation | `generate_ai.py`, `generate_diverse_v3.py` | SDXL Turbo, DreamShaper, SD 2.1 |
| Product photos | `download_product_photos.py` | E-commerce real images |
| Hard-case ingestion | `ingest_hard_ai.py` | User-reported failure images |

### 9.3 Data Quality Tools

| Script | Purpose |
|--------|---------|
| `fix_raw_labels.py` | Correct CIFAKE label swaps |
| `purge_mislabeled.py` | Quarantine mislabeled images |
| `audit_labels.py` | Automated label auditing against model predictions |

---

## 10. Training and Deployment Workflow

### 10.1 Full Retrain Pipeline

```bash
cd ai-detector
bash scripts/retrain.sh
```

| Step | Command | Purpose |
|------|---------|---------|
| 1 | `download_hf_datasets.py --all` | Fetch external datasets |
| 2 | `ingest_hard_ai.py` | Add failure cases |
| 3 | `purge_mislabeled.py` | Clean bad labels |
| 4 | `balance_and_prepare.py --per_class 4000` | Create train/val/test splits |
| 5 | `train_v4.py --epochs 20` | Train V4 model |
| 6 | `fine_tune_v4.py` (optional) | Hard-case fine-tune |
| 7 | `calibrate.py --mode ai_priority` | Find optimal threshold |
| 8 | `evaluate.py` | Test set evaluation |
| 9 | `deploy_model.sh` | Copy weights to sentryeye-api |

### 10.2 Quick Hard-Case Update

```bash
cd ai-detector
bash scripts/fine_tune_hard_cases.sh
```

### 10.3 Model Deployment

```bash
bash ai-detector/scripts/deploy_model.sh
```

Copies to `sentryeye-api/weights/`:
- `detector_v4_best.pth`
- `model_v3.pt` (alias)
- `calibration.json`

Restart the API server after deployment to load new weights.

### 10.4 CLI Detection Tool

```bash
cd ai-detector
python tools/detect.py --image path/to/image.jpg
python tools/detect.py --folder path/to/images/
```

---

## 11. Testing and CI/CD

### 11.1 Test Suite

| File | Tests | Coverage |
|------|-------|----------|
| `tests/test_architecture.py` | 5 | Model forward pass, param count, FFT branch, Grad-CAM features |
| `tests/test_data_pipeline.py` | 4 | Processed data integrity, balance, calibration config |
| `tests/test_api.py` | 8 | Health, predict, Grad-CAM, size rejection, invalid files |

**Total:** 17 test functions.

### 11.2 CI Pipeline (`.github/workflows/ci.yml`)

Triggered on push/PR to `main` and `develop`:

| Job | Steps |
|-----|-------|
| **test** (Python 3.11) | Architecture tests, data pipeline tests, flake8 lint |
| **frontend** (Node 20) | TypeScript type check, production build |

### 11.3 Test Gaps

- No dedicated test suite for `sentryeye-api`
- `test_api.py` not included in CI (requires model weights)
- No code coverage reporting configured
- No end-to-end integration test for the full predict pipeline in CI

---

## 12. Recent Development History

| Date | Commit | Summary |
|------|--------|---------|
| 2026-06-29 | `bea414a` | Ensemble scoring fix, hard-case guardrails, removed uncertain verdicts, ingested 5 Gemini/illustration failure images |
| 2026-06-28 | `c314b03` | Updated model precision |
| 2026-06-27 | `1f5a924` | Production SentryEye API, 5-view TTA, class-index fix |
| 2026-06-05 | `94c8408` | Health endpoint telemetry and tests |
| 2026-06-04 | `83bb18f` | SentryEye V3 production hardening |
| 2026-06-03 | `6073596` | Frontend rebrand to SentryEye |
| 2026-06-02 | `fdbf8e0` | V3 specifications and calibration documentation |

### Key Changes in Latest Release (`bea414a`)

1. **Fixed ensemble dilution bug** — auxiliary signals were multiplying the model score by 0.82 when FFT/hard scores were zero, causing borderline AI images (34–37% model score) to fall below the decision threshold
2. **Removed "uncertain" classification** — all images now receive a definitive `AI_GENERATED` or `REAL_PHOTO` verdict
3. **Added FFT artifact scoring** — frequency-domain heuristic for GAN/diffusion grid artifacts
4. **Ingested 5 hard-case images** — Gemini collages and AI illustrations added to training data and runtime hash library
5. **Recalibrated threshold** — AI-priority mode with ensemble pipeline alignment
6. **Synced hard-case library** to production API (`sentryeye-api/data/hard_cases/ai/`)

---

## 13. Known Limitations and Risks

### 13.1 Classification Accuracy

| Risk | Impact | Mitigation |
|------|--------|------------|
| Real-photo false positives (~41% miss rate at threshold 0.38) | Legitimate photos flagged as AI | Lower threshold only when AI detection is priority; fine-tune with more real photos |
| Novel AI generators not in training data | New models (e.g. future Gemini versions) may evade detection | Continuous hard-case ingestion and fine-tuning |
| Illustrated/digital art vs. photographs | Stylized AI art can resemble real graphic design | Hard-case library + composite detection heuristics |
| Hard-case library size (6 images) | Hash matching only catches near-duplicates | Expand library as failures are reported |

### 13.2 System Limitations

| Limitation | Details |
|------------|---------|
| Single-worker inference | Docker runs 1 Uvicorn worker; no request parallelism |
| No GPU batching in production | Each image processed sequentially |
| Weights not in git | `weights/` directory is gitignored; must be deployed separately |
| Marketing vs. actual metrics | Landing page references aspirational accuracy; actual F1 is 73.81% |
| Stale eval report | `results/eval_report.json` uses threshold 0.30; production uses 0.38 |

### 13.3 Operational Notes

- The API must be started from `sentryeye-api/`, not `ai-detector/`
- Use `sentryeye-api/venv/bin/uvicorn`, not system-wide conda uvicorn
- After model or calibration changes, restart the API server
- Calibration JSON is gitignored; deploy via `deploy_model.sh`

---

## 14. Roadmap and Recommendations

### 14.1 Immediate Actions

| Priority | Action | Expected Impact |
|----------|--------|-----------------|
| High | Re-run `evaluate.py` at threshold 0.38 | Accurate test-set metrics for current config |
| High | Deploy `detector_v4_finetuned.pth` if eval improves | Better hard-case detection without sacrificing real recall |
| Medium | Expand hard-case library with user-reported failures | Broader hash-based guardrail coverage |
| Medium | Add sentryeye-api integration tests to CI | Production API regression protection |

### 14.2 Short-Term Improvements

- **Composite/collage detector** — dedicated heuristic for flat-region digital composites (Gemini collages, cork boards)
- **Per-generator evaluation dashboard** — track performance across Midjourney, DALL-E, SDXL, Gemini separately
- **Threshold profiles** — API parameter to select `ai_priority`, `balanced`, or `real_priority` modes at runtime
- **Update marketing copy** — align landing page claims with measured validation metrics

### 14.3 Long-Term Vision

- Multi-model ensemble (specialist detectors per generator family)
- Video frame analysis support
- Metadata analysis (EXIF, C2PA content credentials)
- Active learning pipeline: auto-ingest low-confidence predictions for human review
- Horizontal scaling with GPU worker pool
- Model quantization for edge deployment

---

## Appendix A: File Reference

| Purpose | Path |
|---------|------|
| Production inference | `sentryeye-api/app/ml/inference.py` |
| Inference utilities (source of truth) | `ai-detector/model/inference_utils.py` |
| Model loader | `sentryeye-api/app/ml/loader.py` |
| Model architecture | `ai-detector/model/architecture_v2.py` |
| V4 training | `ai-detector/model/train_v4.py` |
| Hard-case fine-tune | `ai-detector/model/fine_tune_v4.py` |
| Threshold calibration | `ai-detector/tools/calibrate.py` |
| Test evaluation | `ai-detector/tools/evaluate.py` |
| Calibration config | `ai-detector/weights/calibration.json` |
| Deploy script | `ai-detector/scripts/deploy_model.sh` |
| API start script | `sentryeye-api/scripts/run_api.sh` |
| Frontend detection page | `ai-detector/frontend/src/pages/Generate.tsx` |
| Hard-case images | `ai-detector/data/hard_cases/ai/` |
| CI workflow | `.github/workflows/ci.yml` |

## Appendix B: Environment Configuration

**`sentryeye-api/.env.example`:**

```env
API_KEY=changeme_in_production
TTA_ENABLED=true
GRADCAM_ENABLED=true
MAX_IMAGE_SIZE_MB=10
MAX_BATCH_SIZE=16
RATE_LIMIT=30/minute
```

---

*This report reflects the project state as of June 30, 2026. For the latest code and configuration, refer to the `main` branch on GitHub.*
