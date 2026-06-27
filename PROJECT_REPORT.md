# SentryEye: AI Image Detector Project Report

## 1. Project Overview

**SentryEye** is an advanced AI-powered system designed to classify images as either "AI-Generated" or "Real Photo". The project comprises a sophisticated PyTorch-based machine learning pipeline, a high-performance FastAPI backend, and a modern, premium React frontend dashboard.

The system is currently on its **Version 3 (V3)** architecture, which employs a dual-branch spatio-frequency network to capture both spatial artifacts and frequency-domain anomalies common in AI-generated imagery. 

## 2. Technical Stack

*   **Backend / API:** Python, FastAPI, Uvicorn, SlowAPI (rate limiting)
*   **Machine Learning / Computer Vision:** PyTorch, Torchvision, OpenCV, diffusers, transformers
*   **Frontend:** React 19, Vite, TypeScript, Tailwind CSS v4, React Three Fiber, Framer Motion
*   **Hardware Acceleration:** Apple MPS (Metal Performance Shaders) / CUDA support

## 3. Detailed Component Breakdown

### 3.1. Machine Learning Model (`ai-detector/model/`)
*   **Architecture (V3):** The model (`architecture_v3.py`) inherits from a V2 base and utilizes a **Spatio-Frequency Dual-Branch** architecture. This means it analyzes standard visual features (spatial) alongside frequency artifacts often left by GANs or Diffusion models.
*   **Training Strategy (`train_v3.py`):** 
    *   **Focal Loss:** Utilized to focus the model on hard, misclassified examples rather than easy ones.
    *   **MixUp Augmentation:** Blends images and labels to force the model to learn smooth decision boundaries, reducing overconfident false predictions.
    *   **Balanced Sampling:** Uses `WeightedRandomSampler` to guarantee a 50/50 ratio of AI vs. Real images in every batch.
    *   **Two-Phase Training:** The backbone is frozen initially (Phase 1) and unfrozen later (Phase 2) for fine-tuning.

### 3.2. Backend API (`ai-detector/api/`)
*   **`server.py`:** The core FastAPI application serving predictions and frontend static files.
*   **Inference & Explainability:** The `/api/predict` endpoint runs inference using **Test-Time Augmentation (TTA)** (resizing, cropping, and flipping) to improve confidence. It also generates a **Grad-CAM overlay**—a visual heatmap highlighting which parts of the image influenced the AI's decision.
*   **Resilience & Monitoring:** Includes a rate limiter (30 requests/minute), a `_warmup` function to pre-compile MPS kernels (preventing slow first requests), and a comprehensive `/api/health` check for uptime and memory monitoring.

### 3.3. Frontend Dashboard (`ai-detector/frontend/`)
*   A premium React Single Page Application (SPA) built with Vite.
*   Features 3D graphics (React Three Fiber) and smooth animations (Framer Motion).
*   The frontend acts as an interactive workspace/studio to upload images, view classification results, and analyze the Grad-CAM heatmaps.

### 3.4. Data Pipeline (`ai-detector/data/`)
*   Contains scripts for scraping, generating, and preparing datasets.
*   Notable scripts like `generate_diverse_v3.py` suggest the use of various prompts and models to create a highly diverse AI-generated dataset, ensuring the detector generalizes well across different AI generators (e.g., Midjourney, Stable Diffusion, DALL-E).
*   `balance_and_prepare.py` is used to structure the final training and validation splits.

### 3.5. Tooling & Evaluation (`ai-detector/tools/`)
*   **`calibrate.py` & `temperature_scale.py`:** Post-training calibration to find the optimal decision threshold (stored in `weights/calibration.json`) and scale logits for accurate probability outputs.
*   **`find_hard_negatives.py` & `evaluate.py`:** Rigorous testing scripts to evaluate the model against cross-generator datasets and identify edge cases.

## 4. Current Status & Health

*   **Model Status:** The V3 architecture is fully implemented and operational. The system is designed to seamlessly fall back to V2 or V1 if V3 weights are not found.
*   **API Readiness:** The FastAPI server is production-ready with integrated CORS, rate limiting, and structured logging. The Grad-CAM feature is fully functional.
*   **Frontend Integration:** The FastAPI server is configured to mount and serve the built Vite frontend (`dist` folder). 
*   **Deployment:** The project is set up for robust local execution. To run it fully, the user needs to build the frontend (`npm run build`) and start the FastAPI server.

## 5. Summary
The SentryEye AI Image Detector is a highly sophisticated, complete full-stack application. It employs state-of-the-art computer vision techniques (spatio-frequency analysis, MixUp, Focal Loss) and is wrapped in a modern, scalable API and a visually rich frontend. It is currently in a stable, advanced stage (V3), equipped with robust data generation and evaluation tooling.
