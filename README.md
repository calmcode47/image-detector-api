# SentryEye — AI Image Detector

SentryEye classifies images as **AI-generated** or **real photographs**. The system combines a dual-branch deep learning model (spatial + frequency analysis), ensemble decision logic, a production REST API, and a React web interface.

**Repository:** [calmcode47/image-detector-api](https://github.com/calmcode47/image-detector-api)

## Features

- Binary classification: `AI_GENERATED` vs `REAL_PHOTO`
- Dual-branch model: EfficientNet-V2-S spatial features + FFT frequency artifacts
- Test-Time Augmentation (5 views) with logit averaging
- Ensemble scoring with perceptual-hash hard-case guardrails
- Grad-CAM visual explanations
- Batch prediction (up to 16 images per request)
- Docker deployment support

## Repository Structure

This is a monorepo with two primary packages:

```
image-detector-api/
├── ai-detector/       # ML research, training, tools, dev API, frontend
│   ├── model/         # Architectures (v1–v4), training scripts
│   ├── data/          # Dataset ingestion, generation, hard cases
│   ├── tools/         # Calibrate, evaluate, detect, diagnose
│   ├── api/           # Development FastAPI + SPA server
│   ├── frontend/      # React web application
│   ├── scripts/       # Retrain, deploy, fine-tune automation
│   └── tests/         # Pytest suite
│
├── sentryeye-api/     # Production REST API
│   ├── app/           # FastAPI application
│   ├── scripts/       # run_api.sh
│   ├── Dockerfile
│   └── docker-compose.yml
│
└── PROJECT_REPORT.md  # Detailed project status report
```

| Package | Role |
|---------|------|
| `ai-detector` | End-to-end ML lifecycle: data → train → calibrate → evaluate → deploy |
| `sentryeye-api` | Production API with API-key auth, rate limiting, and Docker support |

## Quick Start

### Production API

```bash
cd sentryeye-api
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set API_KEY and options
./scripts/run_api.sh
```

Health check:

```bash
curl http://127.0.0.1:8000/api/v1/health
```

See [sentryeye-api/README.md](sentryeye-api/README.md) for port conflicts and detection mode details.

### Docker

```bash
cd sentryeye-api
docker compose up --build
```

### Development (ML + Frontend)

```bash
# Python dependencies
cd ai-detector
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Frontend
cd frontend
npm ci
npm run dev
```

### Run Tests

```bash
cd ai-detector
PYTHONPATH=. pytest tests/ -v
```

## API Overview

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/health` | GET | Service health check |
| `/api/v1/predict` | POST | Single or batch image prediction |

Requests require an `X-API-Key` header. See `sentryeye-api/.env.example` for configuration.

## Model

The production model is **SentryEye V4** — a ~21M-parameter classifier built on EfficientNet-V2-S with an FFT frequency branch. Weights are stored locally in `sentryeye-api/weights/` and `ai-detector/weights/` (gitignored).

| Metric | Value |
|--------|-------|
| Decision threshold | 0.38 (ensemble AI-priority mode) |
| Validation F1 | 73.81% |
| AI recall | 82.67% |
| Real recall | 58.67% |

The classifier is tuned to **prioritize catching AI-generated images**. Borderline real photos may be flagged as AI; see [PROJECT_REPORT.md](PROJECT_REPORT.md) for full metrics and roadmap.

## Training & Deployment

```bash
cd ai-detector

# Train V4 model
python model/train_v4.py

# Calibrate thresholds
python tools/calibrate.py

# Deploy weights to production API
./scripts/deploy_model.sh
```

## CI/CD

GitHub Actions runs on push to `main` and `develop`:

- Python 3.11: architecture tests, data pipeline tests, lint
- Node 20: TypeScript check and frontend build

## Documentation

- [PROJECT_REPORT.md](PROJECT_REPORT.md) — Full project status, architecture, and roadmap
- [sentryeye-api/README.md](sentryeye-api/README.md) — Production API setup
- [ai-detector/frontend/README.md](ai-detector/frontend/README.md) — Frontend development

## License

See repository for license details.
