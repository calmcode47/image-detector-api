# 🎨 Image Gen Trainer Studio — React Frontend

A premium, high-fidelity local React dashboard for generating images using your fine-tuned Stable Diffusion 1.5 LoRA weights.

---

## 🚀 How to Run

Follow these simple steps in your terminal to start the local interface. Make sure your Python virtual environment is active.

### 1. Start the FastAPI Backend Bridge (Terminal Tab 1)
```bash
cd /Users/mayank/Documents/Workspace/image-generator/projects/image-gen-trainer
source venv/bin/activate
pip install -r requirements.txt
python backend/api.py
```
*The API server will launch at **http://localhost:8000**.*

### 2. Start the Vite React Frontend (Terminal Tab 2)
```bash
cd /Users/mayank/Documents/Workspace/image-generator/projects/image-gen-trainer/frontend
npm run dev
```
*The Vite development server will launch at **http://localhost:5173**.*

### 3. Access the Studio Workspace
Open **[http://localhost:5173](http://localhost:5173)** in your web browser.

---

## 🛠️ Tech Stack
- **Frontend Core**: React 19, TypeScript, Vite 5, Tailwind CSS v4
- **3D Graphics & Animations**: React Three Fiber, Framer Motion, vanilla Three.js
- **Network Pipeline**: Axios, local Vite API proxy
- **Backend Bridge**: FastAPI, Uvicorn, PyTorch MPS (Metal Performance Shaders)

---

## 🔒 Crucial Architectural Constraints
- **100% Preserved Pipeline**: All existing model files (`train_lora.py`, `generate.py`, `download_dataset.py`, `weights/`) remain **completely untouched** by this interface layer.
- **Independent Gradio UI**: Your original Gradio UI (`app.py`) continues to work independently at **http://localhost:7860** without any interference.
