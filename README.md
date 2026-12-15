# Crash Severity Analysis

Explainable, carbon-aware computer vision framework for automated vehicle damage severity assessment aligned with **NHTSA DAMSEV (Levels 1–7)** and **KABCO** standards.

---

## Features

- **Multi-Architecture Vision Benchmarking:** Compares **Swin Transformer** (`swin_tiny_patch4_window7_224`), **MaxViT** (`maxvit_tiny_tf_224`), **CNN** (`resnet18`), and **ViT** (`vit_tiny_patch16_224`) on real collision imagery.
- **Single-Pass Explainable AI (XAI):** Uses PyTorch forward activation hooks on the final backbone stage to localize the dominant vehicle impact sector (Front Crumple Zone, Passenger Survival Cell, Underbody, Driver-Side, Passenger-Side) without SHAP/LIME latency overhead.
- **Video Temporal Peak Impact Detection:** Samples dashcam/crash video keyframes to identify the exact peak-impact timestamp and frame.
- **Green AI Telemetry:** Tracks training energy (kWh) and emissions ($\mathrm{g\,CO_2eq}$) per architecture via **CodeCarbon**.
- **Web UI & CLI:** Drag-and-drop web dashboard (`app.py`) and interactive CLI (`predict.py`) outputting NHTSA DAMSEV tier, drivability status, probability bars, XAI decision drivers, and downloadable `.txt` reports.

---

## Holdout Test Benchmark (346 Real Crash Images)

| Model | Backbone | Test Accuracy | Macro-F1 | Weighted-F1 | Precision | Recall | Time (s) | $\mathrm{CO_2}$ (g) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Swin** | `swin_tiny_patch4_window7_224` | **88.15%** | **88.07%** | **88.24%** | **88.16%** | **88.10%** | 589.8 | 6.28 |
| **MaxViT** | `maxvit_tiny_tf_224` | **85.55%** | **85.43%** | **85.68%** | **85.58%** | **85.45%** | 683.0 | 7.90 |
| **CNN** | `resnet18` | **82.66%** | **82.51%** | **82.76%** | **82.64%** | **82.53%** | 644.4 | 5.83 |
| **ViT** | `vit_tiny_patch16_224` | **78.90%** | **78.71%** | **79.07%** | **78.99%** | **78.62%** | 659.4 | 5.95 |

---

## Quickstart

### 1. Install Dependencies
```powershell
python -m venv .venv312
.\.venv312\Scripts\activate
pip install -r requirements.txt
```

### 2. Prepare Data & Train Models
Place labeled crash images in `data/external_images/{train,val,test}/{low,medium,high}` (or configure `configs/config.yaml`), then run:

```powershell
# Train a specific model (swin, maxvit, cnn, or vit)
python run_framework.py --step train --model swin --epochs 10 --batch_size 16

# Evaluate all trained checkpoints on the test set
python run_framework.py --step evaluate
```

### 3. Run Inference

**Web UI (Image & Video Upload):**
```powershell
python app.py
```
Open `http://127.0.0.1:8000` in your browser.

**CLI:**
```powershell
python predict.py --input "path/to/crash_image_or_video.jpg" --model swin
```

---

## Project Structure

```text
├── app.py                  # Standalone Web UI server (ThreadingHTTPServer)
├── predict.py              # Interactive CLI for image/video inference
├── run_framework.py        # Training & evaluation pipeline orchestrator
├── requirements.txt        # Python dependencies
├── configs/
│   └── config.yaml         # Dataset paths, hyperparameters, carbon settings
├── src/
│   ├── carbon/             # CodeCarbon tracking & optimization utilities
│   ├── evaluation/         # Test metrics, confusion matrices, benchmarking
│   ├── models/             # CNN, ViT, Swin, MaxViT model wrappers & factory
│   ├── training/           # AMP FP16 trainer & early stopping
│   └── inference.py        # Prediction, forward-hook XAI & video profiling
├── reports/                # Benchmark summaries, CSVs, and plots
├── carbon_reports/         # Per-model energy & CO2 logs
└── tests/                  # Pipeline unit tests
```
