# AI Face Authenticity Detector

A modular desktop application (Python, CustomTkinter) that estimates whether a face image is **AI-generated**, **real**, or **inconclusive**. It combines face detection (OpenCV), a pretrained Hugging Face image classifier (PyTorch), and supporting image-forensic indicators, with SQLite history, batch analysis, analytics, and PDF/CSV export.

> **Predictions are probabilistic, model-based estimates - not proof.** Model confidence is *not* a measured accuracy. See [Limitations](#limitations).

## Features
- New Detection: JPG/JPEG/PNG/WEBP, drag-and-drop (optional), preview, metadata, multi-face detection with per-face selection and crops
- Classification with class probabilities, a configurable confidence threshold and an **Inconclusive** band
- Forensics: noise residual, ELA / JPEG tables / blockiness, resolution patterns, colour statistics, edges & texture, FFT spectrum, metadata keywords (all shown as *supporting context only*)
- Batch Analysis with progress, cancel, per-image results and CSV export
- Detection History (SQLite): search, filter, sort, details, delete, CSV export. Images are **not** stored unless you enable it
- Analytics (Matplotlib), Model Information page (read from the loaded model), Settings, PDF reports, annotated-image export
- Model loaded once in a background thread; all heavy work runs off the UI thread

## Install (Windows 10/11, Python 3.10-3.12)
```bat
cd AI-Face-Authenticity-Detector
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
For a smaller download on a CPU-only laptop (recommended for 8 GB RAM / i5-6th gen), install CPU PyTorch first:
```bat
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
## Run
```bat
python main.py
```
The first launch downloads the model from Hugging Face (internet required once; then cached). Status is shown in the sidebar and on *Model Information*.

## Tests and evaluation
```bat
pip install -r requirements-dev.txt
pytest                                     :: unit tests (no model download needed)
set RUN_MODEL_TESTS=1 && pytest -m model   :: also runs real-model inference tests
python scripts\evaluate_model.py --data test_data
```
Put labelled images in `test_data\real\` and `test_data\ai\`; the script runs the real model and writes accuracy, precision, recall, F1 and a confusion matrix to `reports\`. **No accuracy figure is claimed in this project until you run this on your own dataset.**
Screenshots: `python scripts\ui_smoke.py --shots docs\screenshots` drives the real UI and captures it.

## Hardware notes
CPU inference of one face crop typically takes well under a few seconds; the app limits torch threads to 4, downsizes images above 1600 px (Settings), processes batches sequentially and releases images between batch items. Lower *Maximum analysis dimension* if memory is tight.

## Model
Default: [`umm-maybe/AI-image-detector`](https://huggingface.co/umm-maybe/AI-image-detector). It is a **general** AI-image classifier, not a face-specific model; the app therefore detects and crops faces separately. Labels, architecture, device and revision are read from the loaded model at runtime, and the app refuses to run if its labels cannot be mapped unambiguously to AI vs real. You can try another binary model (for example a face-specific one) in *Settings*, then measure it with `evaluate_model.py`.

## Limitations
- Detectors trained on older generators degrade on newer ones; filters, compression, screenshots and heavy edits can flip results in either direction.
- Haar-cascade face detection misses profile/occluded faces (the detector is pluggable - see `app/core/face_detector.py`).
- Forensic indicators are context, not evidence; "notable" flags are conservative heuristics, not validated thresholds.
- Do not use a result as sole evidence about a person or an image's origin.

## Project layout
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
