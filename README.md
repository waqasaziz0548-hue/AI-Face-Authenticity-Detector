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
```



