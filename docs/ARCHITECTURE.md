# Software Architecture

```
main.py                    entry: dependency check -> logging -> MainWindow
app/
  ui/                      presentation (CustomTkinter). Pages never run heavy work on the UI thread.
    app_window.py          MainWindow, AppContext (settings, db, classifier, detector, engine, runner), sidebar, model loading
    dashboard / detection / batch / history / analytics / model_info / settings / about
    components/            widgets (cards, badges, image panel, spinner), icons (Pillow drawn), charts, tables, tasks (TaskRunner)
  core/                    domain logic - no GUI imports
    face_detector.py       FaceDetector ABC + HaarFaceDetector (swap in MediaPipe/YuNet by registering a class)
    ai_classifier.py       AIClassifier (load-once, thread-safe) + HuggingFaceBackend; label mapping; decide()
    image_processor.py     load/downscale, metadata, crop, annotate
    forensic_analyzer.py   noise, ELA/JPEG, resolution, colour, texture, FFT, metadata indicators
    prediction_engine.py   prepare() -> analyze(): faces -> classify crops -> aggregate -> forensics
  database/                SQLite (db_manager.py, models.py) - metadata only, parameterised queries
  services/                batch_processor, export_service (CSV, annotated image), report_generator (PDF), history_service
  utils/                   config (paths, Settings JSON), validators, helpers, metrics
scripts/                   evaluate_model.py (real metrics), ui_smoke.py (drives real UI, screenshots)
tests/                     pytest suite
```

## Data flow (single image)
`validate -> load (EXIF-rotate, downscale) -> detect faces -> [user selects faces] -> crop+margin -> classifier.predict_batch -> per-face decide() -> mean AI probability -> decide() -> forensics -> AnalysisResult -> history (metadata only)`

## Decision rule
`winning = max(p_ai, p_real)`. If `winning >= threshold` (default 0.75) the category is AI-Generated or Real Human, otherwise **Inconclusive**. Confidence = winning probability (a model score, not accuracy). With several faces the AI probabilities are averaged and a warning is shown if faces disagree. With no face, the whole image is classified (optional) with a warning.

## Threading
`TaskRunner` runs work in daemon threads and returns results/progress through a queue polled with `after()`, so widgets are only touched on the Tk main thread. The model is loaded once (guarded by a lock) at startup; `predict_batch` is serialised by the same lock.

## Error handling
Validation errors (type, size, corrupt, too small), missing dependencies (startup check and `ClassifierError`), model load/inference failures (batch stops instead of failing every file), unreadable EXIF, DB failures (result still shown) and ambiguous model labels (`LabelMappingError`) are all caught and reported to the user.

## Privacy
Only file name, SHA-256, scores, timings are stored. Copying images to `data/images` is opt-in. CSV export neutralises spreadsheet formula injection.
