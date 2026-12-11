"""Model Information page: live facts about the loaded model plus a real inference benchmark."""
from __future__ import annotations

import customtkinter as ctk
import numpy as np
from PIL import Image

from app.ui.components.widgets import Card, KeyValueList, Spinner, error_dialog, font, heading, primary_button, secondary_button, subtitle
from app.utils.config import THEME


class ModelInfoPage(ctk.CTkFrame):
    def __init__(self, master, ctx):
        super().__init__(master, fg_color=THEME["bg"])
        self.ctx = ctx
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=28, pady=(24, 6))
        head.grid_columnconfigure(0, weight=1)
        heading(head, "Model Information").grid(row=0, column=0, sticky="w")
        subtitle(head, "Details are read from the loaded model at runtime, not hard-coded.").grid(row=1, column=0, sticky="w")
        btns = ctk.CTkFrame(head, fg_color="transparent")
        btns.grid(row=0, column=1, rowspan=2)
        self.reload_btn = secondary_button(btns, "Reload model", self.reload, width=120)
        self.reload_btn.pack(side="left", padx=6)
        self.bench_btn = primary_button(btns, "Measure inference time", self.benchmark, width=190)
        self.bench_btn.pack(side="left")

        scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        scroll.grid(row=1, column=0, sticky="nsew", padx=22, pady=(8, 20))
        scroll.grid_columnconfigure(0, weight=1)
        self.status_card = Card(scroll)
        self.status_card.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        self.kv = KeyValueList(self.status_card)
        self.kv.pack(fill="x", padx=18, pady=16)
        self.spinner = Spinner(scroll)
        self.spinner.grid(row=1, column=0, sticky="w", padx=10)
        note = Card(scroll)
        note.grid(row=2, column=0, sticky="ew", padx=6, pady=6)
        ctk.CTkLabel(note, text="Suitability note", font=font(14, "bold"), text_color=THEME["text"]).pack(anchor="w", padx=18, pady=(14, 2))
        ctk.CTkLabel(note, wraplength=860, justify="left", anchor="w", font=font(12), text_color=THEME["muted"],
                     text=("The default model, umm-maybe/AI-image-detector, is a general AI-generated-image classifier (its model card describes it as "
                           "an indicator for AI art/images), not a face-specific detector. This application therefore detects and crops faces with a "
                           "separate detector and classifies each crop. Detection quality depends on how similar a photo is to the model's training "
                           "data; newer generators and heavily edited images may be misclassified. Measure the model on your own labelled data with "
                           "scripts/evaluate_model.py before relying on it. A face-specific model can be selected in Settings (the label mapping is "
                           "verified at load time).")).pack(anchor="w", padx=18, pady=(0, 14))
        self.on_model_changed()

    def on_show(self):
        self.on_model_changed()

    def on_model_changed(self):
        i = self.ctx.classifier.info
        kv = self.kv
        kv.clear()
        color = {"Loaded": THEME["real"], "Failed": THEME["danger"]}.get(i.status, THEME["uncertain"])
        kv.add("Loading status", i.status, color)
        if i.error:
            kv.add("Error", i.error, THEME["danger"], wrap=700)
        kv.add("Model name", i.model_id)
        kv.add("Source", i.source)
        kv.add("Architecture", i.architecture or "n/a (load the model first)")
        kv.add("Model type", i.model_type or "n/a")
        kv.add("Output labels", ", ".join(f"{k}: {v}" for k, v in i.labels.items()) or "n/a")
        if i.ai_label:
            kv.add("Label mapping", f"AI-generated = '{i.ai_label}',  Real = '{i.real_label}'")
        kv.add("Parameters", f"{i.num_params / 1e6:.1f} M" if i.num_params else "n/a")
        kv.add("Input size (processor)", i.input_size or "n/a")
        kv.add("Device", "GPU (CUDA)" if i.device == "cuda" else "CPU")
        kv.add("Model version (revision)", i.revision or "n/a")
        kv.add("Supported image formats", i.supported_formats)
        kv.add("Load time", f"{i.load_seconds} s" if i.load_seconds else "n/a")
        kv.add("Last inference", f"{i.last_inference_ms} ms / image" if i.last_inference_ms else "n/a")
        kv.add("Average inference", f"{i.avg_inference_ms} ms / image  ({i.inference_count} batches)" if i.avg_inference_ms else "n/a")
        kv.add("Libraries", f"torch {i.torch_version or 'n/a'}, transformers {i.transformers_version or 'n/a'}")

    def reload(self):
        self.ctx.rebuild_engine(reload_model=True)
        self.on_model_changed()

    def benchmark(self):
        clf = self.ctx.classifier
        self.bench_btn.configure(state="disabled")
        self.spinner.start("Running 5 real inferences on a test image")

        def work():
            rng = np.random.default_rng(1)
            img = Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))
            clf.predict(img)  # warm-up (not counted in the displayed stats)
            clf.info.inference_count, clf._times = 0, []
            for _ in range(5):
                clf.predict(img)
            return clf.info.avg_inference_ms

        def done(_ms):
            self.spinner.stop()
            self.bench_btn.configure(state="normal")
            self.on_model_changed()

        def fail(exc):
            self.spinner.stop()
            self.bench_btn.configure(state="normal")
            self.on_model_changed()
            error_dialog(self, "Benchmark failed", str(exc))

        self.ctx.runner.run(work, on_done=done, on_error=fail)
