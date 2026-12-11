"""Headless UI smoke test + screenshot capture.

Starts the REAL MainWindow, drives it programmatically and (optionally) saves screenshots. Run under a virtual
display on Linux:  xvfb-run -a -s "-screen 0 1440x900x24" python scripts/ui_smoke.py --shots docs/screenshots
On Windows simply run:  python scripts/ui_smoke.py --shots docs/screenshots
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.utils.config as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shots", default="")
ap.add_argument("--image", default="")
ap.add_argument("--keep-db", action="store_true", help="use the real data/history.db instead of a temp DB")
args = ap.parse_args()
if not args.keep_db:
    C.DB_PATH = Path(tempfile.mkdtemp()) / "smoke.db"

from tkinter import messagebox  # noqa: E402

errors: list[str] = []
messagebox.showerror = lambda t, m, **k: errors.append(f"{t}: {m}")
messagebox.showinfo = lambda t, m, **k: errors.append(f"INFO {t}: {m}")

from app.ui.app_window import MainWindow  # noqa: E402


def pump(app, secs=0.5):
    end = time.time() + secs
    while time.time() < end:
        app.update()
        time.sleep(0.01)


def wait_for(app, cond, timeout=20):
    end = time.time() + timeout
    while time.time() < end and not cond():
        app.update()
        time.sleep(0.02)
    return cond()


def shot(app, name):
    if not args.shots:
        return
    from PIL import ImageGrab
    Path(args.shots).mkdir(parents=True, exist_ok=True)
    app.update_idletasks()
    x, y, w, h = app.winfo_rootx(), app.winfo_rooty(), app.winfo_width(), app.winfo_height()
    ImageGrab.grab(bbox=(x, y, x + w, y + h)).save(Path(args.shots) / f"{name}.png")


app = MainWindow()
app.geometry("1320x820+0+0")
pump(app, 1.5)
print("dnd available:", app.dnd_ok)
print("model status:", app.ctx.classifier.info.status, "|", (app.ctx.classifier.info.error or "")[:90])
shot(app, "01_dashboard")

img = args.image
if not img:
    from PIL import Image
    from skimage import data
    img = str(Path(tempfile.mkdtemp()) / "astronaut.png")
    Image.fromarray(data.astronaut()).save(img)

app.show("detection")
page = app.pages["detection"]
page.load_path(img)
assert wait_for(app, lambda: page.prepared is not None), "image did not load"
pump(app, 0.6)
print("faces detected:", len(page.prepared[2]))
shot(app, "02_detection_faces")
page.tabs.set("Image info")
pump(app, 0.3)
shot(app, "03_detection_image_info")

page.analyze()
wait_for(app, lambda: bool(errors), 15)
print("analysis outcome:", errors[-1][:160] if errors else "no error / result")
if page.result:
    shot(app, "04_detection_result")
    page.tabs.set("Forensics")
    pump(app, 0.5)
    shot(app, "05_detection_forensics")

for key, shotname in (("batch", "06_batch"), ("history", "07_history"), ("analytics", "08_analytics"),
                      ("model", "09_model_info"), ("settings", "10_settings"), ("about", "11_about")):
    app.show(key)
    pump(app, 0.6)
    shot(app, shotname)
print("pages visited OK:", sorted(app.pages))
app.destroy()
