"""AI Face Authenticity Detector - entry point.

Run:  python main.py
"""
from __future__ import annotations

import sys


def _fatal(title: str, message: str) -> None:
    print(f"{title}: {message}", file=sys.stderr)
    try:
        import tkinter
        from tkinter import messagebox
        root = tkinter.Tk()
        root.withdraw()
        messagebox.showerror(title, message)
        root.destroy()
    except Exception:
        pass
    sys.exit(1)


def main() -> None:
    if sys.version_info < (3, 9):
        _fatal("Unsupported Python", "Python 3.9 or newer is required (3.10-3.12 recommended).")
    from app.utils.helpers import CORE_DEPENDENCIES, missing_dependencies

    missing = missing_dependencies(CORE_DEPENDENCIES)
    if missing:
        _fatal("Missing dependencies", "Install the missing packages and restart:\n\n    pip install " + " ".join(missing)
               + "\n\nor:  pip install -r requirements.txt")
    from app.utils.config import ensure_dirs, setup_logging

    ensure_dirs()
    setup_logging()
    from app.ui.app_window import MainWindow

    MainWindow().mainloop()


if __name__ == "__main__":
    main()
