from __future__ import annotations

import os
import sys
import tempfile
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import messagebox

from semkit.app import (
    ColorAreaAnalyzerApp,
)
from semkit.config import (
    TkinterDnD,
)
from semkit.diagnostics import (
    self_test,
)
from semkit.manual import (
    _sem_help_menu,
)
from semkit.window import (
    _sem_restore_hooks,
)


def main() -> None:
    if TkinterDnD is not None:
        root = TkinterDnD.Tk()
    else:
        root = tk.Tk()
    if "--self-test" in sys.argv:
        raise SystemExit(self_test(root))
    root.report_callback_exception = report_error
    app = ColorAreaAnalyzerApp(root, settings_dir=Path(os.getenv("LOCALAPPDATA") or Path.home()) / "BJT")
    _sem_help_menu(root)
    _sem_restore_hooks(root, app)
    if root.tk.call("tk", "windowingsystem") == "win32":
        root.state("zoomed")
    root.mainloop()


def report_error(kind, error, tb):
    text = f"{kind.__name__} · {str(error)[:400]}"
    try:
        with tempfile.NamedTemporaryFile(
            prefix="sem-error-", suffix=".log", mode="w", encoding="utf-8", delete=False
        ) as log:
            traceback.print_exception(kind, error, tb, file=log)
            text += f"\n\n오류 기록  {log.name}"
    except OSError:
        pass
    try:
        messagebox.showerror("SEM 분석기 오류", text)
    except tk.TclError:
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, text, "SEM 분석기 오류", 16)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if "--self-test" in sys.argv:
            raise
        report_error(*sys.exc_info())
        raise SystemExit(1)
