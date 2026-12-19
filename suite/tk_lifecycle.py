"""Release destroyed dialog cycles on the thread that owns their Tcl interpreter."""
from __future__ import annotations

import gc
import tkinter as tk


def collect_closed_dialogs(root):
    """Coalesce window closes. Do not replace Tk's bindings or suspend Python GC."""
    pending = None

    def collect():
        nonlocal pending
        pending = None
        gc.collect()

    def schedule(_event):
        nonlocal pending
        if pending is None:
            try:
                pending = root.after_idle(collect)
            except tk.TclError:
                # A root shutdown also destroys its Toplevel children.
                return

    def cancel_when_root_closes(event):
        nonlocal pending
        if event.widget is root and pending is not None:
            root.after_cancel(pending)
            pending = None

    root.bind_class('Toplevel', '<Destroy>', schedule, add='+')
    root.bind('<Destroy>', cancel_when_root_closes, add='+')
