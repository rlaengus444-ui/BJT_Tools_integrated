from __future__ import annotations

from tkinter import ttk


def _sem_restore_hooks(root, app):
    """Only repair off-screen positions. Focus changes must never restore a minimized window."""
    windows = root.tk.call("tk", "windowingsystem") == "win32"

    def safe_position(win):
        if not windows or not win.winfo_exists() or win.state() != "normal":
            return
        x, y = win.winfo_rootx(), win.winfo_rooty()
        if x > -30000 and y > -30000:
            if win.winfo_width() > 230 and win.winfo_height() > 150:
                win._sem_normal_rect = win.geometry()
            return
        # Windows can return its parked iconic position as the normal rectangle.
        # Never use it as a restore target. Legitimate left monitors have x < 0.
        saved = getattr(win, "_sem_normal_rect", None)
        if not saved:
            sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
            width = min(1540 if win is root else 1200, sw - 64)
            height = min(900 if win is root else 840, sh - 150)
            saved = f"{width}x{height}+{(sw - width) // 2}+{max(0, (sh - height - 90) // 2)}"
        win.geometry(saved)

    def watch(win):
        def moved(event):
            if event.widget is win:
                safe_position(win)

        def mapped(event):
            if event.widget is not win:
                return

            def repair():
                if not win.winfo_exists() or win.state() not in ("normal", "zoomed"):
                    return
                if win.state() == "zoomed" and min(win.winfo_rootx(), win.winfo_rooty()) <= -30000:
                    win.state("normal")
                    safe_position(win)
                    win.state("zoomed")
                safe_position(win)

            win.after_idle(repair)

        win.bind("<Configure>", moved, add="+")
        win.bind("<Map>", mapped, add="+")

    if windows:
        watch(root)
        app._watch_position = watch


class BatchWindows:
    """Two normal top levels. Keep editing locked without a transient owner or a Tk grab."""

    def __init__(self, dialog):
        self.dialog = dialog
        self.main = dialog.owner.root
        self.batch = dialog.window
        self.linked = False
        self.windows = (self.main, self.batch)
        self.states = {win: "normal" for win in self.windows}
        self.attached = True
        self.bindings = []
        for win in self.windows:
            for sequence, handler in (
                ("<Map>", self._mapped),
                ("<Unmap>", self._unmapped),
                ("<Configure>", self._track),
            ):
                self.bindings.append((win, sequence, win.bind(sequence, handler, add="+")))
            self._remember(win)
        # Cover only the client area. The OS title bar and taskbar remain usable.
        self.cover = ttk.Frame(self.main, takefocus=False)
        self.cover.place(x=0, y=0, relwidth=1, relheight=1)
        self.cover.lift()
        card = ttk.Frame(self.cover, padding=20)
        card.place(relx=0.5, rely=0.48, anchor="center")
        ttk.Label(card, text="여러 장 일괄 분석", style="SEM.Title.TLabel").pack(pady=(0, 10))
        ttk.Label(card, textvariable=dialog.status, wraplength=680, justify="center").pack(pady=(0, 18))
        buttons = ttk.Frame(card)
        buttons.pack()
        show = ttk.Button(buttons, text="일괄 분석 창 보기", command=self.show, style="SEM.Accent.TButton")
        show.pack(side="left", padx=4)
        hide = ttk.Button(buttons, text="모두 최소화", command=self.minimize)
        hide.pack(side="left", padx=4)
        for button, other in ((show, hide), (hide, show)):
            for key in ("<Tab>", "<Shift-Tab>"):
                button.bind(key, lambda e, target=other: (target.focus_set(), "break")[1])
        ttk.Label(
            card, text="일괄 창을 닫으면 기존 사진과 분석 설정으로 돌아갑니다.", foreground="#506663"
        ).pack(pady=(16, 0))
        show.focus_set()
        self.batch.after_idle(
            lambda: self.show() if self.attached and self.batch.state() == "normal" else None
        )

    def _remember(self, win):
        current = win.state()
        if current in ("normal", "zoomed"):
            self.states[win] = current

    def _track(self, event):
        if event.widget in self.windows and self.attached:
            self._remember(event.widget)

    def _unmapped(self, event):
        if (
            self.attached
            and event.widget in self.windows
            and all(win.state() == "iconic" for win in self.windows)
        ):
            self.linked = True

    def _mapped(self, event):
        if not self.attached or event.widget not in self.windows or not self.linked:
            return
        if event.widget.state() not in ("normal", "zoomed"):
            return
        self.linked = False
        self.batch.after_idle(self._restore_both)

    def _restore(self, win):
        if win.state() in ("withdrawn", "iconic"):
            win.deiconify()
            if self.states[win] == "zoomed":
                win.state("zoomed")

    def _restore_both(self):
        if self.attached:
            self._restore(self.main)
            self.show()

    def show(self):
        if self.attached:
            self._restore(self.batch)
            self.batch.lift()
            self.batch.focus_set()

    def minimize(self):
        if not self.attached:
            return
        for win in self.windows:
            self._remember(win)
        self.linked = True
        for win in self.windows:
            if win.state() in ("normal", "zoomed"):
                win.iconify()

    def detach(self):
        self.attached = False
        for win, sequence, token in self.bindings:
            win.unbind(sequence, token)
        self.bindings.clear()
        self.cover.destroy()
        if self.main.state() == "iconic" and not self.dialog.on_closed:
            self._restore(self.main)
