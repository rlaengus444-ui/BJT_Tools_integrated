"""Visual components shared by the standalone SEM and group windows."""

from __future__ import annotations

import tkinter as tk
from tkinter import font, ttk

from PIL import Image, ImageDraw, ImageTk

PAGE = "#EFF3F8"
WHITE = "#FFFFFF"
INK = "#192B45"
MUTED = "#596F8B"
LINE = "#DCE4EF"
BLUE = "#245BE0"
SEA = "#078776"
FONT = "맑은 고딕"
ACCENTS = ("#536886", BLUE, SEA)
TINTS = ("#F2F5FA", "#EFF5FF", "#E9F9F5")


def draw_glyph(name, color=INK, size=18):
    """Draw small, antialiased control glyphs using a common 24-unit grid."""
    factor = 5
    im = Image.new("RGBA", (120, 120))
    pen = ImageDraw.Draw(im)

    def pts(coords):
        return tuple(int(round(factor * v)) for v in coords)

    def path(*xy, w=1.85, c=color):
        pen.line(pts(xy), fill=c, width=round(w * factor), joint="curve")

    def rect(box, r=2, fill=None, c=color, w=1.7):
        pen.rounded_rectangle(pts(box), int(r * factor), fill, outline=c, width=int(w * factor))

    if name == "logo":
        rect((0, 0, 24, 24), 6, BLUE, BLUE)
        pen.polygon(pts((4, 9, 12, 4, 20, 9, 12, 13.5)), fill="white")
        path(4.5, 12.5, 12, 16.7, 19.5, 12.5, c="#BFE6FF", w=1.6)
        path(4.5, 16, 12, 20.2, 19.5, 16, c="#70DBEA", w=1.6)
    elif name == "folder":
        path(3, 18, 2, 5, 9, 5, 12, 8, 20, 8, 20, 11)
        path(2.8, 19, 6, 11, 22, 11, 19, 19, 2, 19)
    elif name == "play":
        pen.polygon(pts((6, 3, 21, 12, 6, 21)), fill=color)
    elif name == "stop":
        rect((5, 5, 19, 19), 2, color, color)
    elif name == "download":
        path(12, 2, 12, 15)
        path(6.5, 9, 12, 15, 17.5, 9)
        path(3, 14, 3, 20, 21, 20, 21, 14)
    elif name == "photo":
        rect((2, 3, 22, 21), 3)
        pen.ellipse(pts((6, 7, 9.3, 10.3)), fill=color)
        path(3, 18, 9, 13, 12, 15.4, 17, 10.2, 21, 14)
    elif name == "copy":
        rect((8, 8, 21, 22))
        path(5, 16, 3, 16, 3, 3, 16, 3, 16, 5)
    elif name == "crop":
        path(2, 6, 18, 6, 18, 22)
        path(6, 2, 6, 18, 22, 18)
    elif name == "layers":
        for y in (11.7, 16):
            path(2, y, 12, y + 5.3, 22, y)
        path(2, 7.5, 12, 2.4, 22, 7.5, 12, 12.7, 2, 7.5)
    elif name == "settings":
        for y, x in ((5, 8), (12, 16), (19, 10)):
            path(2, y, x - 2, y)
            path(x + 2, y, 22, y)
            rect((x - 2.2, y - 2.2, x + 2.2, y + 2.2), 2.2, WHITE, c=color, w=1.45)
    elif name == "plus":
        path(12, 4, 12, 20)
        path(4, 12, 20, 12)
    elif name == "upload":
        path(3, 14, 3, 20, 21, 20, 21, 14)
        path(12, 15, 12, 3)
        path(5.8, 9, 12, 3, 18.2, 9)
    elif name == "tick":
        rect((2, 2, 22, 22), 5, color, color)
        path(6, 12, 10, 16, 18, 8, w=2.2, c=WHITE)
    elif name == "check":
        rect((2, 2, 22, 22), 5, WHITE, c=color, w=1.9)
    elif name == "bars":
        for x, y in ((4, 12), (10, 4), (16, 8)):
            rect((x, y, x + 4, 20), 1, color, color)
    return im.resize((size, size), Image.Resampling.LANCZOS)


def symbol(parent, name, color=INK, size=18):
    return ImageTk.PhotoImage(draw_glyph(name, color, size), master=parent)


def marked(widget, name, color=INK, size=17):
    widget.glyph = symbol(widget, name, color, size)
    widget.configure(image=widget.glyph, compound="left")
    return widget


def action(parent, label, fn, icon=None, kind="TButton", **kw):
    b = ttk.Button(parent, text=("  " if icon else "") + label, command=fn, style=kind, **kw)
    return (
        marked(b, icon, WHITE if "Accent" in kind else BLUE if "Soft" in kind else MUTED, 16) if icon else b
    )


def apply_styles(root):
    s = ttk.Style(root)
    if not hasattr(root, "tool_key"):
        s.theme_use("clam")
        root.configure(bg=PAGE)
        root._sem_icon = symbol(root, "logo", BLUE, 48)
        root.iconphoto(True, root._sem_icon)
    base = (FONT, 10)
    bold = (FONT, 10, "bold")
    s.configure(
        ".",
        font=base,
        background=WHITE,
        foreground=INK,
        focuscolor="#92B1FC",
        bordercolor=LINE,
        lightcolor=WHITE,
        darkcolor=WHITE,
        selectbackground=BLUE,
        selectforeground=WHITE,
    )
    s.configure("TFrame", background=WHITE)
    s.configure("Page.TFrame", background=PAGE)
    s.configure("TLabel", foreground=INK, background=WHITE, font=base)
    s.configure("TSeparator", background=LINE)
    s.configure("TLabelFrame", background=WHITE, bordercolor=LINE, relief="flat", borderwidth=0)
    s.configure("TLabelFrame.Label", background=WHITE, foreground=INK, font=bold)
    for key, fg, bg, ft in [
        ("SEM.Title", INK, WHITE, (FONT, 11, "bold")),
        ("SEM.Summary", INK, WHITE, bold),
        ("Heading", INK, WHITE, (FONT, 12, "bold")),
        ("Wordmark", INK, WHITE, (FONT, 14, "bold")),
        ("Small", MUTED, WHITE, (FONT, 9)),
        ("Quiet", MUTED, WHITE, base),
        ("Blue", BLUE, WHITE, bold),
        ("Foot", MUTED, PAGE, (FONT, 9)),
        ("Alert", "#9A4F0E", "#FFF4DD", (FONT, 9, "bold")),
    ]:
        s.configure(key + ".TLabel", background=bg, foreground=fg, font=ft)

    def button(key, bg, fg, edge, hover, down, pad, ft):
        s.configure(
            key,
            background=bg,
            foreground=fg,
            bordercolor=edge,
            lightcolor=bg,
            darkcolor=bg,
            padding=pad,
            borderwidth=1,
            relief="flat",
            anchor="center",
            font=ft,
            width=0,
            focusthickness=1,
        )
        fills = [("disabled", "#F5F7FB"), ("pressed", down), ("active", hover)]
        s.map(
            key,
            background=fills,
            darkcolor=fills,
            lightcolor=fills,
            bordercolor=[("disabled", "#E9EEF4"), ("active", hover)],
            foreground=[("disabled", "#8696AB"), ("!disabled", fg)],
        )

    button("TButton", WHITE, INK, "#D5DFEC", "#EBF2FF", "#DEEAFF", (10, 6), base)
    button("SEM.Accent.TButton", BLUE, WHITE, BLUE, "#194CC9", "#193FA0", (14, 7), bold)
    button("Soft.TButton", "#EAF1FF", BLUE, "#EAF1FF", "#DBE8FF", "#D1E2FF", (11, 7), bold)
    button("Mini.TButton", WHITE, MUTED, WHITE, "#E9F0FC", "#DFEAFC", (5, 3), (FONT, 9, "bold"))
    button("Compact.TButton", "#F6F8FC", INK, "#E5EBF4", "#E7F0FF", "#D7E5FA", (7, 4), (FONT, 9))
    s.configure("TNotebook", background=WHITE, borderwidth=0, tabmargins=0, tabposition="nw")
    s.configure(
        "TNotebook.Tab", font=bold, background=WHITE, foreground=MUTED, borderwidth=0, padding=(13, 8)
    )
    s.map(
        "TNotebook.Tab",
        padding=[("selected", (13, 8)), ("!selected", (13, 8))],
        background=[("selected", "#EAF1FF"), ("active", "#F2F6FC")],
        foreground=[("selected", BLUE), ("active", INK)],
        expand=[("selected", [0, 0, 0, 0])],
    )
    for typ in ("TCombobox", "TSpinbox", "TEntry"):
        s.configure(
            typ,
            fieldbackground=WHITE,
            bordercolor="#CBD7E6",
            arrowcolor=MUTED,
            background="#F5F8FD",
            lightcolor=WHITE,
            darkcolor=WHITE,
            padding=(6, 5),
        )
        s.map(
            typ,
            bordercolor=[("focus", BLUE)],
            foreground=[("disabled", "#7E8DA1"), ("readonly", INK)],
            fieldbackground=[("disabled", "#F3F6FA"), ("readonly", WHITE)],
            selectbackground=[("readonly", WHITE)],
            selectforeground=[("readonly", INK)],
        )
    s.configure(
        "Treeview",
        background=WHITE,
        fieldbackground=WHITE,
        borderwidth=0,
        rowheight=max(28, font.Font(root=root, font=base).metrics("linespace") + 10),
    )
    s.map("Treeview", background=[("selected", "#D8E9FF")], foreground=[("selected", "#143468")])
    s.configure(
        "Treeview.Heading",
        relief="flat",
        font=bold,
        foreground="#475D78",
        padding=(3, 6),
        background="#F1F5FB",
        lightcolor="#F1F5FB",
        darkcolor="#F1F5FB",
        bordercolor="#EDF2F8",
    )
    s.configure("TCheckbutton", background=WHITE, font=base, padding=(0, 3))
    s.map(
        "TCheckbutton", background=[("active", WHITE)], foreground=[("disabled", "#8998AB"), ("active", BLUE)]
    )
    if not hasattr(root, "tool_key"):
        icons = [
            symbol(root, "check", "#95A7BF", 19),
            symbol(root, "tick", BLUE, 19),
            symbol(root, "tick", "#AFBED2", 19),
            symbol(root, "check", "#CAD5E2", 19),
        ]
        root._sem_check_icons = icons
        if "SemCheck" not in s.element_names():
            s.element_create(
                "SemCheck",
                "image",
                icons[0],
                ("disabled", "selected", icons[2]),
                ("disabled", icons[3]),
                ("selected", icons[1]),
                width=24,
                sticky="w",
            )
        s.layout(
            "TCheckbutton",
            [
                (
                    "Checkbutton.padding",
                    {
                        "sticky": "nswe",
                        "children": [
                            ("SemCheck", {"side": "left", "sticky": "w"}),
                            (
                                "Checkbutton.focus",
                                {
                                    "side": "left",
                                    "sticky": "w",
                                    "children": [("Checkbutton.label", {"sticky": "nswe"})],
                                },
                            ),
                        ],
                    },
                )
            ],
        )
    s.configure("TPanedwindow", background=PAGE)
    s.configure("Sash", sashthickness=10, gripcount=0, background=PAGE, borderwidth=0)
    for orient in ("Vertical", "Horizontal"):
        s.configure(
            orient + ".TScrollbar",
            background="#CCD8E7",
            troughcolor="#F4F7FC",
            bordercolor=WHITE,
            lightcolor="#CCD8E7",
            darkcolor="#CCD8E7",
            arrowcolor=MUTED,
            arrowsize=11,
        )
    s.configure(
        "Horizontal.TScale",
        troughcolor="#E2EBF7",
        sliderlength=14,
        sliderthickness=14,
        background=BLUE,
        lightcolor=BLUE,
        darkcolor=BLUE,
        bordercolor="#D9E4F1",
    )
    s.configure(
        "Horizontal.TProgressbar",
        background=BLUE,
        troughcolor="#E5EDF9",
        borderwidth=0,
        lightcolor=BLUE,
        darkcolor=BLUE,
        bordercolor=WHITE,
        thickness=5,
    )


def caption(parent, label, icon=None):
    line = ttk.Frame(parent)
    line.pack(fill="x", pady=(1, 9))
    title = ttk.Label(line, text=("  " if icon else "") + label, style="SEM.Title.TLabel")
    if icon:
        marked(title, icon, BLUE, 17)
    title.pack(side="left")
    return line


def divider(parent):
    tk.Frame(parent, height=1, background=LINE).pack(fill="x", pady=13)


def info(parent, variable, style="Small.TLabel", pad=3):
    item = ttk.Label(parent, textvariable=variable, style=style, justify="left", width=1, wraplength=295)
    item.pack(fill="x", pady=pad)

    def wrap(event):
        width = max(100, event.width - 3)
        if int(item.cget("wraplength")) != width:
            item.configure(wraplength=width)

    item.bind("<Configure>", wrap)
    return item
