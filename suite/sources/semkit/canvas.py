from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

import numpy as np
from PIL import Image, ImageTk

from semkit.design import (
    BLUE,
    FONT,
    INK,
    LINE,
    MUTED,
    SEA,
    action,
    marked,
    symbol,
)


class ImageCanvas(ttk.Frame):
    """
    확대·축소 및 이동이 가능한 이미지 캔버스.

    조작:
    - 마우스 휠: 커서 위치 중심 확대/축소
    - 마우스 가운데 버튼 또는 오른쪽 버튼 드래그: 화면 이동
    - 왼쪽 클릭: 스포이드 표본 지정
    - 맞춤: 전체 이미지를 창에 맞춤
    - 100%: 원본 1픽셀을 화면 1픽셀로 표시
    """

    def __init__(
        self,
        master: tk.Widget,
        title: str,
        click_callback: Callable[[int, int], None] | None = None,
        view_callback: Callable[["ImageCanvas"], None] | None = None,
        rect_callback: Callable[[tuple[int, int, int, int]], None] | None = None,
    ):
        super().__init__(master)

        self.image: Image.Image | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.click_callback = click_callback
        self.view_callback = view_callback
        self.sync_peer = None
        self.sync_flag = None
        self._viewport = None
        self.rect_callback = rect_callback
        self.markers: list[tuple[int, int, str, tuple[int, int, int]]] = []
        self.roi_rect: tuple[int, int, int, int] | None = None
        self.selection_enabled = False
        self.selection_start: tuple[int, int] | None = None
        self.selection_current: tuple[int, int] | None = None

        self.scale = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.fit_mode = True
        self.crosshair_enabled = False
        self.pan_button_active = False
        self.pan_start: tuple[int, int] | None = None
        self.pan_origin: tuple[float, float] | None = None
        self.zoom_text_var = tk.StringVar(value="100%")

        self.caption_var = tk.StringVar(value=title)
        self.on_open = None
        self.waiting_text = "분석 결과를 기다리고 있습니다"
        self.waiting_detail = "분류된 상을 이곳에서 확인합니다"
        self.is_source = title == "입력 영상"
        header = ttk.Frame(self, padding=(10, 5, 7, 6))
        header.pack(fill="x")
        self._caption = marked(
            ttk.Label(
                header, textvariable=self.caption_var, style="SEM.Summary.TLabel", padding=(0, 0, 4, 0)
            ),
            "photo" if self.is_source else "layers",
            BLUE if self.is_source else SEA,
            18,
        )
        self._caption.pack(side="left")
        for text, fn in (
            ("맞춤", self.fit_to_window),
            ("100%", self.actual_size),
            ("＋", lambda: self.zoom_by(1.25)),
            ("−", lambda: self.zoom_by(0.8)),
        ):
            action(header, text, fn, kind="Mini.TButton").pack(side="right", padx=1)
        ttk.Label(header, textvariable=self.zoom_text_var, style="Small.TLabel", anchor="e").pack(
            side="right", padx=(0, 4)
        )
        self.blank_icon = symbol(
            self, "upload" if self.is_source else "layers", BLUE if self.is_source else "#7B91AF", 29
        )
        self.canvas = tk.Canvas(self, width=120, height=100, background="#F7F9FC", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=9, pady=(0, 9))

        self.canvas.bind("<Configure>", self._on_configure)
        self.canvas.bind("<ButtonPress-1>", self._on_left_press)
        self.canvas.bind("<B1-Motion>", self._on_left_motion)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_release)
        self.canvas.bind("<MouseWheel>", self._on_mouse_wheel)
        self.canvas.bind("<Button-4>", lambda event: self._zoom_at(1.15, event.x, event.y))
        self.canvas.bind("<Button-5>", lambda event: self._zoom_at(1 / 1.15, event.x, event.y))

        for button in (2, 3):
            self.canvas.bind(
                f"<ButtonPress-{button}>",
                self._start_pan,
            )
            self.canvas.bind(
                f"<B{button}-Motion>",
                self._pan_motion,
            )
            self.canvas.bind(
                f"<ButtonRelease-{button}>",
                self._end_pan,
            )

    def set_image(self, image: Image.Image | None, preserve_view: bool = False, initial_view=None) -> None:
        keep = (
            preserve_view
            and self.image is not None
            and image is not None
            and self.image.size == image.size
            and not self.fit_mode
        )
        self.image = image
        self.photo = None
        if image is None:
            self.fit_mode = True
            self.refresh()
        elif initial_view is not None and not initial_view["fit_mode"]:
            self.apply_view_state(initial_view)
        elif keep:
            self.refresh()
        else:
            # An input preview can be replaced by its processed copy before idle.
            # Fit the actual frame immediately. Configure handles unrealized canvases.
            self.fit_to_window(notify=False)

    def _linked(self):
        return self.sync_peer if self.sync_flag is not None and self.sync_flag.get() else None

    def get_view_state(self) -> dict[str, float | bool] | None:
        if self.image is None:
            return None
        canvas_width = max(self.canvas.winfo_width(), 1)
        canvas_height = max(self.canvas.winfo_height(), 1)
        center_x = (canvas_width / 2 - self.offset_x) / max(self.scale, 1e-12)
        center_y = (canvas_height / 2 - self.offset_y) / max(self.scale, 1e-12)
        return {
            "scale": float(self.scale),
            "center_x": float(center_x),
            "center_y": float(center_y),
            "fit_mode": bool(self.fit_mode),
        }

    def apply_view_state(
        self,
        state: dict[str, float | bool] | None,
        notify: bool = False,
    ) -> None:
        if self.image is None or state is None:
            return

        if bool(state.get("fit_mode", False)):
            self.fit_to_window(notify=notify)
            return

        canvas_width = max(self.canvas.winfo_width(), 1)
        canvas_height = max(self.canvas.winfo_height(), 1)
        self.scale = min(max(float(state.get("scale", self.scale)), 0.01), 64.0)
        center_x = float(state.get("center_x", self.image.width / 2))
        center_y = float(state.get("center_y", self.image.height / 2))
        self.offset_x = canvas_width / 2 - center_x * self.scale
        self.offset_y = canvas_height / 2 - center_y * self.scale
        self.fit_mode = False
        self.refresh()
        if notify:
            self._notify_view_changed()

    def _notify_view_changed(self) -> None:
        if self.view_callback is not None:
            self.view_callback(self)

    def set_markers(
        self,
        markers: list[tuple[int, int, str, tuple[int, int, int]]],
    ) -> None:
        self.markers = markers
        self._draw_overlays()

    def set_crosshair(self, enabled: bool) -> None:
        self.crosshair_enabled = enabled
        if not self.pan_button_active:
            self.canvas.configure(cursor="crosshair" if (enabled or self.selection_enabled) else "")

    def set_selection_mode(self, enabled: bool) -> None:
        self.selection_enabled = bool(enabled)
        self.selection_start = None
        self.selection_current = None
        if not self.pan_button_active:
            self.canvas.configure(
                cursor="crosshair" if (self.selection_enabled or self.crosshair_enabled) else ""
            )
        self._draw_overlays()

    def set_roi_rect(self, rect: tuple[int, int, int, int] | None) -> None:
        self.roi_rect = rect
        self._draw_overlays()

    def _canvas_to_image_point(self, canvas_x: float, canvas_y: float) -> tuple[int, int] | None:
        if self.image is None:
            return None
        image_x = int((canvas_x - self.offset_x) / self.scale)
        image_y = int((canvas_y - self.offset_y) / self.scale)
        if not (0 <= image_x < self.image.width and 0 <= image_y < self.image.height):
            return None
        return image_x, image_y

    def _on_configure(self, _event: tk.Event) -> None:
        peer = self._linked()
        if self.fit_mode:
            self.fit_to_window(notify=False)
            # The other pane may stay the same size while this pane limits the fit.
            if peer is not None and peer.fit_mode and peer.image is not None:
                peer.fit_to_window(notify=False)
        else:
            if peer is not None and self._viewport is not None:
                # Preserve the image coordinate at the centre when the sash moves.
                width, height = self._viewport
                self.offset_x += (self.canvas.winfo_width() - width) / 2
                self.offset_y += (self.canvas.winfo_height() - height) / 2
            self.refresh()

    def fit_to_window(self, notify: bool = True) -> None:
        if self.image is None:
            self.refresh()
            return

        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        peer = self._linked()
        if peer is not None:
            pw, ph = peer.canvas.winfo_width(), peer.canvas.winfo_height()
            if pw > 1 and ph > 1:
                width, height = min(width, pw), min(height, ph)
        canvas_width = max(width - 12, 1)
        canvas_height = max(height - 12, 1)

        self.scale = min(
            canvas_width / max(self.image.width, 1),
            canvas_height / max(self.image.height, 1),
        )
        self.scale = max(self.scale, 0.001)
        self.offset_x = (self.canvas.winfo_width() - self.image.width * self.scale) / 2
        self.offset_y = (self.canvas.winfo_height() - self.image.height * self.scale) / 2
        self.fit_mode = True
        self.refresh()
        if notify:
            self._notify_view_changed()

    def actual_size(self) -> None:
        if self.image is None:
            return

        self.scale = 1.0
        self.offset_x = (self.canvas.winfo_width() - self.image.width) / 2
        self.offset_y = (self.canvas.winfo_height() - self.image.height) / 2
        self.fit_mode = False
        self.refresh()
        self._notify_view_changed()

    def zoom_by(self, factor: float) -> None:
        center_x = self.canvas.winfo_width() / 2
        center_y = self.canvas.winfo_height() / 2
        self._zoom_at(factor, center_x, center_y)

    def _on_mouse_wheel(self, event: tk.Event) -> None:
        if event.delta == 0:
            return
        factor = 1.15 if event.delta > 0 else 1 / 1.15
        self._zoom_at(factor, event.x, event.y)

    def _zoom_at(self, factor: float, canvas_x: float, canvas_y: float) -> None:
        if self.image is None:
            return

        old_scale = self.scale
        new_scale = min(max(old_scale * factor, 0.01), 64.0)
        if abs(new_scale - old_scale) < 1e-12:
            return

        image_x = (canvas_x - self.offset_x) / old_scale
        image_y = (canvas_y - self.offset_y) / old_scale

        self.scale = new_scale
        self.offset_x = canvas_x - image_x * new_scale
        self.offset_y = canvas_y - image_y * new_scale
        self.fit_mode = False
        self.refresh()
        self._notify_view_changed()

    def _start_pan(self, event: tk.Event) -> None:
        if self.image is None:
            return

        self.pan_button_active = True
        self.pan_start = (event.x, event.y)
        self.pan_origin = (self.offset_x, self.offset_y)
        self.canvas.configure(cursor="fleur")

    def _pan_motion(self, event: tk.Event) -> None:
        if not self.pan_button_active or self.pan_start is None or self.pan_origin is None:
            return

        dx = event.x - self.pan_start[0]
        dy = event.y - self.pan_start[1]
        self.offset_x = self.pan_origin[0] + dx
        self.offset_y = self.pan_origin[1] + dy
        self.fit_mode = False
        self.refresh()
        self._notify_view_changed()

    def _end_pan(self, _event: tk.Event) -> None:
        self.pan_button_active = False
        self.pan_start = None
        self.pan_origin = None
        self.canvas.configure(
            cursor="crosshair" if (self.crosshair_enabled or self.selection_enabled) else ""
        )

    def _on_left_press(self, event: tk.Event) -> None:
        if self.image is None and self.on_open is not None:
            self.on_open()
            return
        point = self._canvas_to_image_point(event.x, event.y)
        if point is None:
            return

        if self.selection_enabled:
            self.selection_start = point
            self.selection_current = point
            self._draw_overlays()
            return

        if self.click_callback is not None:
            self.click_callback(point[0], point[1])

    def _on_left_motion(self, event: tk.Event) -> None:
        if not self.selection_enabled or self.selection_start is None or self.image is None:
            return
        image_x = int((event.x - self.offset_x) / self.scale)
        image_y = int((event.y - self.offset_y) / self.scale)
        image_x = min(max(image_x, 0), self.image.width - 1)
        image_y = min(max(image_y, 0), self.image.height - 1)
        self.selection_current = (image_x, image_y)
        self._draw_overlays()

    def _on_left_release(self, event: tk.Event) -> None:
        if not self.selection_enabled or self.selection_start is None or self.image is None:
            return

        image_x = int((event.x - self.offset_x) / self.scale)
        image_y = int((event.y - self.offset_y) / self.scale)
        image_x = min(max(image_x, 0), self.image.width - 1)
        image_y = min(max(image_y, 0), self.image.height - 1)

        x0 = min(self.selection_start[0], image_x)
        y0 = min(self.selection_start[1], image_y)
        x1 = max(self.selection_start[0], image_x) + 1
        y1 = max(self.selection_start[1], image_y) + 1

        self.selection_start = None
        self.selection_current = None

        if x1 - x0 < 2 or y1 - y0 < 2:
            self._draw_overlays()
            return

        rect = (x0, y0, x1, y1)
        self.roi_rect = rect
        self._draw_overlays()
        if self.rect_callback is not None:
            self.rect_callback(rect)

    def _draw_waiting(self):
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        c.configure(
            background="#F5F8FF" if self.is_source else "#F6F8FC", cursor="hand2" if self.on_open else ""
        )
        if w < 25 or h < 25:
            return
        x, y = w // 2, h // 2
        if self.is_source:
            c.create_rectangle(2, 2, w - 2, h - 2, dash=(5, 4), outline="#B6CBF5", width=1)
        if h >= 146:
            y -= 8
            c.create_oval(
                x - 27, y - 46, x + 27, y + 8, outline="", fill="#E4EDFF" if self.is_source else "#E8EEF6"
            )
            c.create_image(x, y - 19, image=self.blank_icon)
            y += 34
        else:
            y -= 10
        title = "이미지를 여기에 놓으세요" if self.is_source else self.waiting_text
        c.create_text(
            x,
            y,
            text=title,
            fill=INK if self.is_source else MUTED,
            font=(FONT, 11, "bold"),
            width=max(40, w - 16),
            justify="center",
        )
        if h > 88:
            detail = "클릭하여 파일 선택   ·   여러 장 가능" if self.is_source else self.waiting_detail
            c.create_text(
                x,
                y + 26,
                text=detail,
                fill=BLUE if self.is_source else "#697F9C",
                font=(FONT, 9),
                width=max(30, w - 12),
                justify="center",
            )

    def refresh(self) -> None:
        self.canvas.delete("all")
        self.photo = None

        if self.image is None:
            self._draw_waiting()
            self.zoom_text_var.set("")
            return
        self.canvas.configure(
            background="#172233",
            cursor="crosshair" if self.crosshair_enabled or self.selection_enabled else "",
        )
        canvas_width = max(self.canvas.winfo_width(), 1)
        canvas_height = max(self.canvas.winfo_height(), 1)
        self._viewport = (canvas_width, canvas_height)
        self.zoom_text_var.set(f"{self.scale * 100:.0f}%")

        # 현재 화면에 보이는 원본 영역만 잘라서 확대한다.
        image_x0 = max(
            0,
            int(np.floor((0 - self.offset_x) / self.scale)),
        )
        image_y0 = max(
            0,
            int(np.floor((0 - self.offset_y) / self.scale)),
        )
        image_x1 = min(
            self.image.width,
            int(np.ceil((canvas_width - self.offset_x) / self.scale)),
        )
        image_y1 = min(
            self.image.height,
            int(np.ceil((canvas_height - self.offset_y) / self.scale)),
        )

        if image_x1 > image_x0 and image_y1 > image_y0:
            crop = self.image.crop((image_x0, image_y0, image_x1, image_y1))
            display_width = max(
                1,
                int(round((image_x1 - image_x0) * self.scale)),
            )
            display_height = max(
                1,
                int(round((image_y1 - image_y0) * self.scale)),
            )

            if self.scale >= 4.0:
                resample = Image.Resampling.NEAREST
            elif self.scale >= 1.0:
                resample = Image.Resampling.BICUBIC
            else:
                resample = Image.Resampling.LANCZOS

            resized = crop.resize(
                (display_width, display_height),
                resample,
            )
            self.photo = ImageTk.PhotoImage(resized)
            draw_x = self.offset_x + image_x0 * self.scale
            draw_y = self.offset_y + image_y0 * self.scale
            self.canvas.create_image(
                draw_x,
                draw_y,
                image=self.photo,
                anchor="nw",
            )

        self._draw_overlays()

    def _draw_overlays(self):
        self.canvas.delete("overlay")
        if self.image is None:
            return
        canvas_width, canvas_height = self.canvas.winfo_width(), self.canvas.winfo_height()
        # 스포이드 표본 위치 표시
        for image_x, image_y, label, color_rgb in self.markers:
            canvas_x = self.offset_x + (image_x + 0.5) * self.scale
            canvas_y = self.offset_y + (image_y + 0.5) * self.scale

            if not (-30 <= canvas_x <= canvas_width + 30 and -30 <= canvas_y <= canvas_height + 30):
                continue

            fill = "#{:02X}{:02X}{:02X}".format(*color_rgb)
            radius = 7

            self.canvas.create_oval(
                canvas_x - radius,
                canvas_y - radius,
                canvas_x + radius,
                canvas_y + radius,
                tags=("overlay",),
                outline="#000000",
                width=4,
            )
            self.canvas.create_oval(
                canvas_x - radius + 1,
                canvas_y - radius + 1,
                canvas_x + radius - 1,
                canvas_y + radius - 1,
                tags=("overlay",),
                outline=fill,
                width=3,
            )
            self.canvas.create_text(
                canvas_x + 9,
                canvas_y - 8,
                tags=("overlay",),
                text=label,
                fill="#FFFF00",
                anchor="sw",
                font=("맑은 고딕", 9, "bold"),
            )

        # 분석 영역(ROI) 표시
        rect_to_draw = self.roi_rect
        if self.selection_enabled and self.selection_start is not None and self.selection_current is not None:
            sx, sy = self.selection_start
            cx, cy = self.selection_current
            rect_to_draw = (min(sx, cx), min(sy, cy), max(sx, cx) + 1, max(sy, cy) + 1)

        if rect_to_draw is not None:
            x0, y0, x1, y1 = rect_to_draw
            cx0 = self.offset_x + x0 * self.scale
            cy0 = self.offset_y + y0 * self.scale
            cx1 = self.offset_x + x1 * self.scale
            cy1 = self.offset_y + y1 * self.scale
            if not (cx1 < -50 or cy1 < -50 or cx0 > canvas_width + 50 or cy0 > canvas_height + 50):
                self.canvas.create_rectangle(
                    cx0, cy0, cx1, cy1, tags=("overlay",), outline="#00FFFF", width=3
                )
                self.canvas.create_rectangle(
                    cx0 + 2, cy0 + 2, cx1 - 2, cy1 - 2, tags=("overlay",), outline="#000000", width=1
                )
                self.canvas.create_text(
                    cx0 + 5,
                    cy0 + 5,
                    tags=("overlay",),
                    text="분석 영역",
                    fill="#00FFFF",
                    anchor="nw",
                    font=("맑은 고딕", 9, "bold"),
                )


class HistogramCanvas(ttk.Frame):
    """명암 임계값 모드용 픽셀 밝기 분포 그래프."""

    def __init__(self, master: tk.Widget):
        super().__init__(master)

        self.histogram: np.ndarray | None = None
        self.max_value = 255
        # active_thresholds는 사용자가 현재 입력한 값입니다.
        # base_thresholds는 보정/마스크/2차경계 반영 전 1차 자동경계값,
        # final_thresholds는 모든 보정과 mask 적용 2차경계설정까지 반영된 최종 자동경계값입니다.
        self.dark_threshold: int | None = None
        self.bright_threshold: int | None = None
        self.base_thresholds: tuple[int, int] | None = None
        self.final_thresholds: tuple[int, int] | None = None

        ttk.Label(
            self,
            text="픽셀 밝기값 분포도",
            style="SEM.Title.TLabel",
        ).pack(anchor="w", pady=(8, 2))

        self.canvas = tk.Canvas(
            self,
            height=176,
            width=122,
            background="#FFFFFF",
            highlightthickness=1,
            highlightbackground=LINE,
        )
        self.canvas.pack(fill="x", expand=False)
        from tkinter import font as tkfont

        self._metrics = tkfont.Font(root=self.canvas, family="맑은 고딕", size=8)
        self.input_label = "원본"
        self.canvas.bind("<Configure>", lambda _event: self._draw())

        self.legend_var = tk.StringVar(value="이미지를 열면 분포도가 표시됩니다.")
        ttk.Label(
            self,
            textvariable=self.legend_var,
            foreground="#444444",
            wraplength=258,
            justify="left",
        ).pack(fill="x", pady=(3, 0))

    def set_histogram(
        self,
        histogram: np.ndarray | None,
        max_value: int,
        base_thresholds: tuple[int, int] | None,
        final_thresholds: tuple[int, int] | None = None,
        *,
        input_label="원본",
    ) -> None:
        self.input_label = input_label
        self.histogram = histogram
        self.max_value = int(max_value)
        self.base_thresholds = base_thresholds
        self.final_thresholds = final_thresholds
        self._draw()

    def set_thresholds(
        self,
        dark_threshold: int | None,
        bright_threshold: int | None,
    ) -> None:
        self.dark_threshold = dark_threshold
        self.bright_threshold = bright_threshold
        self._draw()

    def _x_from_value(self, value: int, left: int, width: int) -> float:
        if self.max_value <= 0:
            return float(left)
        value = min(max(int(value), 0), self.max_value)
        return left + (value / self.max_value) * width

    def _draw_marker(
        self,
        value: int | None,
        label: str,
        color: str,
        top: int,
        bottom: int,
        left: int,
        width: int,
        label_offset: int,
    ) -> None:
        if value is None:
            return
        x = self._x_from_value(value, left, width)
        self.canvas.create_line(x, top, x, bottom, fill=color, width=2)
        caption = f"{label} {value}"
        text_id = self.canvas.create_text(
            x + 3,
            top + label_offset,
            text=caption,
            fill=color,
            anchor="nw",
            font=("맑은 고딕", 8, "bold"),
        )
        bounds = self.canvas.bbox(text_id)
        if bounds and bounds[2] > self.canvas.winfo_width() - 3:
            self.canvas.itemconfigure(text_id, anchor="ne")
            self.canvas.coords(text_id, x - 3, top + label_offset)

    def _draw(self) -> None:
        self.canvas.delete("all")
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if width < 100 or height < 75:
            return
        metrics = self._metrics
        left = max(42, metrics.measure("픽셀수") + 14)
        right = max(16, metrics.measure(str(self.max_value)) // 2 + 6)
        top = 14
        label_height = metrics.metrics("linespace")
        bottom = max(top + 2, height - label_height - 14)
        graph_width = max(width - left - right, 1)
        graph_height = max(bottom - top, 1)

        self.canvas.create_rectangle(
            left,
            top,
            left + graph_width,
            bottom,
            outline="#DDDDDD",
            fill="#FFFFFF",
        )

        if self.histogram is None or self.histogram.size == 0:
            self.canvas.create_text(
                width // 2,
                height // 2,
                text="이미지 없음",
                fill="#777777",
                font=("맑은 고딕", 10),
            )
            self.legend_var.set("이미지를 열면 분포도가 표시됩니다.")
            return

        hist = self.histogram.astype(np.float64)
        # SEM 이미지처럼 특정 밝기에 픽셀이 몰리는 경우도 보여주기 위해 log 스케일로 표시한다.
        y = np.log1p(hist)
        max_y = float(y.max())
        if max_y <= 0:
            max_y = 1.0

        points: list[float] = []
        bins = len(y)
        for index, value in enumerate(y):
            x = left + (index / max(bins - 1, 1)) * graph_width
            yy = bottom - (value / max_y) * graph_height
            points.extend([x, yy])

        if len(points) >= 4:
            self.canvas.create_line(*points, fill="#555555", width=1.5)

        # 축 눈금
        for fraction, label in (
            (0.0, "0"),
            (0.5, f"{self.max_value // 2}"),
            (1.0, f"{self.max_value}"),
        ):
            x = left + fraction * graph_width
            self.canvas.create_line(x, bottom, x, bottom + 4, fill="#888888")
            self.canvas.create_text(
                x,
                bottom + 6 + label_height // 2,
                text=label,
                fill="#555555",
                font=("맑은 고딕", 8),
            )

        self.canvas.create_text(
            8,
            top,
            text="픽셀수\n(log)",
            fill="#555555",
            anchor="nw",
            font=("맑은 고딕", 8),
        )

        # 자동경계가 계산된 경우:
        # - 어두운/밝은: 보정, mask, mask 적용 2차경계설정 반영 전 1차 자동경계
        # - 어두운2/밝은2: 현재 실제 적용 경계값
        #   자동경계 적용 직후에는 모든 보정과 2차경계설정까지 반영된 최종 자동경계이고,
        #   사용자가 슬라이더/입력칸으로 수동 조정하면 그 수동값을 즉시 따라간다.
        active_thresholds: tuple[int, int] | None = None
        if self.dark_threshold is not None and self.bright_threshold is not None:
            active_thresholds = (int(self.dark_threshold), int(self.bright_threshold))
        elif self.final_thresholds is not None:
            active_thresholds = self.final_thresholds

        if self.base_thresholds is not None:
            self._draw_marker(
                self.base_thresholds[0],
                "어두운",
                "#1F77B4",
                top,
                bottom,
                left,
                graph_width,
                2,
            )
            self._draw_marker(
                self.base_thresholds[1],
                "밝은",
                "#D62728",
                top,
                bottom,
                left,
                graph_width,
                18,
            )

            if active_thresholds is not None:
                self._draw_marker(
                    active_thresholds[0],
                    "어두운2",
                    "#2CA02C",
                    top,
                    bottom,
                    left,
                    graph_width,
                    34,
                )
                self._draw_marker(
                    active_thresholds[1],
                    "밝은2",
                    "#9467BD",
                    top,
                    bottom,
                    left,
                    graph_width,
                    50,
                )
        else:
            # 자동경계가 아직 없으면 현재 입력 임계값만 참고선으로 표시한다.
            self._draw_marker(
                self.dark_threshold,
                "어두운",
                "#1F77B4",
                top,
                bottom,
                left,
                graph_width,
                2,
            )
            self._draw_marker(
                self.bright_threshold,
                "밝은",
                "#D62728",
                top,
                bottom,
                left,
                graph_width,
                18,
            )

        self.legend_var.set(
            f"{self.input_label} 밝기 분포 · 세로축은 픽셀 수의 로그값입니다. "
            "어두운/밝은=보정 전 1차 자동경계, "
            "어두운2/밝은2=현재 실제 적용 경계값입니다."
        )
