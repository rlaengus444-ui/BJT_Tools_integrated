"""Interactive orthographic viewer for a scan mesh."""

import math
import tkinter as tk

import numpy as np
from PIL import Image, ImageDraw, ImageTk


BACKGROUND = "#121c29"
AXIS_COLORS = {"X": "#ff9188", "Y": "#93e6a9", "Z": "#9dbfff"}
MEASUREMENT_COLORS = {
    **AXIS_COLORS, "D1": "#ff9188", "D2": "#93e6a9", "D3": "#e7bbff", "H": "#9dbfff",
}
NUMBER_COLOR = "#ffeb55"


class MeshViewer(tk.Canvas):
    def __init__(self, parent, select_specimen):
        super().__init__(parent, background=BACKGROUND, highlightthickness=0, takefocus=True)
        self.select_specimen = select_specimen
        self.scan = None
        self.selected = None
        self.lines = {}
        self.reference = None
        self.only_specimens = False
        self.target = np.zeros(3)
        self.radius = 1.0
        self.yaw = math.radians(14)
        self.pitch = math.radians(59)
        self.zoom = 1.0
        self.pan = np.zeros(2)
        self.photo = None
        self.render_id = None
        self.zoom_id = None
        self.interacting = False
        self.drag = None
        self.label_locations = {}
        self.bind("<Configure>", lambda _event: self.redraw())
        self.bind("<MouseWheel>", self.on_wheel)
        self.bind("<Home>", lambda _event: self.reset_view())
        for button in (1, 2, 3):
            self.bind(f"<ButtonPress-{button}>", self.on_press)
            self.bind(f"<B{button}-Motion>", self.on_drag)
            self.bind(f"<ButtonRelease-{button}>", self.on_release)

    def set_scan(self, scan):
        self.scan = scan
        self.selected = None
        self.lines = {}
        self.update_specimens()
        self.reset_view()

    def update_specimens(self):
        self.face_owners = np.zeros(len(self.scan.faces), dtype=np.int32)
        for specimen in self.scan.specimens:
            self.face_owners[specimen.face_ids] = specimen.number
        self.update_geometry()

    def destroy(self):
        for callback in (self.render_id, self.zoom_id):
            if callback is not None:
                self.after_cancel(callback)
        super().destroy()

    def filter_specimens(self, enabled):
        self.only_specimens = enabled
        if self.scan:
            self.update_geometry()
            self.fit_view()

    def update_geometry(self):
        active = self.face_owners != 0 if self.only_specimens else slice(None)
        self.faces = self.scan.faces[active]
        self.owners = self.face_owners[active]
        self.normals = self.scan.normals[active]
        self.vertices = self.scan.vertices
        self.visible_vertices = np.unique(self.faces)
        self.point_owners = np.zeros(len(self.vertices), dtype=np.int32)
        self.point_owners[self.faces.ravel()] = np.repeat(self.owners, 3)

    def reset_view(self):
        self.yaw = math.radians(14)
        self.pitch = math.radians(59)
        self.fit_view()

    def top_view(self):
        self.yaw = 0
        self.pitch = math.pi / 2
        self.fit_view()

    def fit_view(self):
        if self.scan and len(self.visible_vertices):
            points = self.vertices[self.visible_vertices].astype(np.float64)
            self.target = (points.min(axis=0) + points.max(axis=0)) / 2
            self.radius = max(np.linalg.norm(points - self.target, axis=1).max(), 1e-6)
        self.zoom = 1.0
        self.pan[:] = 0
        self.redraw()

    def select(self, number, lines):
        self.selected = number
        self.lines = lines
        self.redraw()

    def set_reference(self, reference):
        self.reference = reference
        self.redraw()

    def on_press(self, event):
        if self.scan is not None:
            self.focus_set()
            self.drag = (event.x, event.y, event.x, event.y, event.num, False)

    def on_drag(self, event):
        if self.drag is None:
            return
        start_x, start_y, last_x, last_y, button, moved = self.drag
        if not moved and math.hypot(event.x - start_x, event.y - start_y) < 3:
            return
        delta_x, delta_y = event.x - last_x, event.y - last_y
        if button == 1:
            self.yaw -= delta_x * 0.008
            self.pitch = np.clip(self.pitch + delta_y * 0.008, -math.pi / 2, math.pi / 2)
        else:
            self.pan += (delta_x, delta_y)
        self.drag = (start_x, start_y, event.x, event.y, button, True)
        self.redraw(interacting=True)

    def on_release(self, event):
        if self.drag is None:
            return
        _, _, _, _, button, moved = self.drag
        self.drag = None
        if button == 1 and not moved:
            for number, (x, y) in self.label_locations.items():
                if abs(event.x - x) <= 20 and abs(event.y - y) <= 14:
                    self.select_specimen(number)
                    break
        self.redraw()

    def on_wheel(self, event):
        if self.scan is None:
            return
        old = self.zoom
        self.zoom = np.clip(old * 1.16 ** (event.delta / 120), 0.2, 24)
        offset = np.array([event.x - self.winfo_width() / 2, event.y - self.winfo_height() / 2])
        self.pan = offset + (self.pan - offset) * (self.zoom / old)
        self.redraw(interacting=True)
        if self.zoom_id is not None:
            self.after_cancel(self.zoom_id)
        self.zoom_id = self.after(135, self.finish_zoom)

    def finish_zoom(self):
        self.zoom_id = None
        if self.drag is None:
            self.redraw()

    def redraw(self, interacting=False):
        self.interacting = interacting
        if self.render_id is None:
            self.render_id = self.after(16, self.draw_view)

    def camera(self):
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        right = (cy, sy, 0)
        up = (-sy * sp, cy * sp, cp)
        towards = (sy * cp, -cy * cp, sp)
        basis = np.array([right, up, towards]).T
        return basis if self.reference is None else self.reference @ basis

    def project(self, points, basis, width, height):
        coordinates = (points - self.target) @ basis
        scale = min(width, height) * 0.455 * self.zoom / self.radius
        coordinates[:, 0] = coordinates[:, 0] * scale + width / 2 + self.pan[0]
        coordinates[:, 1] = -coordinates[:, 1] * scale + height / 2 + self.pan[1]
        return coordinates

    def color_table(self):
        colors = np.empty((len(self.scan.specimens) + 1, 3), dtype=np.float32)
        colors[0] = (102, 121, 142)
        colors[1:] = (128, 195, 190)
        if self.selected is not None:
            colors[self.selected] = (164, 223, 214)
        return colors

    def draw_view(self):
        self.render_id = None
        width, height = self.winfo_width(), self.winfo_height()
        if width < 2 or height < 2:
            return
        self.delete("all")
        self.label_locations.clear()
        if self.scan is None:
            self.create_text(
                width / 2, height / 2, text="VLD4, STEP 또는 STL 파일을 여기에 놓으세요",
                fill="#d7e2ef", font=("Malgun Gothic", 16, "bold"),
                width=width - 24, justify="center",
            )
            return

        basis = self.camera()
        projected = self.project(self.vertices, basis, width, height)
        colors = self.color_table()
        if self.interacting:
            image = self.render_points(width, height, projected, colors)
        else:
            image = self.render_faces(width, height, projected, basis, colors)
        self.photo = ImageTk.PhotoImage(image, master=self)
        self.create_image(0, 0, image=self.photo, anchor="nw")
        self.draw_axes(basis, height)
        self.draw_measurements(basis, width, height)
        self.draw_labels(basis, width, height)

    def render_points(self, width, height, projected, colors):
        pixels = np.empty((height, width, 3), dtype=np.uint8)
        pixels[:] = (18, 28, 41)
        points = projected[self.visible_vertices]
        xs, ys = np.rint(points[:, :2]).astype(np.int32).T
        visible = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        indices = np.flatnonzero(visible)
        indices = indices[np.argsort(points[indices, 2])]
        pixels[ys[indices], xs[indices]] = colors[self.point_owners[self.visible_vertices[indices]]]
        return Image.fromarray(pixels)

    def render_faces(self, width, height, projected, basis, colors):
        image = Image.new("RGB", (width, height), BACKGROUND)
        draw_polygon = ImageDraw.Draw(image).polygon
        projected_faces = projected[self.faces]
        x, y, depths = projected_faces.transpose(2, 0, 1)
        visible = (
            (x.max(axis=1) >= 0) & (x.min(axis=1) < width)
            & (y.max(axis=1) >= 0) & (y.min(axis=1) < height)
        )
        ids = np.flatnonzero(visible)
        ids = ids[np.argsort(depths[ids].mean(axis=1), kind="stable")]
        coordinates = np.rint(projected_faces[ids, :, :2]).astype(np.int32).reshape(-1, 6)
        normals = self.normals[ids]
        headlight = basis @ np.array([-0.32, 0.52, 0.79])
        light = np.clip(np.abs(normals @ headlight), 0, 1)
        rgb = (colors[self.owners[ids]] * (0.44 + 0.56 * light[:, None])).astype(np.int32)
        ink = rgb @ np.array([1, 256, 65536], dtype=np.int32)
        for polygon, color in zip(coordinates.tolist(), ink.tolist()):
            draw_polygon(polygon, fill=color)
        return image

    def draw_axes(self, basis, height):
        origin = np.array([38, height - 38])
        axes = self.reference
        if axes is None and self.selected is not None:
            axes = self.scan.specimens[self.selected - 1].basis
        directions = basis if axes is None else axes.T @ basis
        for axis, direction in zip(AXIS_COLORS, directions):
            end = origin + direction[:2] * (24, -24)
            self.create_line(*origin, *end, width=2, fill=AXIS_COLORS[axis])
            self.create_text(*end, text=axis, fill=AXIS_COLORS[axis],
                             font=("Segoe UI", 9, "bold"), anchor="sw")

    def draw_measurements(self, basis, width, height):
        for axis, value in self.lines.items():
            if value is None:
                continue
            start, end = self.project(np.stack((value.start, value.end)), basis, width, height)[:, :2]
            if np.linalg.norm(end - start) < 4:
                continue
            self.create_line(*start, *end, width=5, fill=BACKGROUND)
            color = MEASUREMENT_COLORS[axis]
            self.create_line(*start, *end, width=2, fill=color, arrow="both")
            if axis not in AXIS_COLORS:
                self.create_text(*end, text=axis, fill=color, anchor="sw", font=("Segoe UI", 9, "bold"))

    def draw_labels(self, basis, width, height):
        if not self.scan.specimens:
            return
        anchors = np.stack([item.anchor for item in self.scan.specimens])
        points = self.project(anchors, basis, width, height)[:, :2]
        for (x, y), specimen in zip(points, self.scan.specimens):
            if not (0 <= x < width and 0 <= y < height):
                continue
            number = specimen.number
            self.label_locations[number] = (x, y)
            outline = "#d4bd49" if number == self.selected else "#324053"
            self.create_rectangle(x - 15, y - 12, x + 15, y + 12,
                                  fill=BACKGROUND, outline=outline)
            self.create_text(x, y, text=str(number), fill=NUMBER_COLOR,
                             font=("Segoe UI", 12, "bold"))
