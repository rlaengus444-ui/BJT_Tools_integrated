"""Exercise numbered model input, per-layer decoding, and instanced scene import."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bjt_model.pipeline import PipelineParams, copy_or_link_images, run_pipeline
from bjt_model.shell import load_image_gray
from bjt_model.slicing import load_mesh_mm
from bjt_model.volume import load_mask_full
from slice_file_safety import PENDING_STACK, reserve_folders


class LayerStackTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        self.source = self.folder / "layers"
        self.source.mkdir()
        self.destination = self.folder / "snapshot"
        self.log = SimpleNamespace(write=lambda *_: None, progress=lambda *_: None)

    def image(self, name, value=255, size=(24, 24)):
        image = self.source / name
        Image.new("L", size, value).save(image)
        return image

    def params(self):
        return PipelineParams(
            mode="기존 슬라이스 → 격자화+재구성", input_path=self.source,
            output_stl=self.source / "shape.stl", input_unit="mm", dpi_x=400, dpi_y=400,
            layer_thickness_mm=.1, slice_margin_px=2, batch_layers=8, shell_mm=2,
            lattice_width_mm=.4, spacing_mm=2, lattice_type="선격자", pattern="헥사고날",
            axes="xyz", shell_method="고속 정밀 EDT (정밀도 고정)", surface_mode="원본 충실형",
            crop_xy=True, crop_z=True, crop_margin_px=0, center_xy=True, workers=1, max_triangles=None,
            save_raw_slices=True, save_lattice_slices=True, intermediate_format="BMP", verify_layer_xor=False,
        )

    def generate(self, params):
        return run_pipeline(params, self.log, threading.Event(), self.folder / "work", lambda *_: None)

    def test_mixed_webp_and_jpeg_keep_layer_count_and_lossless_masks(self):
        # Alphabetic order differs from numeric order. Distinct XY material
        # positions make an order change visible in the lattice stack.
        for number, name in enumerate(("B1.png", "A2.webp", "C3.jpg"), start=1):
            image = Image.new("L", (24, 24))
            image.paste(255, (number, 0, 19 + number, 24))
            image.save(self.source / name)
        stl, raw, lattice = self.generate(self.params())
        self.assertEqual({p.name for p in raw.iterdir()}, {"B1.png", "A2.webp", "C3.jpg"})
        self.assertEqual({p.name for p in lattice.iterdir()}, {"B1.png", "A2.png", "C3.png"})
        for number, name in enumerate(("B1.png", "A2.png", "C3.png"), start=1):
            with Image.open(lattice / name) as image:
                self.assertEqual(set(np.asarray(image).ravel()), {0, 255})
                self.assertEqual(image.getbbox(), (number, 0, 19 + number, 24))
        self.assertAlmostEqual(trimesh.load_mesh(stl).extents[2], .30, places=6)
        report = json.loads(stl.with_suffix(".run.json").read_bytes())
        self.assertEqual(report["layers"]["count"], 3)
        self.assertEqual(report["stl_sha256"], hashlib.sha256(stl.read_bytes()).hexdigest())

    def test_both_folder_modes_reject_a_missing_layer_and_preserve_previous_pair(self):
        self.image("1.png")
        self.image("3.png")
        params = self.params()
        current = params.output_stl
        report = current.with_suffix(".run.json")
        current.write_bytes(b"previous model")
        report.write_bytes(b"previous report")
        for mode in ("기존 슬라이스 → 격자화+재구성", "격자 슬라이스 → 재구성"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "연속되지"):
                self.generate(replace(params, mode=mode))
            self.assertEqual((current.read_bytes(), report.read_bytes()), (b"previous model", b"previous report"))

    def test_explicit_blank_middle_layer_is_retained(self):
        self.image("1.png")
        self.image("2.png", 0)
        self.image("3.png")
        stl, _, _ = self.generate(replace(self.params(), mode="격자 슬라이스 → 재구성"))
        mesh = trimesh.load_mesh(stl)
        self.assertAlmostEqual(mesh.extents[2], .30, places=6)
        self.assertEqual(len(mesh.split()), 2)

    def test_preserved_identical_generated_layers_are_independent_files(self):
        cube = self.source / "model.stl"
        trimesh.creation.box(extents=[1, 1, .29]).export(cube)
        stl, raw, _ = self.generate(replace(self.params(), mode="3D 모델 → 전체 처리", input_path=cube))
        layers = sorted(raw.iterdir())
        self.assertEqual(len(layers), 3)
        self.assertEqual(layers[0].read_bytes(), layers[1].read_bytes())
        self.assertFalse(layers[0].samefile(layers[1]))
        self.assertAlmostEqual(trimesh.load_mesh(stl).extents[2], .30, places=6)

    def test_model_file_blocks_pending_or_active_writers_and_detects_edit_during_import(self):
        model = self.source / "layout.stl"
        trimesh.creation.box(extents=[1, 1, .29]).export(model)
        output = self.folder / "export" / "model.stl"
        output.parent.mkdir()
        output.write_bytes(b"previous model")
        report = output.with_suffix(".run.json")
        report.write_bytes(b"previous report")
        params = replace(self.params(), mode="3D 모델 → 전체 처리", input_path=model, output_stl=output)

        with reserve_folders("packing writer", write=[model.parent]):
            with self.assertRaisesRegex(RuntimeError, "packing writer"):
                self.generate(params)
        marker = model.parent / PENDING_STACK
        marker.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, PENDING_STACK):
            self.generate(params)
        marker.unlink()

        load = trimesh.load

        def load_and_edit(*args, **kwargs):
            with self.assertRaisesRegex(RuntimeError, "3D 모델 읽기"):
                with reserve_folders("competing writer", write=[model.parent]):
                    self.fail("writer was admitted during model import")
            geometry = load(*args, **kwargs)
            with model.open("ab") as stream:
                stream.write(b"external edit")
            return geometry

        with patch.object(trimesh, "load", side_effect=load_and_edit):
            with self.assertRaisesRegex(RuntimeError, "3D 모델 파일이 바뀌었습니다"):
                self.generate(params)
        self.assertEqual((output.read_bytes(), report.read_bytes()), (b"previous model", b"previous report"))

    def test_snapshot_checks_formats_numbers_size_and_decoding(self):
        def broken(path):
            path.write_bytes(b"broken image")

        self.image("1.png")
        for name, write, error in [
            ("2.gif", lambda p: self.image(p.name), "지원하지 않는"),
            ("02.png", broken, "읽을 수 없습니다"),
            ("2.png", lambda p: self.image(p.name, size=(23, 24)), "해상도가"),
            ("01.png", lambda p: self.image(p.name), "중복"),
            ("1_1.png", lambda p: self.image(p.name), "층 번호를 하나만"),
            ("-2.png", lambda p: self.image(p.name), "층 번호를 하나만"),
        ]:
            with self.subTest(name=name):
                path = self.source / name
                write(path)
                with self.assertRaisesRegex(ValueError, error):
                    copy_or_link_images(self.source, self.destination)
                self.assertEqual(list(self.destination.glob("*")), [])
                path.unlink()

    def test_snapshot_blocks_active_writer_and_pending_change_and_copies_independently(self):
        first = self.image("1.png")
        self.image("2.png")
        with reserve_folders("simulated writer", write=[self.source]):
            with self.assertRaises(RuntimeError):
                copy_or_link_images(self.source, self.destination)
        marker = self.source / PENDING_STACK
        marker.write_text("{}", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            copy_or_link_images(self.source, self.destination)
        marker.unlink()
        layer_stack = copy_or_link_images(self.source, self.destination)
        self.assertEqual(layer_stack.numbers, (1, 2))
        self.assertFalse(first.samefile(layer_stack.paths[0]))
        copied = layer_stack.paths[0].read_bytes()
        self.image("1.png", 0)
        self.assertEqual(layer_stack.paths[0].read_bytes(), copied)

    def test_snapshot_rejects_membership_and_file_changes_during_copy(self):
        self.image("1.png")
        self.image("2.png")
        copy = shutil.copyfileobj
        for change in (lambda: self.image("3.png"), lambda: self.image("2.png", 0)):
            with self.subTest(change=change):
                changed = False

                def copy_and_change(source, target):
                    nonlocal changed
                    copy(source, target)
                    if not changed:
                        changed = True
                        change()

                with patch.object(shutil, "copyfileobj", side_effect=copy_and_change):
                    with self.assertRaisesRegex(RuntimeError, "바뀌었습니다"):
                        copy_or_link_images(self.source, self.destination)
                self.assertEqual(list(self.destination.glob("*")), [])
                (self.source / "3.png").unlink(missing_ok=True)

    def test_model_decoders_agree_on_alpha_palette_and_unsigned_16_bit(self):
        for white, material in ((True, 255), (False, 0)):
            rgba = Image.new("RGBA", (3, 1))
            rgba.putdata([(material, material, material, alpha) for alpha in (0, 128, 255)])
            pal = Image.new("P", (2, 1))
            pal.putpalette([material] * 6 + [0] * (768 - 6))
            pal.putdata([0, 1])
            pal.info["transparency"] = 0
            for name, image, expected_gray in (
                ("alpha.png", rgba, [0, 128, 255] if white else [255, 127, 0]),
                ("palette.png", pal, [0, 255] if white else [255, 0]),
            ):
                with self.subTest(white=white, name=name):
                    path = self.source / name
                    image.save(path)
                    _, gray = load_image_gray(path, white)
                    self.assertEqual(gray.ravel().tolist(), expected_gray)
                    mask = load_mask_full(path, 128, white, image.size)
                    self.assertTrue(mask[0, -1])
                    self.assertFalse(mask[0, 0])
        sixteen = self.source / "16.png"
        Image.fromarray(np.array([[0, 256, 30000, 65535]], dtype=np.uint16)).save(sixteen)
        _, gray = load_image_gray(sixteen)
        self.assertEqual(gray.ravel().tolist(), [0, 1, 117, 255])
        self.assertEqual(load_mask_full(sixteen, 128, True, (4, 1)).tolist(), [[False, False, False, True]])


class MeshSceneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "assembly.glb"
        self.log = SimpleNamespace(write=lambda *_: None)

    @staticmethod
    def line():
        return trimesh.load_path(np.array([[0., 0., 0.], [1., 0., 0.]]))

    def test_mixed_glb_keeps_repeated_mesh_nodes(self):
        scene = trimesh.Scene()
        translate = trimesh.transformations.translation_matrix
        scene.add_geometry(trimesh.creation.box(), node_name="first", geom_name="box",
                           transform=translate([5, 0, 0]))
        scene.graph.update(frame_to="second", matrix=translate([15, 0, 0]), geometry="box")
        for index in range(3):
            scene.add_geometry(self.line(), node_name=f"line{index}")
        self.path.write_bytes(scene.export(file_type="glb"))
        mesh = load_mesh_mm(self.path, "mm", self.log)
        self.assertEqual(len(mesh.faces), 24)
        np.testing.assert_allclose(mesh.bounds[:, 0], [4.5, 15.5], atol=1e-6)

    def test_nested_rotation_and_nonuniform_scale_show_world_coordinates(self):
        scene = trimesh.Scene()
        translate = trimesh.transformations.translation_matrix
        rotate = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1])
        scene.graph.update(frame_to="parent", matrix=translate([10, 20, 30]) @ rotate)
        scene.add_geometry(trimesh.creation.box(extents=[1, 2, 3]), node_name="box",
                           parent_node_name="parent", transform=translate([5, 0, 0]) @ np.diag([2, 3, 4, 1]))
        scene.add_geometry(self.line())
        self.path.write_bytes(scene.export(file_type="glb"))
        mesh = load_mesh_mm(self.path, "mm", self.log)
        self.assertEqual(len(mesh.faces), 12)
        np.testing.assert_allclose(mesh.bounds, [[7, 24, 24], [13, 26, 36]], atol=1e-6)

    def test_lines_only_scene_is_rejected(self):
        scene = trimesh.Scene(self.line())
        self.path.write_bytes(scene.export(file_type="glb"))
        with self.assertRaisesRegex(ValueError, "삼각형"):
            load_mesh_mm(self.path, "mm", self.log)

    def test_invalid_mesh_transform_is_rejected(self):
        scene = trimesh.Scene()
        unsupported = np.eye(4)
        unsupported[0, 3] = np.nan
        scene.add_geometry(trimesh.creation.box(), transform=unsupported)
        self.path.touch()
        with patch.object(trimesh, "load", return_value=scene):
            with self.assertRaisesRegex(ValueError, "변환"):
                load_mesh_mm(self.path, "mm", self.log)
