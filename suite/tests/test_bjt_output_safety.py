"""Run the production STL publication path without a GUI or a physical printer."""
import ast
from pathlib import Path
import json
import os
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from bjt_kernel_support import load_definitions


SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE))
SOURCE = SUITE / "sources" / "260914_BJT_model_to_lattice_STL_all_in_one.py"
MODEL_PACKAGE = SUITE / "bjt_model"


class ShellResourceTests(unittest.TestCase):
    def test_direct_entry_finds_sibling_safety_module_before_launch(self):
        tree = ast.parse(SOURCE.read_bytes(), filename=str(SOURCE))
        entry, = [node for node in tree.body if isinstance(node, ast.If)
                  and isinstance(node.test, ast.Name) and node.test.id == "_BJT_LAUNCH_AS_MAIN"]
        runtime = SimpleNamespace(path=[str(SOURCE.parent)])
        with self.assertRaisesRegex(RuntimeError, "entry reached"):
            def main():
                self.assertEqual(Path(runtime.path[0]) / "slice_file_safety.py",
                                 SUITE / "slice_file_safety.py")
                raise RuntimeError("entry reached")
            exec(compile(ast.Module(body=[entry], type_ignores=[]), str(SOURCE), "exec"), {
                "__file__": str(SOURCE), "_BJT_LAUNCH_AS_MAIN": True, "sys": runtime,
                "Path": Path, "main": main,
            })

    def test_shared_helpers_are_checked_before_execution(self):
        import suite_loader
        manifest = suite_loader.read_manifest()
        for path, owners in [("slice_file_safety.py", ["bjt", "arrange", "overlay", "exchanger", "inspection",
                                                       "alignment", "compare", "number_tools"]),
                             ("layer_formats.py", [t["id"] for t in manifest["tools"]]),
                             ("slice_compare_engine.py", ["inspection", "compare", "exchanger"]),
                             ("studio_checks.py", ["inspection"]),
                             ("slice_replace_validation.py", ["exchanger", "inspection"]),
                             ("bjt_mesh_native.py", ["bjt", "overlay"])]:
            dependency, = [d for d in manifest["dependencies"] if d["path"] == path]
            self.assertEqual(set(dependency["tools"]), set(owners))
            with patch.object(suite_loader, "read_manifest", return_value=manifest), \
                 patch.dict(dependency, sha256="0" * 64), \
                 patch.object(suite_loader, "compile_tool", side_effect=AssertionError("unchecked helper")):
                for owner in owners:
                    with self.subTest(tool=owner, path=path), self.assertRaisesRegex(RuntimeError, path):
                        suite_loader.ToolLoader().load(owner)


class OutputSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = threading.local()
        common = load_definitions(MODEL_PACKAGE / "common.py",
                                  ["check_cancel", "CancelledError", "_bjt_timed"],
                                  dict(_BJT_STAGE_LOCAL=stage, time=time))
        cls.kernel = load_definitions(MODEL_PACKAGE / "pipeline.py", [
            "run_pipeline", "_bjt_unprofiled_pipeline", "_bjt_new_slice_folder",
            "_bjt_output_plan", "_bjt_render_stl",
        ], dict(Path=Path, os=os, tempfile=tempfile, json=json, struct=struct,
                _bjt_environment_report=lambda: dict(python_bits=64, logical_cpus=1, available_ram_bytes=1),
                format_bytes=str, format_seconds=str, APP_NAME="BJT", APP_VERSION="test",
                StageLogger=Mock(), validate_pipeline=Mock(), copy_or_link_images=Mock(),
                recon_core=SimpleNamespace(Params=SimpleNamespace), **common))
        cls.payload = bytes(80) + b"\x01\0\0\0" + bytes(50)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.input = self.root / "part__cert_pending.stl"
        self.input.write_bytes(b"original geometry")
        self.output = self.root / "part.stl"
        self.report = self.output.with_suffix(".run.json")
        self.params = SimpleNamespace(input_path=self.input, output_stl=self.output,
            mode="3D 모델 → 전체 처리", surface_mode="원본 충실형", save_raw_slices=True,
            save_lattice_slices=True, dpi_x=400, dpi_y=400, layer_thickness_mm=.1,
            shell_mm=2, lattice_width_mm=.4, spacing_mm=2, lattice_type="선격자",
            pattern="사각", axes="xyz", shell_method="EDT", workers=1, crop_xy=True,
            crop_z=True, crop_margin_px=2, center_xy=True, max_triangles=None)
        self.render = Mock(side_effect=lambda p, *a: p.output_stl.write_bytes(self.payload))
        self.verify = Mock(return_value=dict(triangles=1, bytes=134, degenerate_triangles=0,
                                              bounds_min=[], bounds_max=[], extents=[]))
        self.kernel.update(slice_model_to_images=Mock(),
                           lattice_core=SimpleNamespace(Params=SimpleNamespace, run_conversion=Mock(),
                                                        acceleration_fallback_reason=lambda: None),
                           _aio_v37_final_fast_verify=self.verify)
        self.kernel["recon_core"].reconstruct_streaming = self.render

    def execute(self):
        return self.kernel["run_pipeline"](self.params, Mock(), threading.Event(),
                                           self.root / "scratch", Mock())

    def tearDown(self):
        self.assertEqual(self.input.read_bytes(), b"original geometry")
        self.assertEqual(list(self.root.glob(".bjt-*")), [])

    def test_source_named_like_old_pending_survives_single_publication(self):
        self.output.write_bytes(b"old output")
        with patch.object(os, "replace", wraps=os.replace) as change:
            path, _, _ = self.execute()
        published = [item for item in change.call_args_list if item.args[1] == self.output]
        self.assertEqual(len(published), 1)
        self.assertEqual(path.read_bytes(), self.payload)
        self.assertEqual(json.loads(self.report.read_bytes())["status"], "completed")
        self.assertFalse(self.render.call_args.args[0].output_stl.parent.exists())

    def test_failed_verification_preserves_previous_output_and_unowned_files(self):
        sibling = self.root / "part__cert_pending__global_compact.stl"
        sibling.write_bytes(b"unrelated")
        self.output.write_bytes(b"previous")
        self.verify.side_effect = ValueError("invalid edges")
        with self.assertRaisesRegex(ValueError, "invalid edges"):
            self.execute()
        self.assertEqual(self.output.read_bytes(), b"previous")
        self.assertEqual(sibling.read_bytes(), b"unrelated")
        self.assertEqual(json.loads(self.report.read_bytes())["status"], "failed")

    def test_preflight_rejects_hard_link_to_input_for_both_destinations(self):
        for destination in (self.output, self.report):
            with self.subTest(name=destination.name):
                os.link(self.input, destination)
                with self.assertRaises(RuntimeError):
                    self.execute()
                self.render.assert_not_called()
                self.assertTrue(destination.samefile(self.input))
                destination.unlink()

    def test_output_replaced_by_another_writer_during_render_is_preserved(self):
        def race(*args, **kwargs):
            self.output.write_bytes(b"other writer")
            return self.verify.return_value
        self.verify.side_effect = race
        with self.assertRaises(RuntimeError):
            self.execute()
        self.assertEqual(self.output.read_bytes(), b"other writer")

    def test_previous_intermediate_folder_is_not_cleared(self):
        prev = self.root / "part_intermediate_scratch" / "01_raw_slices"
        prev.mkdir(parents=True)
        original = prev / "0001.bmp"
        original.write_bytes(b"previous")
        _, raw, _ = self.execute()
        self.assertNotEqual(raw, prev)
        self.assertEqual(original.read_bytes(), b"previous")
