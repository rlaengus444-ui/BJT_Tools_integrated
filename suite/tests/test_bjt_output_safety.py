"""Run the production STL publication path without a GUI or a physical printer."""
import ast
import hashlib
from pathlib import Path
import json
import os
import shutil
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE))
import slice_stack_publish as publisher
SOURCE = SUITE / "sources" / "260914_BJT_model_to_lattice_STL_all_in_one.py"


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
                                                       "alignment", "compare", "number_tools", "nesting",
                                                       "ir_feedback", "chitu_checker"]),
                             ("layer_formats.py", [t["id"] for t in manifest["tools"]]),
                             ("slice_compare_engine.py", ["inspection", "compare", "exchanger"]),
                             ("studio_checks.py", ["inspection"]),
                             ("slice_replace_validation.py", ["exchanger", "inspection"]),
                             ("bjt_mesh_native.py", ["bjt", "overlay"]),
                             ("bjt_model/layer_stack.py", ["bjt"])]:
            dependency, = [d for d in manifest["dependencies"] if d["path"] == path]
            self.assertEqual(set(dependency["tools"]), set(owners))
            with patch.object(suite_loader, "read_manifest", return_value=manifest), \
                 patch.dict(dependency, sha256="0" * 64), \
                 patch.object(suite_loader, "compile_tool", side_effect=AssertionError("unchecked helper")):
                for owner in owners:
                    with self.subTest(tool=owner, path=path), self.assertRaisesRegex(RuntimeError, Path(path).name):
                        suite_loader.ToolLoader().load(owner)


class OutputSafetyTests(unittest.TestCase):
    def setUp(self):
        from bjt_model import pipeline

        self.pipeline = pipeline
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.input = self.root / "part__cert_pending.stl"
        self.input.write_bytes(b"original geometry")
        self.output = self.root / "part.stl"
        self.report = self.output.with_suffix(".run.json")
        self.params = pipeline.PipelineParams(input_path=self.input, output_stl=self.output,
            mode="3D 모델 → 전체 처리", surface_mode="원본 충실형", save_raw_slices=True,
            save_lattice_slices=True, dpi_x=400, dpi_y=400, layer_thickness_mm=.1,
            shell_mm=2, lattice_width_mm=.4, spacing_mm=2, lattice_type="선격자",
            pattern="사각", axes="xyz", shell_method="EDT", workers=1, crop_xy=True,
            crop_z=True, crop_margin_px=2, center_xy=True, max_triangles=None, input_unit="mm",
            batch_layers=1, slice_margin_px=0, intermediate_format="BMP", verify_layer_xor=False)
        self.payload = bytes(80) + b"\x01\0\0\0" + bytes(50)
        self.render = Mock(side_effect=lambda p, *a, **kw: p.output_stl.write_bytes(self.payload))
        self.verify = Mock(return_value=dict(triangles=1, bytes=134, degenerate_triangles=0,
                                              bounds_min=[], bounds_max=[], extents=[]))
        self.enterContext(patch.object(pipeline, "slice_model_to_images", self.slice))
        self.enterContext(patch.object(pipeline.lattice_core, "run_conversion", self.convert))
        self.enterContext(patch.object(pipeline, "_aio_v37_final_fast_verify", self.verify))
        self.enterContext(patch.object(pipeline.recon_core, "reconstruct_streaming", self.render))

    @staticmethod
    def slice(_model, folder, *args, **kwargs):
        Image.new("L", (2, 2), 255).save(folder / "0001.bmp")
        return SimpleNamespace(layer_count=1)

    @staticmethod
    def convert(params, *args, layer_stack):
        destinations = tuple(params.output_dir / path.name for path in layer_stack.paths)
        for source, destination in zip(layer_stack.paths, destinations):
            shutil.copy2(source, destination)
        return layer_stack.with_images(destinations)

    def execute(self, event=None):
        return self.pipeline.run_pipeline(self.params, Mock(), event or threading.Event(),
                                          self.root / "scratch", Mock())

    def attempts(self):
        return [json.loads(path.read_bytes()) for path in self.root.glob("part.stl.run-*.json")]

    def tearDown(self):
        self.assertEqual(self.input.read_bytes(), b"original geometry")
        self.assertEqual(list(self.root.glob(".bjt-*")), [])

    def test_source_named_like_old_pending_survives_single_publication(self):
        self.output.write_bytes(b"old output")
        with patch.object(publisher, "_move_to_empty", wraps=publisher._move_to_empty) as change:
            path, _, _ = self.execute()
        published = [item for item in change.call_args_list if item.args[1] == self.output]
        self.assertEqual(len(published), 1)
        self.assertEqual(path.read_bytes(), self.payload)
        record = json.loads(self.report.read_bytes())
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["stl_sha256"], hashlib.sha256(self.payload).hexdigest())
        self.assertEqual(self.attempts(), [record])
        self.assertFalse(self.render.call_args.args[0].output_stl.parent.exists())

    def test_failed_verification_preserves_previous_output_and_unowned_files(self):
        sibling = self.root / "part__cert_pending__global_compact.stl"
        sibling.write_bytes(b"unrelated")
        self.output.write_bytes(b"previous")
        self.report.write_bytes(b'{"status":"completed","run_id":"previous"}')
        previous_report = self.report.read_bytes()
        self.verify.side_effect = ValueError("invalid edges")
        with self.assertRaisesRegex(ValueError, "invalid edges"):
            self.execute()
        self.assertEqual(self.output.read_bytes(), b"previous")
        self.assertEqual(sibling.read_bytes(), b"unrelated")
        self.assertEqual(self.report.read_bytes(), previous_report)
        failure, = self.attempts()
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(failure["error"], "invalid edges")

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

    def test_success_cancel_failure_success_keep_model_and_report_paired(self):
        from bjt_model.common import CancelledError

        self.execute()
        previous = (self.output.read_bytes(), self.report.read_bytes())
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(CancelledError):
            self.execute(cancelled)
        self.assertEqual((self.output.read_bytes(), self.report.read_bytes()), previous)
        self.verify.side_effect = ValueError("invalid edges")
        with self.assertRaisesRegex(ValueError, "invalid edges"):
            self.execute()
        self.assertEqual((self.output.read_bytes(), self.report.read_bytes()), previous)

        self.payload = b"new model" + self.payload[9:]
        self.verify.side_effect = None
        self.execute()
        report = json.loads(self.report.read_bytes())
        self.assertNotEqual(report["run_id"], json.loads(previous[1])["run_id"])
        self.assertEqual(report["stl_sha256"], hashlib.sha256(self.output.read_bytes()).hexdigest())
        attempts = self.attempts()
        self.assertCountEqual([item["status"] for item in attempts],
                              ["completed", "cancelled", "failed", "completed"])
        self.assertEqual(len({item["run_id"] for item in attempts}), 4)

    def test_short_success_record_cannot_publish_stl(self):
        self.execute()
        previous = self.output.read_bytes(), self.report.read_bytes()
        save = Path.write_bytes
        def short(path, data):
            if path.name.endswith(".write.json"):
                save(path, data[:-1])
                return len(data)
            return save(path, data)
        with patch.object(Path, "write_bytes", short), self.assertRaisesRegex(OSError, "실행 기록"):
            self.execute()
        self.assertEqual((self.output.read_bytes(), self.report.read_bytes()), previous)

    def test_report_promotion_failure_restores_previous_pair(self):
        self.execute()
        previous = (self.output.read_bytes(), self.report.read_bytes())
        replace = publisher._move_to_empty
        self.payload = b"new model" + self.payload[9:]

        def refuse_report(source, destination):
            if destination == self.report and source.name.endswith(".new"):
                raise PermissionError("blocked report")
            return replace(source, destination)

        with patch.object(publisher, "_move_to_empty", side_effect=refuse_report):
            with self.assertRaisesRegex(PermissionError, "blocked report"):
                self.execute()
        self.assertEqual((self.output.read_bytes(), self.report.read_bytes()), previous)
        self.assertCountEqual([item["status"] for item in self.attempts()], ["completed", "failed"])

    def test_cancel_after_stl_promotion_restores_previous_pair(self):
        from bjt_model.common import CancelledError

        self.execute()
        previous = (self.output.read_bytes(), self.report.read_bytes())
        cancel = threading.Event()
        replace = publisher._move_to_empty
        self.payload = b"new model" + self.payload[9:]

        def cancel_on_stl(source, destination):
            replace(source, destination)
            if destination == self.output and source.name.endswith(".new"):
                cancel.set()

        with patch.object(publisher, "_move_to_empty", side_effect=cancel_on_stl):
            with self.assertRaises(CancelledError):
                self.execute(cancel)
        self.assertEqual((self.output.read_bytes(), self.report.read_bytes()), previous)
        self.assertCountEqual([item["status"] for item in self.attempts()], ["completed", "cancelled"])
