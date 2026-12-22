"""Offline publication and rollback checks with synthetic images, no GUI."""
import importlib.util
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE))
from slice_file_safety import OutputPlan, PENDING_STACK, atomic_write, reserve_folders
from slice_stack_publish import recover_output
import slice_replace_validation


def load(name):
    spec = importlib.util.spec_from_file_location("_test_" + name, SUITE / "sources" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    with patch.object(subprocess, "run", side_effect=RuntimeError("No package installs in tests")):
        spec.loader.exec_module(module)
    return module


class SliceFileSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exchange = load("slice exchanger")
        slice_replace_validation.install(cls.exchange)
        cls.overlay = load("slice_folder_overlay")
        cls.arrange = load("slicing arrange")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.a, self.b, self.out = (self.root / p for p in ("a", "b", "out"))
        for folder in (self.a, self.b, self.out):
            folder.mkdir()
        for i in (1, 2, 3):
            Image.new("L", (6, 5), i * 10).save(self.a / f"{i}.bmp")
            Image.new("L", (6, 5), i * 50).save(self.b / f"{i}.bmp")
        self.before = self.snapshot(self.a)
        self.logs = []

    def tearDown(self):
        self.assertEqual([], list(self.root.rglob(".bjt-*")))
        # Exceptions, cancellations and rollbacks must not leave reservations.
        with reserve_folders('test', write=(self.a, self.b, self.out)):
            pass

    def test_atomic_folder_claims_allow_readers_and_reject_overlaps(self):
        alias = self.b / '..' / self.a.name
        with reserve_folders('inspection', read=[self.a]):
            with reserve_folders('reader', read=[alias]):
                with self.assertRaisesRegex(RuntimeError, 'inspection|reader'):
                    with reserve_folders('conflict', write=[self.out, alias]):
                        self.fail()
                # Even a multi-folder conflict must leave unrelated folders usable.
                with reserve_folders('other', write=[self.out]):
                    with self.assertRaisesRegex(RuntimeError, 'other'):
                        with reserve_folders('write', write=[self.out]):
                            self.fail()
                    with self.assertRaisesRegex(RuntimeError, 'other'):
                        with reserve_folders('read', read=[self.out]):
                            self.fail()
            with self.assertRaisesRegex(RuntimeError, 'inspection'):
                self.replace()
        with reserve_folders('pending', write=[self.b]):
            with self.assertRaisesRegex(RuntimeError, 'pending'):
                self.run_overlay(self.out)
        self.assertFalse(list(self.a.glob('_backup*')))
        self.assertEqual(self.before, self.snapshot(self.a))

    def test_recursive_inspection_conflicts_with_nested_writers_in_both_orders(self):
        nested = self.a / 'new' / 'deeper'
        with reserve_folders('A/B', read_trees=[self.a]):
            with reserve_folders('reader', read=[nested]), reserve_folders('outside', write=[self.b]):
                with self.assertRaisesRegex(RuntimeError, 'A/B'):
                    with reserve_folders('writer', write=[nested]):
                        self.fail()
        with reserve_folders('writer', write=[nested]), reserve_folders('flat', read=[self.a]):
            with self.assertRaisesRegex(RuntimeError, 'writer'):
                with reserve_folders('A/B', read_trees=[self.a]):
                    self.fail()

    def test_links_are_not_layer_inputs(self):
        first = self.a / '1.bmp'
        with patch.object(Path, 'is_symlink', lambda path: path == first):
            for scan in (self.arrange.list_images, self.overlay.find_images, self.exchange.build_number_file_map):
                with self.assertRaisesRegex(RuntimeError, '링크'):
                    scan(self.a)
            with self.assertRaisesRegex(RuntimeError, '링크'):
                OutputPlan([first], [self.out / '1.bmp'])

    def test_changed_folder_and_new_destination_during_reservation(self):
        draft = self.root / 'new'
        with reserve_folders('initial', write=[draft]) as refresh:
            draft.mkdir()
            refresh()
            with self.assertRaisesRegex(RuntimeError, 'initial'):
                with reserve_folders('alias', read=[self.a / '..' / 'new']):
                    self.fail()
            # Simulate a junction retarget without touching the filesystem.
            with patch('slice_file_safety._folder_keys', return_value={('path', 'different')}):
                with self.assertRaisesRegex(RuntimeError, '바뀌었습니다'):
                    refresh()
        with reserve_folders('retry', write=[draft]):
            pass

    @staticmethod
    def snapshot(folder):
        return {p.name: p.read_bytes() for p in folder.glob("*.bmp")}

    def replace(self):
        return self.exchange.safe_replace_images(self.a, self.b, 1, 2, 1, 2, self.logs.append)

    def test_disjoint_replacement_verifies_and_retains_originals(self):
        result = self.replace()
        self.assertEqual(3, len(result.files))
        self.assertEqual(self.a, result.folder)
        backup, = self.a.glob("_backup_before_replace_*")
        for n in ("1.bmp", "2.bmp"):
            self.assertEqual(self.before[n], (backup / n).read_bytes())
            self.assertEqual((self.b / n).read_bytes(), (self.a / n).read_bytes())
        self.assertEqual(self.before["3.bmp"], (self.a / "3.bmp").read_bytes())

    def test_overlapping_ranges_or_cross_pair_hard_links_fail_before_backup(self):
        with self.assertRaises(RuntimeError):
            self.exchange.safe_replace_images(self.a, self.a, 2, 3, 1, 2, self.logs.append)
        (self.b / "2.bmp").unlink()
        (self.b / "2.bmp").hardlink_to(self.a / "1.bmp")
        with self.assertRaises(RuntimeError):
            self.replace()
        self.assertEqual([], list(self.a.glob("_backup*")))
        self.assertEqual(self.before, self.snapshot(self.a))

    def test_disjoint_ranges_in_one_folder_still_work(self):
        self.exchange.safe_replace_images(self.a, self.a, 3, 3, 1, 1, self.logs.append)
        self.assertEqual(self.before["1.bmp"], (self.a / "3.bmp").read_bytes())

    def test_short_or_interrupted_backup_never_writes_to_originals(self):
        copy = self.exchange.shutil.copy2
        for fail in (True, False):
            with self.subTest(exception=fail):
                target = self.root / f"backup_{fail}"
                target.mkdir()
                for n, data in self.before.items():
                    (target / n).write_bytes(data)
                def interrupted(src, dst):
                    self.assertNotEqual(Path(dst).parent, target)
                    if Path(src).name == "2.bmp":
                        Path(dst).write_bytes(Path(src).read_bytes()[:8])
                        if fail:
                            raise OSError("short backup")
                        return
                    return copy(src, dst)
                with patch.object(self.exchange.shutil, "copy2", side_effect=interrupted):
                    with self.assertRaises(OSError if fail else RuntimeError):
                        self.exchange.safe_replace_images(target, self.b, 1, 2, 1, 2, self.logs.append)
                self.assertEqual(self.before, self.snapshot(target))
                backup, = target.glob("_backup*")
                self.assertEqual({"1.bmp": self.before["1.bmp"]}, self.snapshot(backup))
                self.assertFalse(any("자동복구" in line for line in self.logs))

    def test_late_copy_error_keeps_originals_live_while_staging(self):
        copy = self.exchange.shutil.copy2

        def interrupted(src, dst):
            if Path(src) == self.b / "2.bmp":
                self.assertEqual(self.before, self.snapshot(self.a))
                backup, = self.a.glob("_backup*")
                with self.assertRaisesRegex(RuntimeError, '교체·복구 백업'):
                    with reserve_folders('backup conflict', write=[backup]):
                        self.fail()
                with self.assertRaisesRegex(RuntimeError, '교체·복구'):
                    with reserve_folders('reader during staging', read=[self.a]):
                        self.fail()
                Path(dst).write_bytes(b"partial")
                raise OSError("interrupted")
            return copy(src, dst)

        with patch.object(self.exchange.shutil, "copy2", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.replace()
        self.assertEqual(self.before, self.snapshot(self.a))
        self.assertFalse(any("자동복구 완료" in line for line in self.logs))

    def test_changed_source_after_validation_is_not_published(self):
        def log(message):
            if "[5/6]" in message:
                Image.new("L", (6, 5), 222).save(self.b / "2.bmp")
        with self.assertRaisesRegex(RuntimeError, "검증"):
            self.exchange.safe_replace_images(self.a, self.b, 1, 2, 1, 2, log)
        self.assertEqual(self.before, self.snapshot(self.a))

    def test_rollback_preserves_concurrent_edits_with_same_size_and_timestamp(self):
        destination = self.a / "2.bmp"
        other = self.before["3.bmp"]

        def fail(*_):
            info = destination.stat()
            destination.write_bytes(other)
            os.utime(destination, ns=(info.st_atime_ns, info.st_mtime_ns))
            raise RuntimeError("another editor changed the image")

        with patch.object(self.exchange, "check_folder_format_consistency", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "자동 복구하지 못했습니다"):
                self.replace()
        self.assertEqual(destination.read_bytes(), other)
        self.assertEqual((self.a / "1.bmp").read_bytes(), self.before["1.bmp"])
        self.assertFalse(any("자동복구 완료" in line for line in self.logs))

        self.assertTrue((self.a / PENDING_STACK).is_file())
        with self.assertRaisesRegex(RuntimeError, "복구 기록"):
            with reserve_folders("reader awaiting recovery", read=[self.a]):
                self.fail()
        # Put the synthetic externally edited file back in its recorded state.
        info = destination.stat()
        destination.write_bytes((self.b / destination.name).read_bytes())
        os.utime(destination, ns=(info.st_atime_ns, info.st_mtime_ns))
        with reserve_folders("recover", write=[self.a], recover_stacks=True):
            recover_output(self.a)
        self.assertEqual(self.before, self.snapshot(self.a))

    def test_recovery_does_not_depend_on_or_rewrite_the_user_backup(self):
        def fail(*_):
            backup, = self.a.glob("_backup*")
            (backup / "2.bmp").write_bytes(b"bad")
            raise RuntimeError("final validation failed")
        with patch.object(self.exchange, "check_folder_format_consistency", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "final validation failed"):
                self.replace()
        backup, = self.a.glob("_backup*")
        self.assertEqual(b"bad", (backup / "2.bmp").read_bytes())
        self.assertEqual(self.before, self.snapshot(self.a))
        self.assertTrue(any("자동복구 완료" in line for line in self.logs))

    def test_reject_duplicate_names_and_directory_alias(self):
        with self.assertRaises(RuntimeError):
            OutputPlan([], [self.out / "Job.png", self.out / "JOB.PNG"])
        alias = self.root / "alias"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(self.a), str(alias))
        else:
            alias.symlink_to(self.a, target_is_directory=True)
        with self.assertRaises(RuntimeError):
            OutputPlan([self.a / "1.bmp"], [alias / "other.bmp"])
        with self.assertRaises(RuntimeError):
            OutputPlan([self.a / "1.bmp"], [alias / "1.bmp"], allow_same_directory=True)

    def test_link_created_during_staging_cannot_redirect_publication(self):
        path = self.out / "1.bmp"
        plan = OutputPlan([self.a / "1.bmp"], [path])
        def write(temp):
            temp.write_bytes(b"unpublished")
            path.hardlink_to(self.a / "1.bmp")
        with self.assertRaises(RuntimeError):
            plan.write(path, write)
        self.assertEqual(self.before["1.bmp"], path.read_bytes())
        self.assertTrue(path.samefile(self.a / "1.bmp"))

    def test_no_overwrite_is_atomic_even_when_another_writer_wins_the_race(self):
        path = self.out / "raced.png"
        with self.assertRaises(FileExistsError):
            atomic_write(path, lambda temp: temp.write_bytes(b"ours"), overwrite=False,
                         before_publish=lambda: path.write_bytes(b"theirs"))
        self.assertEqual(b"theirs", path.read_bytes())

    def run_overlay(self, folder, overwrite=True):
        params = self.overlay.Params([self.a, self.b], folder, "정렬 순서 기준", "grayscale max",
                                     "오류", 128, True, 0, 255, "순번 파일명", overwrite)
        self.overlay.run_overlay(params, Mock(), threading.Event())

    def test_overlay_checks_all_destinations_before_any_writes(self):
        with self.assertRaises(RuntimeError):
            self.run_overlay(self.a)
        (self.out / "3.bmp").hardlink_to(self.b / "1.bmp")
        with self.assertRaises(RuntimeError):
            self.run_overlay(self.out)
        self.assertFalse((self.out / "1.bmp").exists())
        self.assertEqual(self.before, self.snapshot(self.a))
        empty = SimpleNamespace(folders=[self.a, self.b], output_dir_var=Mock(get=lambda: "  "))
        with self.assertRaises(ValueError):
            self.overlay.App.parse_params(empty)

    def test_overlay_rejects_stale_layers_before_modifying_a_file(self):
        (self.out / '4.bmp').write_bytes(b'old')
        (self.out / '2.bmp').write_bytes(b'keep')
        before = self.snapshot(self.out)
        with self.assertRaisesRegex(RuntimeError, '이번 출력에 없는'):
            self.run_overlay(self.out)
        self.assertEqual(before, self.snapshot(self.out))

    def test_overlay_protects_all_editor_filenames_without_inspecting_them(self):
        for name in ('4.TiF', '4.tiff', '.old.png', '4.JPE'):
            with self.subTest(name=name):
                path = self.out / name
                path.write_bytes(b"not image data")
                with self.assertRaisesRegex(RuntimeError, '이번 출력에 없는'):
                    self.run_overlay(self.out)
                self.assertEqual([path], list(self.out.iterdir()))
                self.assertEqual(b"not image data", path.read_bytes())
                path.unlink()

    def test_handoff_excludes_unsupported_or_hidden_output_without_opening_it(self):
        from slice_file_safety import CompletedStack
        stack = CompletedStack.capture(self.a, [self.a/'1.bmp', self.a/'.hidden.png', self.a/'missing.tif'])
        self.assertEqual({'1.bmp'}, set(stack.files))
        self.assertEqual(2, stack.excluded)

    def test_overlay_preserves_existing_output_on_encoder_failure(self):
        path = self.out / "1.bmp"
        path.write_bytes(b"original")
        def fail(temp, **_):
            Path(temp).write_bytes(b"partial")
            raise OSError("encoder")
        with patch.object(Image.Image, "save", side_effect=fail):
            with self.assertRaisesRegex(OSError, "encoder"):
                self.run_overlay(self.out)
        self.assertEqual(b"original", path.read_bytes())
        self.run_overlay(self.out)
        with Image.open(path) as image:
            self.assertEqual(50, image.getpixel((0, 0)))

    def arrange_to(self, folder, *, inactive=None, hidden=False):
        ar = self.arrange
        source = ar.SourceSet("a", self.a, sorted(self.a.glob("*.bmp")))
        sources = {"a": source}
        placements = [ar.Placement("a", "a", "a")]
        if inactive is not None:
            sources["b"] = ar.SourceSet("b", inactive.parent, [inactive])
            if hidden:
                placements.append(ar.Placement("b", "b", "b", visible=False))
        app = ar.SliceLayoutApp.__new__(ar.SliceLayoutApp)
        app.export_cancel, app.export_queue = threading.Event(), queue.Queue()
        app._export_worker((6, 5), (400, 400), sources, placements, folder, "max", "max")
        return app.export_queue.queue[-1][0]

    def test_arrange_protects_hidden_and_unplaced_originals_and_their_aliases(self):
        original = self.b / "1.png"
        Image.new("L", (6, 5), 207).save(original)
        before = original.read_bytes()
        alias = self.out / "3.png"
        alias.hardlink_to(original)
        for hidden in (True, False):
            for folder in (self.b, self.out):
                with self.subTest(hidden=hidden, folder=folder):
                    self.assertEqual("error", self.arrange_to(folder, inactive=original, hidden=hidden))
                    self.assertEqual(before, original.read_bytes())
                    self.assertTrue(alias.samefile(original))
                    self.assertFalse((folder / "2.png").exists())

    def test_arrange_ignores_missing_inactive_images_in_other_folders(self):
        for missing in (self.b / "removed.png", self.root / "gone" / "1.png"):
            with self.subTest(missing=missing):
                self.assertEqual("finished", self.arrange_to(self.out, inactive=missing, hidden=True))
                with Image.open(self.out / "1.png") as image:
                    self.assertEqual(10, image.getpixel((0, 0)))

    def test_arrange_preflights_all_outputs_including_hard_links(self):
        self.assertEqual("error", self.arrange_to(self.a))
        (self.out / "3.png").hardlink_to(self.a / "1.bmp")
        self.assertEqual("error", self.arrange_to(self.out))
        self.assertFalse((self.out / "1.png").exists())
        self.assertEqual(self.before, self.snapshot(self.a))

    def test_arrange_preserves_previous_images_on_encoder_error(self):
        path = self.out / "1.png"
        path.write_bytes(b"old")
        def fail(image, temp, dpi):
            self.assertEqual(".png", temp.suffix)
            temp.write_bytes(b"partial")
            raise OSError("encoder")
        with patch.object(self.arrange, "save_merged_image", side_effect=fail):
            self.assertEqual("error", self.arrange_to(self.out))
        self.assertEqual(b"old", path.read_bytes())
        self.assertEqual("finished", self.arrange_to(self.out))
        with Image.open(path) as image:
            self.assertEqual("PNG", image.format)
            self.assertEqual(10, image.getpixel((0, 0)))
