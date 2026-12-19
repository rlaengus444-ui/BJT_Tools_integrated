"""Offline job recovery and partial CSV writes through the shared IR reader."""
from contextlib import contextmanager
from datetime import datetime
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ir_feedback import csv_source
from ir_feedback.adapter_contracts import MachineWindow, UiAdapter
from ir_feedback.csv_source import JobLog, JobLogReadUnavailable, MonitoringCsvReader
from ir_feedback.excel_workbook import WorkbookSpec
from ir_feedback.session import SessionOptions, run_ui_session
from ir_feedback.windows_ui_adapter import WindowsUiAdapter


START = "2026-10-27오전060139...[BJT - AUTO]: AutoPrint started!\r\n".encode()
IDLE = b"2026-10-27 AM061959...[BJT - AUTO]: AutoPrint finished!\r\n"
NOISE = b"unrelated message\r\n" * 20


def layer(index):
    return f"2026-10-27 AM060143...[BJT - AUTO]: Layer: {index} -> Current Z = 1.23\r\n".encode()


def append(path, data):
    with path.open("ab") as stream:
        stream.write(data)


class JobRecoveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "Logs" / "fixture_M2.log"
        self.path.parent.mkdir()
        self.target = MachineWindow("M2", 1, 2, "fixture", str(self.root / "operator.exe"))

    def reader(self, window=192):
        reader = JobLog(self.target)
        reader.MAX_INITIAL_BYTES = window
        reader.RECOVERY_CHUNK_BYTES = 21
        return reader

    def test_real_eight_mib_boundary_restores_hot_context_and_native_proof(self):
        self.path.write_bytes(START + layer(90))
        hot = JobLog(self.target)
        hot.read()
        for _ in range(8):
            append(self.path, (b"x" * 8191 + b"\n") * 128)
            hot.read()
        append(self.path, layer(425))
        context = hot.read()
        cold = JobLog(self.target)
        self.assertEqual(context, cold.read())
        proof = cold.proof(context)
        self.assertEqual(hot.proof(context), proof)
        self.assertEqual(8388608, proof["offset"] - proof["start"])
        self.assertEqual(hashlib.sha256(self.path.read_bytes()[proof["start"]:]).hexdigest(), proof["sha256"])
        with patch.object(cold, "_recover", side_effect=AssertionError("hot read rescanned history")):
            append(self.path, layer(426))
            self.assertEqual(426, cold.read().current_layer)

    def test_split_utf8_timestamp_marker_first_layer_and_repeated_same_second_start(self):
        prefix = START + layer(2) + IDLE + "한글 이전 실행\r\n".encode()
        run = START + layer(212) + NOISE + layer(424)
        self.path.write_bytes(prefix + run)
        expected = JobLog(self.target).read()
        for cut in (1, 11, START.index(b"AutoPrint") + 4, len(START), len(START) + 9, len(run) - 100):
            with self.subTest(cut=cut):
                actual = self.reader(len(run) - cut).read()
                self.assertEqual(expected, actual)
                self.assertEqual((len(prefix), 212, 424), (actual.auto_position, actual.first_layer, actual.current_layer))

    def test_invalid_newer_start_or_no_first_layer_does_not_revive_older_job(self):
        old = START + layer(10) + NOISE
        bad = START.replace(b"2026-10-27", b"bad-stamp!")
        for later in (bad + layer(11), bad + NOISE + layer(11), START + NOISE, START + layer(11)[10:] + NOISE):
            with self.subTest(later=later[:60]):
                self.path.write_bytes(old + later)
                reader = self.reader()
                with self.assertRaises(JobLogReadUnavailable) as caught:
                    reader.read()
                self.assertEqual("missing job anchor", caught.exception.reason)
                self.assertIsNone(reader.context.run_key)
                self.assertIsNone(reader.proof(reader.context))

    def test_terminal_messages_in_prefix_or_tail_remain_idle(self):
        for terminal in (b"AutoPrint finished!", b"AutoPrint cancelled.", b"Stopping printing as requested."):
            for suffix in (b"", NOISE):
                with self.subTest(terminal=terminal, old=bool(suffix)):
                    self.path.write_bytes(START + layer(3) + NOISE + IDLE.replace(b"AutoPrint finished!", terminal) + suffix)
                    reader = self.reader()
                    result = reader.read()
                    self.assertEqual("IDLE", result.state)
                    self.assertIsNone(reader.proof(result))

    def test_append_during_long_replay_catches_up_without_rescanning_or_publishing_stale_layer(self):
        self.path.write_bytes(START + layer(20) + NOISE)
        reader = self.reader()
        recover = reader._recover

        def concurrent_append(*args):
            result = recover(*args)
            append(self.path, layer(21))
            return result

        with patch.object(reader, "_recover", side_effect=concurrent_append) as replay:
            self.assertEqual(21, reader.read().current_layer)
            replay.assert_called_once()
        self.assertEqual(self.path.stat().st_size, reader.offset)

    def test_staged_old_prefix_rewrite_with_restored_timestamp_is_rejected(self):
        self.path.write_bytes(START + layer(20) + NOISE + layer(21)[:-1])
        reader = self.reader()
        with self.assertRaises(JobLogReadUnavailable) as caught:
            reader.read()
        self.assertEqual("incomplete tail", caught.exception.reason)
        self.assertIsNone(reader.context.run_key)
        before = self.path.stat()
        self.path.write_bytes(START.replace(b"2026", b"xxxx") + layer(20) + NOISE + layer(21))
        os.utime(self.path, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaises(JobLogReadUnavailable):
            reader.read()
        self.assertIsNone(reader.context.run_key)
        append(self.path, START + layer(32))
        self.assertEqual(32, reader.read().first_layer)

    def test_rotation_or_same_size_rewrite_during_replay_is_rechecked_before_publish(self):
        for rotate in (False, True):
            with self.subTest(rotate=rotate):
                original = START + layer(20) + NOISE + layer(23)
                self.path.write_bytes(original)
                reader = self.reader()
                recover = reader._recover
                changed = False

                def mutate(*args):
                    nonlocal changed
                    result = recover(*args)
                    if changed:
                        return result
                    changed = True
                    before = self.path.stat()
                    path = self.path.with_suffix(".tmp") if rotate else self.path
                    path.write_bytes(original.replace(layer(20), layer(22)))
                    if rotate:
                        os.replace(path, self.path)
                    os.utime(self.path, ns=(before.st_atime_ns, before.st_mtime_ns))
                    return result

                with patch.object(reader, "_recover", side_effect=mutate):
                    result = reader.read()
                self.assertEqual((22, 23), (result.first_layer, result.current_layer))

    def test_short_and_recently_started_jobs_do_not_scan_older_bytes(self):
        for prefix in (b"", NOISE):
            self.path.write_bytes(prefix + START + layer(11))
            reader = self.reader()
            with patch.object(reader, "_recover", side_effect=AssertionError("unnecessary fallback")):
                self.assertEqual(11, reader.read().current_layer)


HEADER = (",".join(MonitoringCsvReader.REQUIRED) + "\r\n").encode()
FINISH = "2026-10-27 06:02:40"


def row(index, temperature=43, finish=FINISH):
    return f"{index + 1},2026-10-27 06:01:43,2026-10-27 06:02:12,{finish},{temperature}\r\n".encode()


class CsvContinuityTests(unittest.TestCase):
    def fixture(self, machine="M2"):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.target = MachineWindow(machine, 1, 2, "fixture", str(root / "operator.exe"))
        self.log = root / "Logs" / f"fixture_{machine}.log"
        self.log.parent.mkdir()
        self.log.write_bytes(START + layer(0))
        self.csv = root / "20261027_060143_1024-layer" / "LayerDatasheet_20261027_060143.csv"
        self.csv.parent.mkdir()
        self.csv.write_bytes(HEADER + row(0))
        self.clock = lambda: datetime(2026, 10, 27, 6, 3).timestamp()
        self.reader = MonitoringCsvReader(self.target, roots=[root], clock=self.clock)

    def test_withheld_measurement_published_once_only_when_fully_verified(self):
        self.fixture()
        self.assertFalse(self.reader.read().is_new)
        append(self.log, layer(1))
        duplicate = row(1)
        append(self.csv, row(1) + duplicate[:-4])
        for _ in range(2):
            partial = self.reader.read()
            self.assertFalse(partial.is_new)
            self.assertIsNone(partial.token)
            self.assertIsNone(partial.pending_history_key)
        append(self.csv, duplicate[-4:])
        complete = self.reader.read()
        self.assertTrue(complete.is_new)
        self.assertEqual(partial.sample, complete.sample)
        self.assertEqual(hashlib.sha256(self.csv.read_bytes()).hexdigest(), complete.token["sha256"])
        self.assertEqual(str(self.csv.stat().st_ino), complete.token["st_ino"])
        self.assertEqual(str(self.csv.stat().st_dev), complete.token["st_dev"])
        self.assertFalse(self.reader.read().is_new)

    def test_withheld_row_does_not_survive_change_of_evidence_or_invalid_temperature(self):
        for change in ("rewrite", "stop", "future", "advanced", "disabled", "zero", "unavailable", "baseline"):
            with self.subTest(change=change):
                self.fixture()
                if change != "baseline":
                    self.reader.read()
                append(self.log, layer(1))
                fresh = row(1, finish="2026-10-27 06:04:00") if change == "future" else row(1)
                tail = row(2, -1) if change == "disabled" else row(2, 0) if change == "zero" else fresh
                append(self.csv, fresh + tail[:-4])
                self.assertIsNone(self.reader.read().token)
                if change == "rewrite":
                    self.csv.write_bytes(self.csv.read_bytes().replace(b",43\r\n", b",44\r\n", 1))
                elif change == "stop":
                    append(self.log, IDLE)
                elif change == "advanced":
                    append(self.log, layer(3))
                elif change == "future":
                    self.reader.clock = lambda: datetime(2026, 10, 27, 6, 5).timestamp()
                elif change == "unavailable":
                    with patch.object(self.reader.log, "read", side_effect=JobLogReadUnavailable("unstable log")):
                        with self.assertRaises(JobLogReadUnavailable):
                            self.reader.read()
                append(self.csv, tail[-4:])
                self.assertFalse(self.reader.read().is_new)

    def test_stable_partial_only_preserves_byte_identical_last_tokened_row(self):
        self.fixture()
        self.reader.read()
        append(self.log, layer(1))
        append(self.csv, row(1))
        fresh = self.reader.read()
        self.assertFalse(self.reader.read().is_new)
        append(self.csv, row(2)[:13])
        for _ in range(2):
            partial = self.reader.read()
            self.assertIsNone(partial.token)
            self.assertEqual(fresh.sample.key, partial.pending_history_key)
            self.assertFalse(partial.is_new)
        before = self.csv.stat()
        self.csv.write_bytes(self.csv.read_bytes().replace(b",43\r\n", b",44\r\n", 1))
        os.utime(self.csv, ns=(before.st_atime_ns, before.st_mtime_ns))
        changed = self.reader.read()
        self.assertIsNone(changed.pending_history_key)
        self.assertIsNone(changed.token)
        self.assertFalse(changed.is_new)

    def test_same_key_changed_finish_must_not_rebind_idle_history_to_a_different_row(self):
        self.fixture()
        self.reader.read()
        append(self.log, layer(1))
        append(self.csv, row(1))
        first = self.reader.read()
        append(self.csv, row(1, finish="2026-10-27 06:02:41"))
        changed = self.reader.read()
        self.assertEqual(first.sample.key, changed.sample.key)
        self.assertNotEqual(first.sample, changed.sample)
        append(self.csv, row(2)[:13])
        self.assertIsNone(self.reader.read().pending_history_key)

    def test_growth_during_double_read_retries_once_with_complete_bytes(self):
        self.fixture()
        self.reader.read()
        append(self.log, layer(1))
        original = csv_source.shared_binary
        reads = []

        @contextmanager
        def grow(path):
            with original(path) as stream:
                if not path.samefile(self.csv):
                    yield stream
                    return

                def read(size):
                    data = stream.read(size)
                    reads.append(len(data))
                    if len(reads) == 1:
                        append(path, row(1))
                    return data

                yield SimpleNamespace(fileno=stream.fileno, seek=stream.seek, read=read)

        with patch.object(csv_source, "shared_binary", grow):
            result = self.reader.read()
        self.assertEqual(4, len(reads))
        self.assertEqual(1, result.sample.layer_index)
        self.assertTrue(result.is_new)
        self.assertEqual(hashlib.sha256(self.csv.read_bytes()).hexdigest(), result.token["sha256"])

    def test_idle_excel_history_survives_a_partial_append_without_extra_calculation_or_save(self):
        for machine in ("M1", "M2", "S3"):
            with self.subTest(machine=machine):
                self.fixture(machine)
                raw = WindowsUiAdapter(runner=Mock(side_effect=AssertionError("unexpected native call")))
                raw._target, raw._csv = self.target, self.reader
                raw._mode, raw._control_baseline = "control", {}
                raw.MINIMUM_POLL_SECONDS = 0
                raw.read_native_state = Mock(return_value="AUTO")
                raw._poll_save_completion = Mock(return_value=False)
                adapter = Mock(spec=UiAdapter)
                adapter.read_snapshot.side_effect = raw.read_snapshot
                group = Mock(state="ready")
                group.describe.return_value = {"state": "ready"}
                events, frames, resets = [], [], []
                group.poll.side_effect = lambda: events.pop(0) if events else None
                stop = threading.Event()

                def submit(ticket, number, *_):
                    result = SimpleNamespace(power_percent=50 if number == 2 else 51, reason="fixture")
                    events.append(dict(kind="result", ticket=ticket, results={1: result}))
                    return True

                group.submit.side_effect = submit

                def emit(kind, payload):
                    if kind == "history_reset":
                        resets.append(payload)
                    if kind != "snapshot":
                        return
                    frames.append(payload["snapshot"])
                    if len(frames) == 1:
                        append(self.log, layer(1))
                        append(self.csv, row(1))
                    elif len(frames) == 2:
                        append(self.log, layer(2))
                        append(self.csv, row(2)[:-3])
                    elif len(frames) == 3:
                        append(self.csv, row(2)[-3:])
                    else:
                        stop.set()

                spec = WorkbookSpec("fixture.xlsx", "Sheet1", "A13", "B13", "C13", "D1")
                timing = SimpleNamespace(time=self.clock, monotonic=time.monotonic)
                with patch("ir_feedback.windows_ui_adapter.time", timing), patch(
                        "ir_feedback.windows_ui_adapter.sequence_persistence.capture", return_value=SimpleNamespace(power=50)):
                    run_ui_session(SessionOptions(self.target, mode="control", workbook_spec=spec), stop,
                                   emit, lambda: adapter, workbook_group_factory=lambda *a, **kw: group)
                self.assertEqual([2, 3], [call.args[1] for call in group.submit.call_args_list])
                self.assertEqual([], resets)
                group.reset.assert_not_called()
                self.assertEqual(frames[1].observation_key, frames[2].pending_history_key)
                self.assertIsNone(frames[2].observation_key)
                self.assertFalse(frames[2].observation_fresh)
                self.assertFalse(frames[2].observation_is_new)
                adapter.apply_ir_power.assert_called_once_with(1, 51, frames[3].observation_key, stop)


if __name__ == "__main__":
    unittest.main()
