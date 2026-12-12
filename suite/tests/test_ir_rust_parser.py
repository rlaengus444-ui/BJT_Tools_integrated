"""Synthetic IR parser parity checks. No host controllers, UI or equipment."""
from datetime import datetime
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE))
from ir_feedback import csv_source as source

rust = source.rust_parser
START = "2026-10-27오전060139...[BJT - AUTO]: AutoPrint started!\r\n".encode()
LAYER = b"2026-10-27 AM060143...[BJT - AUTO]: Layer: 0 -> Current Z = 1.23\r\n"


class OptionalParserTests(unittest.TestCase):
    def test_missing_library_symbol_or_wrong_abi_keeps_original_parser(self):
        wrong = Mock()
        wrong.bjt_ir_abi_version.return_value = 2
        for library in (OSError("absent"), object(), wrong):
            with self.subTest(library=library), patch.object(rust.ctypes, "CDLL") as load, \
                    patch.object(rust.Path, "is_file", return_value=True):
                if isinstance(library, OSError):
                    load.side_effect = library
                else:
                    load.return_value = library
                rust.backend.cache_clear()
                try:
                    self.assertIsNone(rust.backend())
                    self.assertEqual(source.record_time("10/27/2026 06:01:43"), datetime(2026, 10, 27, 6, 1, 43))
                    self.assertEqual(list(source._row_ends(b'x\n"a\nb"\n', 65536)), [1, 7])
                    self.assertEqual(list(source._auto_lines(b"x\nAUTO\npending")), [(2, b"AUTO")])
                    load.assert_called_once()
                finally:
                    rust.backend.cache_clear()

    def test_declined_native_results_are_not_empty_files(self):
        backend = Mock()
        backend.record_time.return_value = backend.csv_ends.return_value = backend.log_spans.return_value = None
        with patch.object(rust, "backend", return_value=backend):
            self.assertEqual(source.record_time("  2024-2-3 4:5:6  "), datetime(2024, 2, 3, 4, 5, 6))
            self.assertEqual(list(source._row_ends(b"x\n", 65536)), [1])
            self.assertEqual(list(source._auto_lines(b"q\nAUTO\n")), [(2, b"AUTO")])
            with self.assertRaises(source.CsvSourceError):
                list(source._row_ends(b"1234\n", 3))
            backend.csv_ends.assert_called_once()


class IRRustParserTests(unittest.TestCase):
    def setUp(self):
        self.parser = rust.backend()
        if self.parser is None:
            self.skipTest("optional Rust IR parser is absent")

    def test_fixed_and_legacy_dates_calendar_edges_and_unset(self):
        dates = [
            "0001-01-01 00:00:00", "01/01/0001 00:00:00.000000", "1999-12-31 23:59:59",
            "12/31/9999 23:59:59", "02/29/2000 00:00:00", "2024-02-29 02:03:04",
            "2026-10-27 06:01:43", "2001-02-29 23:59:59", "02/29/2100 00:00:00",
            "10/27/2026 29:00:00", "13/27/2026 00:00:00", "2026-12-31 23:59:60",
            "2026-10-27 00:61:00", "2026-10-27 11:11:11.0000000", "2026-11-01T02:03:04",
            "2024-2-3 4:5:6", "2/3/2024\t04:05:06", "\u3000 02/03/2024 04:05:06 ",
            "２０２４-02-03 04:05:06", "2024-02-03 04:05:0\x00", "x", "", " ",
        ]
        for length in range(1, 7):
            for date in ("02/29/2024 23:59:58", "2024-02-29 23:59:58"):
                value = date + "." + "012345"[:length]
                dates.append(value)
                self.assertEqual(self.parser.record_time(value).microsecond, int("012345"[:length].ljust(6, "0")))
        def parse():
            return [(source.record_time(t), source.unset_record_time(t)) for t in dates]
        with patch.object(rust, "backend", return_value=None):
            expected = parse()
        self.assertEqual(parse(), expected)
        self.assertIsNone(self.parser.record_time("2024-2-3 4:5:6"))
        self.assertIsNone(self.parser.record_time("2023-02-29 01:02:03"))

    def test_binary_log_positions_pending_boundaries_and_context(self):
        before = "한글 로그".encode() + b"\x00\xff\n"
        data = before + START + LAYER + b"\nAUTO AutoPrint finished!\nAUTO incomplete"
        result = self.parser.log_spans(data)
        self.assertEqual(list(result)[:2], [len(before), len(before) + len(START) - 1])
        self.assertEqual(len(result), 6)
        def parse():
            outputs = []
            for cut in range(len(data) + 1):
                first, pending = source.JobLog._parse("file", (1, 2), 3, source.JobContext(), b"", 77, data[:cut])
                outputs.append(source.JobLog._parse("file", (1, 2), 3, first, pending, 77 + cut, data[cut:]))
            return outputs
        with patch.object(rust, "backend", return_value=None):
            expected = parse()
        self.assertEqual(parse(), expected)
        context, pending = expected[-1]
        self.assertEqual((context.auto_position, context.state, pending), (77 + len(before), "IDLE", b"AUTO incomplete"))

    def test_lengths_non_auto_overflow_partial_and_dense_boundaries(self):
        for tail in (b"", b"\n"):
            data = START + b"x" * 65537 + tail
            self.assertIsNone(self.parser.log_spans(data))
            with self.assertRaises(source.CsvSourceError):
                list(source._auto_lines(data))
        self.assertEqual(list(self.parser.log_spans(b"x" * 65536)), [])
        self.assertEqual(list(self.parser.csv_ends(b"x" * 65536 + b"\n")), [65536])
        self.assertEqual(list(self.parser.csv_ends(b"x" * 65537)), [])
        self.assertIsNone(self.parser.csv_ends(b"x" * 65538))
        # Includes the upper bound case; no unbounded native result list.
        self.assertIsNone(self.parser.csv_ends(b"\n" * rust.MAX_BYTES))
        self.assertEqual(list(source._row_ends(b"\n" * 1024, 65536)), list(range(1024)))
        self.assertIsNone(self.parser.csv_ends(bytearray(b"x\n")))
        with patch.object(rust, "MAX_BYTES", 1):
            self.assertIsNone(self.parser.csv_ends(b"x\n"))

    def test_embedded_quotes_nuls_utf8_and_unfinished_csv(self):
        randomizer = random.Random(8827)
        for _ in range(60):
            rows = [b'123,"abc\n' + bytes(randomizer.choices(b'AB"\x00', k=25)) + b'"\r\n' for _ in range(40)]
            data = b"\xef\xbb\xbf" + "한글".encode() + b"\r\n" + b"".join(rows) + b'"tail\n'
            with patch.object(rust, "backend", return_value=None):
                expected = list(source._row_ends(data, 65536))
            self.assertEqual(list(self.parser.csv_ends(data)), expected)

    def test_later_bad_record_never_preempts_disabled_thermometer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "Logs").mkdir()
            (root / "Logs/synthetic_M2.log").write_bytes(START + LAYER)
            directory = root / "20261027_060143_2-layer"
            directory.mkdir()
            csv = directory / "LayerDatasheet_20261027_060143.csv"
            csv.write_bytes((",".join(source.MonitoringCsvReader.REQUIRED) + "\n").encode()
                            + b"1,10/27/2026 06:01:43,,10/27/2026 06:01:59,-1\n"
                            + b"x" * 65537 + b"\n")
            target = source.MachineWindow("M2", 1, 2, "fixture", str(root / "fixture.exe"))
            def read():
                reader = source.MonitoringCsvReader(target, roots=[root], clock=lambda: 1800000000)
                snapshot = reader.read()
                self.assertFalse(snapshot.sample.measurement_valid)
                self.assertIsNone(snapshot.token)
                with self.assertRaisesRegex(source.CsvSourceError, "64 KiB"):
                    reader.read()
                return snapshot
            with patch.object(rust, "backend", return_value=None):
                expected = read()
            self.assertEqual(read(), expected)

    def test_production_probe_requires_the_actual_dll_and_nonempty_calls(self):
        with patch.object(sys, "path", [str(SUITE / "배포_빌드"), *sys.path]):
            import frozen_rust_probe as probe
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(RuntimeError, "verified native DLL"):
                probe.exercise_ir(root / "another.dll", root)
            proof = probe.exercise_ir(self.parser.path, root / "valid")
            self.assertTrue(proof["parity"])
            self.assertEqual(proof["calls"], {"record_time": 768, "csv_ends": 1, "log_spans": 1})
            with patch.object(self.parser, "log_spans", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "all three"):
                    probe.exercise_ir(self.parser.path, root / "fallback")


if __name__ == "__main__":
    unittest.main()
