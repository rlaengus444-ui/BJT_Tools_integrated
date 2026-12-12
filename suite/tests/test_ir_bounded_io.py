"""Offline byte-for-byte checks for the IR input and job-proof paths."""
from contextlib import contextmanager
from datetime import datetime
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ir_feedback import csv_source, slice_data
from ir_feedback.adapter_contracts import MachineWindow
from ir_feedback.bounded_io import read_bounded
from test_ir_long_job import HEADER, START, append, layer, row
from test_ir_native_m2 import IR, powershell, ps_literal


class FileReadTests(unittest.TestCase):
    def test_read_limit_plus_one_eof_and_fragmented_returns(self):
        limit = 2 * 65536
        for length in (0, 1, 65535, 65536, 65537, limit - 1, limit, limit + 1, limit + 25):
            raw = (bytes(range(256)) * 513)[:length]
            for expected in (None, length):
                with self.subTest(length=length, expected=expected):
                    stream = io.BytesIO(raw)
                    def read(n):
                        self.assertGreater(n, 0)
                        self.assertLessEqual(n, 65536)
                        return stream.read(min(n, 3333))
                    result = read_bounded(SimpleNamespace(read=read), limit, expected_size=expected)
                    self.assertEqual(raw[:limit+1], result)
                    self.assertEqual(len(result), stream.tell())

    def test_plain_image_matches_original_and_zip_at_size_limit(self):
        from PIL import Image
        config = slice_data.SliceConfig(radius_mm=1.0)
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "layer001.bmp"
            archive = Path(temp) / "layers.zip"
            Image.frombytes("L", (256, 512), bytes(range(256)) * 512).save(image)
            data = image.read_bytes()
            self.assertGreater(len(data), 2 * 65536)
            with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as output:
                output.writestr(image.name, data)
            with patch.object(slice_data, "MAX_IMAGE_BYTES", len(data)):
                with patch.object(slice_data, "read_bounded", lambda stream, n: stream.read(n+1)):
                    original = slice_data.analyze([image], config)
                self.assertEqual(original, slice_data.analyze([image], config))
                with patch.object(slice_data, "read_bounded", side_effect=AssertionError("unexpected plain read")):
                    self.assertEqual(original, slice_data.analyze([archive], config))
                self.assertEqual(hashlib.sha256(data).hexdigest(), original.records[0].sha256)
            with patch.object(slice_data, "MAX_IMAGE_BYTES", len(data)-1):
                for path in (image, archive):
                    with self.assertRaisesRegex(ValueError, "256 MiB"):
                        slice_data.analyze([path], config)


class CsvReadTests(unittest.TestCase):
    def fixture(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        target = MachineWindow("M2", 1, 2, "fixture", str(root / "operator.exe"))
        self.log = root / "Logs" / "fixture_M2.log"
        self.csv = root / "20261027_060143_1024-layer" / "LayerDatasheet_20261027_060143.csv"
        self.log.parent.mkdir()
        self.csv.parent.mkdir()
        self.log.write_bytes(START + layer(0))
        self.csv.write_bytes(HEADER + row(0) * 1024)
        self.assertGreater(self.csv.stat().st_size, 65536)
        self.reader = csv_source.MonitoringCsvReader(
            target, roots=[root], clock=lambda: datetime(2026, 10, 27, 6, 3).timestamp())

    def test_hash_reuse_is_limited_to_one_checked_read_and_identical_length(self):
        self.fixture()
        raw, log = self.csv.read_bytes(), self.log.read_bytes()
        self.reader.MAX_FILE_BYTES = len(raw)
        with patch.object(csv_source, "read_bounded", lambda stream, n, **kw: stream.read(n+1)):
            original = self.reader.read()
        self.assertIsNotNone(original.token)
        sha = hashlib.sha256
        for _ in range(2):
            with patch.object(csv_source.hashlib, "sha256", wraps=sha) as calls:
                result = self.reader.read()
            self.assertEqual(original, result)
            hashed = [bytes(call.args[0]) for call in calls.call_args_list if call.args]
            self.assertEqual(1, hashed.count(raw))
            self.assertEqual(1, hashed.count(log))
        append(self.csv, b"x")
        with self.assertRaisesRegex(csv_source.CsvSourceError, "32 MiB"):
            self.reader.read()

    def test_append_retries_but_in_place_rewrite_and_replacement_cannot_publish(self):
        original = csv_source.shared_binary
        for mutation in ("append", "rewrite", "replace"):
            with self.subTest(mutation=mutation):
                self.fixture()
                self.reader.read()
                append(self.log, layer(1))
                if mutation != "append":
                    append(self.csv, row(1))
                seeks, calls = [], []

                @contextmanager
                def observed(path):
                    with original(path) as stream:
                        if not path.samefile(self.csv):
                            yield stream
                            return
                        def seek(offset):
                            seeks.append(offset)
                            return stream.seek(offset)
                        def read(size):
                            block = stream.read(size)
                            calls.append(size)
                            if len(calls) == 1:
                                if mutation == "append":
                                    append(path, row(1))
                                elif mutation == "rewrite":
                                    old = path.stat()
                                    with path.open("r+b") as editor:
                                        editor.seek(len(HEADER) + len(row(0)) - 4)
                                        editor.write(b"44")
                                    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
                                else:
                                    rotated = path.rename(path.with_suffix(".bak"))
                                    path.write_bytes(rotated.read_bytes())
                            return block
                        yield SimpleNamespace(fileno=stream.fileno, seek=seek, read=read)

                with patch.object(csv_source, "shared_binary", observed):
                    result = self.reader.read()
                self.assertLessEqual(max(calls), 65536)
                self.assertEqual([0] * (4 if mutation == "append" else 2), seeks)
                if mutation == "append":
                    self.assertTrue(result.is_new)
                    self.assertEqual(hashlib.sha256(self.csv.read_bytes()).hexdigest(), result.token["sha256"])
                else:
                    self.assertFalse(result.is_new)
                    self.assertIsNone(result.token)
                    self.assertEqual(0, self.reader.latest.layer_index)


@unittest.skipUnless(os.name == "nt", "Windows PowerShell byte comparison")
class JobProofTests(unittest.TestCase):
    def test_binary_prefix_including_nul_boundary_tail_and_short_input(self):
        script = f"$helper = {ps_literal(IR / 'native_helper.ps1')}\n" + r"""
$ErrorActionPreference = 'Stop'
$tokens = $null; $errors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile($helper,[ref]$tokens,[ref]$errors)
if ($errors.Count) { throw ($errors | Out-String) }
$fn = $ast.EndBlock.Statements | Where-Object { $_.Name -eq 'SameJobPrefix' }
. ([scriptblock]::Create($fn.Extent.Text))
[byte[]]$all = 0..255
$roundtrip = [Text.Encoding]::GetEncoding(28591).GetString($all)
for ($i = 0; $i -lt 256; $i++) { if ([int]$roundtrip[$i] -ne $i) { throw $i } }
foreach ($n in 1,32767,32768,32769,65536,8388608) {
    $first = New-Object byte[] $n
    [Random]::new(717).NextBytes($first)
    [Array]::Copy($all, $first, [Math]::Min(256,$n))
    $longer = New-Object byte[] ($n+1)
    [Array]::Copy($first, $longer, $n)
    $longer[$n] = 255
    if (-not (SameJobPrefix $first $first)) { throw "equal $n" }
    if (-not (SameJobPrefix $first $longer)) { throw "append $n" }
    if (SameJobPrefix $longer $first) { throw "short $n" }
    foreach ($position in @(0,32767,32768,($n-1))) {
        if ($position -ge $n) { continue }
        $longer[$position] = $first[$position] -bxor 255
        if (SameJobPrefix $first $longer) { throw "mismatch $position of $n" }
        $longer[$position] = $first[$position]
    }
}
'passed'
"""
        result = powershell(script)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertIn("passed", result.stdout)
