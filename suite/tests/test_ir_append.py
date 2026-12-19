"""Exercise the production CSV and job proofs on isolated files, without loading the UI bridge."""

import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


HELPER = Path(__file__).resolve().parents[1] / "ir_feedback" / "native_helper.ps1"
EPOCH = 621355968000000000
MACHINES = ("M1", "M2", "S3")
SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Text.Encoding]::UTF8
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$batch = ConvertFrom-Json -InputObject ([Console]::In.ReadToEnd())
$machineCaptions = @('M1','M2','S3')
$tokens = $null; $errors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile($batch.helper, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw ($errors | Out-String) }
foreach ($definition in $ast.EndBlock.Statements) {
    if ($definition -is [Management.Automation.Language.FunctionDefinitionAst]) {
        . ([scriptblock]::Create($definition.Extent.Text))
    }
}

# Inject races at exact read boundaries. The original functions perform all reads.
$originalHash = $function:CsvContentHash
function CsvContentHash([string]$path, [long]$expectedSize, [switch]$AfterIrEdit, $prefix = $null) {
    if ($null -eq $prefix) {
        $script:strict++
        if ($case -eq 'on-open' -and $script:strict -eq 1) { [IO.File]::AppendAllText($path, '9,') }
    } else {
        $script:prefixes++
        if ($script:prefixes -eq 2) {
            switch ($case) {
                'more' { [IO.File]::AppendAllText($path, '10,') }
                'rewrite-between' { [IO.File]::WriteAllText($path, [IO.File]::ReadAllText($path).Replace('8,54','8,64')) }
                'replace-between' {
                    [IO.File]::Copy($path, "$path.tmp")
                    [IO.File]::Replace("$path.tmp", $path, "$path.old")
                }
                'shrink-between' { [IO.File]::WriteAllBytes($path, $initial) }
            }
        }
    }
    $digest = & $originalHash @PSBoundParameters
    if ($case -eq 'after-hash' -and $script:strict -eq 1 -and $null -eq $prefix) {
        [IO.File]::AppendAllText($path, '9,')
    }
    return $digest
}
$originalSelect = $function:SelectJobProofLog
function SelectJobProofLog([string]$directory, [string]$machine) {
    $script:selections++
    if ($case -eq 'log-replace-between' -and $script:selections -eq 2) {
        [IO.File]::Copy($log, "$log.tmp")
        [IO.File]::Replace("$log.tmp", $log, "$log.old")
    }
    & $originalSelect $directory $machine
}

foreach ($request in $batch.cases) {
    $token = $request.token
    $path = $token.path
    $log = $token.job.path
    $observation = @{row_index=7}
    $initial = [IO.File]::ReadAllBytes($path)
    $case = 'baseline'
    $script:strict = $script:prefixes = $script:selections = 0
    AssertCsvFile $token $observation
    if ($script:strict -ne 2 -or $script:prefixes -ne 0 -or $script:selections -ne 2) { throw 'Unexpected preflight.' }
    $script:strict = $script:prefixes = $script:selections = 0
    $case = $request.case
    switch ($case) {
        'unchanged' { $token.st_ino = $null; $token.job = $null }
        'on-open' {}
        'after-hash' {}
        'touch' { [IO.File]::SetLastWriteTimeUtc($path, [DateTime]::UtcNow.AddSeconds(-5)) }
        'future' { [IO.File]::SetLastWriteTimeUtc($path, [DateTime]::UtcNow.AddSeconds(60)) }
        'missing' { [IO.File]::Move($path, "$path.old") }
        'short' { [IO.File]::WriteAllText($path, 'Id') }
        'large' {
            $out = [IO.File]::OpenWrite($path)
            try { $out.SetLength(33554433) } finally { $out.Dispose() }
        }
        'same-size-rewrite' {
            $mtime = [IO.File]::GetLastWriteTimeUtc($path)
            [IO.File]::WriteAllText($path, [IO.File]::ReadAllText($path).Replace('8,54','8,64'))
            [IO.File]::SetLastWriteTimeUtc($path, $mtime)
        }
        'partial' { [IO.File]::AppendAllText($path, '9,') }
        default { [IO.File]::AppendAllText($path, "9,55" + [Environment]::NewLine) }
    }
    switch ($case) {
        'advance' { [IO.File]::AppendAllText($log, "[BJT - AUTO]: Layer: 11 -> Current Z = 18" + [Environment]::NewLine) }
        'wrong-id' { $token.st_ino = '1' }
        'unknown-id' { $token.st_ino = $null }
        'wrong-volume' { $token.st_dev = ([uint64]::Parse($token.st_dev) -bxor [uint64]1).ToString() }
        'future-row' { $token.finished_ticks = [DateTime]::UtcNow.AddSeconds(60).Ticks }
        'rewrite' { [IO.File]::WriteAllText($path, [IO.File]::ReadAllText($path).Replace('8,54','8,64')) }
        'log-rewrite' { [IO.File]::WriteAllText($log, [IO.File]::ReadAllText($log).Replace('14','99')) }
        'log-replace' {
            [IO.File]::Copy($log, "$log.tmp")
            [IO.File]::Replace("$log.tmp", $log, "$log.old")
        }
        'log-unknown-id' { $token.job.st_ino = $null }
        'log-wrong-volume' { $token.job.st_dev = ([uint64]::Parse($token.job.st_dev) -bxor [uint64]1).ToString() }
        'rotate' {
            $next = Join-Path ([IO.Path]::GetDirectoryName($log)) ("next_" + $request.machine + ".log")
            [IO.File]::Copy($log, $next)
            [IO.File]::SetLastWriteTimeUtc($next, [DateTime]::UtcNow.AddSeconds(5))
        }
        'no-job' { $token.job = $null }
        'incomplete' { [IO.File]::AppendAllText($log, '[BJT - AUTO]: AutoPrint') }
        'too-far' { [IO.File]::AppendAllText($log, 'a' * 1048576 + [Environment]::NewLine) }
        'backwards' { [IO.File]::AppendAllText($log, "[BJT - AUTO]: Layer: 6 -> Current Z = 13" + [Environment]::NewLine) }
        { $_.StartsWith('job-') } { [IO.File]::AppendAllText($log, '[BJT - AUTO]: ' + $_.Substring(4) + [Environment]::NewLine) }
    }
    $failure = ''
    try { AssertCsvFile $token $observation -AfterIrEdit:$request.after }
    catch { $failure = $_.Exception.Message }
    @{case=$case; machine=$request.machine; failure=$failure; observation_wait=[bool]$script:observationWait;
      strict=$script:strict; prefixes=$script:prefixes; selections=$script:selections} | ConvertTo-Json -Compress
}
"""


@unittest.skipUnless(os.name == "nt", "Requires Windows PowerShell 5.1")
class NativeCsvProofTests(unittest.TestCase):
    def check_cases(self, cases, *, after=True, machines=("M2",)):
        requests = []
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as scratch:
            for machine in machines:
                for case in cases:
                    directory = Path(scratch) / str(len(requests))
                    (directory / "Logs").mkdir(parents=True)
                    path = directory / "LayerDatasheet_20260301_093000.csv"
                    # Cross the 64 KiB streaming boundary.
                    data = b"Id,Temperature\n" + b"7,53\n" * 14000 + b"8,54\n"
                    path.write_bytes(data)
                    stat = path.stat()
                    ticks = stat.st_mtime_ns // 100 + EPOCH
                    log = directory / "Logs" / f"current_{machine}.log"
                    events = b"[BJT - AUTO]: AutoPrint started!\n[BJT - AUTO]: Layer: 7 -> Current Z = 14\n"
                    log.write_bytes(events)
                    log_stat = log.stat()
                    job = dict(path=str(log), start=0, offset=len(events), layer=7,
                               st_dev=str(log_stat.st_dev), st_ino=str(log_stat.st_ino),
                               sha256=hashlib.sha256(events).hexdigest(), run_key="a" * 64)
                    token = dict(path=str(path), size=len(data), mtime_ticks=ticks, finished_ticks=ticks,
                                 st_dev=str(stat.st_dev), st_ino=str(stat.st_ino),
                                 sha256=hashlib.sha256(data).hexdigest(), job=job)
                    requests.append(dict(case=case, after=after, machine=machine, token=token,
                                         image_path=str(directory / "controller.exe")))
            shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            command = base64.b64encode(SCRIPT.encode("utf-16-le")).decode("ascii")
            result = subprocess.run([str(shell), "-NoLogo", "-NoProfile", "-NonInteractive", "-Mta",
                                     "-EncodedCommand", command], creationflags=subprocess.CREATE_NO_WINDOW,
                                    timeout=30, capture_output=True, encoding="utf-8", errors="replace",
                                    input=json.dumps(dict(helper=str(HELPER), cases=requests)))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        results = [json.loads(line) for line in result.stdout.lstrip("\ufeff").splitlines()]
        self.assertEqual([(r["machine"], r["case"]) for r in results],
                         [(r["machine"], r["case"]) for r in requests])
        return results

    def test_no_new_gates_for_unchanged_post_edit_csv(self):
        for result in self.check_cases(["unchanged"], machines=MACHINES):
            self.assertFalse(result["failure"], result)
            self.assertEqual((result["strict"], result["prefixes"], result["selections"]), (2, 0, 0))

    def test_post_edit_growth_and_touch_require_two_independent_prefix_and_job_checks(self):
        for result in self.check_cases(["advance", "partial", "touch", "more", "on-open", "after-hash"], machines=MACHINES):
            with self.subTest(machine=result["machine"], case=result["case"]):
                self.assertFalse(result["failure"], result)
                self.assertFalse(result["observation_wait"], result)
                self.assertEqual((result["prefixes"], result["selections"]), (2, 2))

    def test_pre_edit_remains_strict(self):
        for result in self.check_cases(["advance", "partial", "touch", "on-open", "after-hash"], after=False):
            self.assertTrue(result["failure"] and result["observation_wait"], result)
            self.assertEqual(result["prefixes"], 0)

    def test_changed_post_edit_csv_cannot_cross_a_same_path_byte_identical_log_replacement(self):
        cases = ["log-replace", "log-replace-between", "log-unknown-id", "log-wrong-volume"]
        for result in self.check_cases(cases, machines=MACHINES):
            with self.subTest(machine=result["machine"], case=result["case"]):
                self.assertTrue(result["observation_wait"], result)
                self.assertIn("controller job log", result["failure"])
                self.assertEqual(2 if result["case"] == "log-replace-between" else 1, result["selections"])

    def test_post_edit_rejects_changed_source_or_unverified_job(self):
        cases = ["missing", "short", "large", "same-size-rewrite", "rewrite", "rewrite-between",
                 "replace-between", "shrink-between", "wrong-id", "wrong-volume", "unknown-id",
                 "future", "future-row", "log-rewrite", "rotate", "no-job", "incomplete", "too-far",
                 "backwards", "job-AutoPrint started!", "job-AutoPrint finished!",
                 "job-AutoPrint cancelled.", "job-Stopping printing as requested."]
        for result in self.check_cases(cases):
            with self.subTest(case=result["case"]):
                self.assertTrue(result["failure"] and result["observation_wait"], result)
                if result["case"].endswith("-between"):
                    self.assertEqual(result["prefixes"], 2)
                if result["case"] == "replace-between":
                    self.assertIn("replaced", result["failure"])


if __name__ == "__main__":
    unittest.main()
