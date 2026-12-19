"""Built-in row extension, with an isolated worker transport and no Excel startup."""
import base64
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ir_feedback import excel_workbook as workbook
from ir_feedback.slice_data import FEATURE_NAMES


class BuiltinWorkbookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path, = (ROOT / "ir_feedback/workbooks").glob("*.xlsx")
        cls.data = path.read_bytes()
        cls.spec = workbook.WorkbookSpec(str(path), "수동 테스트", "B13", "C13", "D13",
                                        "B5", "A13", "BL13", workbook.BUILTIN_SHA256)

    def controller(self, *, spec=None, data=None, **overrides):
        spec = spec or self.spec
        data = data if data is not None else self.data
        metadata = dict(first_row=13, last_row=3012, max_column=123, sheet=self.spec.sheet,
                        sha256=hashlib.sha256(data).hexdigest())
        metadata.update(overrides)
        with mock.patch.object(workbook, "inspect_workbook", return_value=metadata):
            prepared = workbook.PreparedWorkbook.from_bytes(spec, data)
        process = mock.Mock(stdout=())
        process.poll.return_value = 0
        call = mock.Mock(return_value={"ok": True, "value": 89})
        with mock.patch.object(workbook.subprocess, "Popen", return_value=process), \
                mock.patch.object(workbook.WorkbookController, "_call", call):
            controller = workbook.WorkbookController(spec, 65, prepared_workbook=prepared)
        controller._call = call
        self.addCleanup(controller.close)
        return controller, call

    def test_3000_3001_3002_use_real_indices_and_keep_image_and_output_checks(self):
        controller, call = self.controller()
        self.assertIs(call.call_args.args[0]["extend_builtin"], True)
        self.assertEqual(controller.metadata["last_row"], 3012)
        controller._count, controller._last_layer = 2999, 4099
        image = dict(zip(FEATURE_NAMES, (1, 30, 40, 45, 1, 12, 30, 50, 0, 10, 400, 400)))
        for layer, features in ((4100, image), (4101, None), (4102, image)):
            result = controller.process(layer, 63, 50, slice_features=features)
            self.assertEqual((result.power_percent, result.diagnostics["excel_raw"]), (55, 89))
        requests = [c.args[0] for c in call.call_args_list[1:]]
        self.assertEqual([(r["op"], r["index"], r["layer"]) for r in requests],
                         [("step", 2999, 4100), ("step", 3000, 4101), ("step", 3001, 4102)])
        self.assertEqual(requests[0]["image"], image)
        self.assertEqual(requests[2]["image"], image)
        empty = dict.fromkeys(FEATURE_NAMES)
        empty.update(image_valid=0, previous_image_valid=0, previous_powder_layers=0)
        self.assertEqual(requests[1]["image"], empty)
        controller.process(5000, 64, 50)
        self.assertEqual(call.call_args_list[-2].args[0], {"op": "reset"})
        self.assertEqual(call.call_args.args[0]["index"], 0)

    def test_only_matching_pin_actual_content_mapping_and_layout_allow_extension(self):
        other = b"other workbook"
        different_pin = hashlib.sha256(other).hexdigest()
        cases = [
            dict(spec=replace(self.spec, expected_sha256=None)),
            dict(spec=replace(self.spec, expected_sha256=different_pin), data=other),
            dict(spec=replace(self.spec, target_cell="B6")),
            dict(spec=replace(self.spec, slice_start_cell=None)),
            dict(sheet="Other"), dict(max_column=124), dict(last_row=3011), dict(first_row=14),
        ]
        for case in cases:
            with self.subTest(case=case):
                controller, call = self.controller(**case)
                self.assertNotIn("extend_builtin", call.call_args.args[0])
                controller._count = controller.metadata["last_row"] - controller.metadata["first_row"]
                controller.process(7, 64, 50)
                with self.assertRaisesRegex(ValueError, "초과"):
                    controller.process(8, 64, 50)
                self.assertEqual(call.call_count, 2)
        with self.assertRaisesRegex(ValueError, "계산시트가 변경"):
            self.controller(data=other)
        with self.assertRaisesRegex(ValueError, "검사 정보"):
            self.controller(sha256=different_pin)

    def test_failed_extension_bad_output_and_excel_sheet_limit_do_not_advance(self):
        controller, call = self.controller()
        controller._count, controller._last_layer = 3000, 7000
        call.side_effect = RuntimeError("template unavailable")
        with self.assertRaisesRegex(RuntimeError, "template unavailable"):
            controller.process(7001, 63, 50)
        self.assertEqual((controller._count, controller._last_layer, call.call_count), (3000, 7000, 2))
        controller, call = self.controller()
        controller._count, controller._last_layer = 3000, 7000
        call.return_value = {"value": float("nan")}
        with self.assertRaises(ValueError):
            controller.process(7001, 63, 50)
        self.assertEqual((controller._count, controller._last_layer), (3000, 7000))
        call.return_value = {"value": 50}
        controller._count = 1048576 - 13
        controller.process(7001, 63, 50)
        with self.assertRaisesRegex(ValueError, "초과"):
            controller.process(7002, 63, 50)
        self.assertEqual(call.call_count, 3)

    @unittest.skipUnless(os.name == "nt", "Requires Windows PowerShell")
    def test_worker_extends_only_adjacent_rows_and_reset_discards_template(self):
        script = r"""
$ErrorActionPreference = 'Stop'
$tokens = $null; $errors = $null
$source = [Console]::In.ReadToEnd() | ConvertFrom-Json
$ast = [Management.Automation.Language.Parser]::ParseFile($source.path, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw ($errors | Out-String) }
foreach ($definition in $ast.EndBlock.Statements) {
    if ($definition -is [Management.Automation.Language.FunctionDefinitionAst] -and
        $definition.Name -in @('Clear-Inputs','Set-BuiltinRow')) {
        . ([scriptblock]::Create($definition.Extent.Text))
    }
}
# Only run the actual step body against fakes. No init, COM or Excel process.
$switch = $ast.Find({param($n) $n -is [Management.Automation.Language.SwitchStatementAst]}, $true)
$body = ($switch.Clauses | Where-Object { $_.Item1.Value -eq 'step' }).Item2.Extent.Text
$step = [scriptblock]::Create($body.Substring(1, $body.Length - 2))
$sliceColumns = @{}
$firstRow = 13; $lastRow = 3012; $maxColumn = 123; $extendBuiltin = $true
$targetCell = @{Value2=0}
$excel = [pscustomobject]@{}
$excel | Add-Member ScriptMethod Calculate {}
$sheet = [pscustomobject]@{Cells=[pscustomobject]@{}}
$sheet.Cells | Add-Member ScriptMethod Item { param($r,$c) return @{HasFormula=$true;Value2=52.0} }
$sheet | Add-Member ScriptMethod Range { param($a,$b)
    if ($script:breakCapture) { $script:breakCapture = $false; throw 'capture failed' }
    return $script:range
}
function Send-Reply($message) { if ($message.ok) { $script:completed++ } }
$completed = 0
$matrix = [Array]::CreateInstance([object], [int[]]@(1,123), [int[]]@(1,1))
for ($i = 4; $i -lt 110; $i++) { $matrix[1,$i] = '=RC[-1]' }
$request = @{index=2999; layer=3000; temperature=60; actual=52; target=65}
Clear-Inputs
$range = @{FormulaR1C1=$matrix;Value2=1}
. $step
if ($completed -ne 1 -or $nextExtensionRow -ne 3013) { throw 'Final existing row lost.' }
foreach ($index in @(3000,3001)) {
    $request.index = $index
    $range = @{FormulaR1C1=$null;Value2=1}
    . $step
    if ($range.FormulaR1C1[1,4] -cne '=RC[-1]') { throw 'Relative reference lost.' }
}
if ($completed -ne 3 -or $nextExtensionRow -ne 3015) { throw 'Extension did not advance.' }
Clear-Inputs
if ($null -ne $rowTemplate -or $nextExtensionRow -ne 0) { throw 'Stale history after reset.' }
try { . $step; throw 'Skipped rows accepted.' } catch { if ($_.Exception.Message -notmatch 'range exceeded') { throw } }
$breakCapture = $true
$request.index = 2999
. $step
if ($completed -ne 4) { throw 'Capture failure blocked original row.' }
$request.index = 3000
try { . $step; throw 'Missing template accepted.' } catch { if ($_.Exception.Message -notmatch 'unavailable') { throw } }
$matrix[1,4] = $null
try { Set-BuiltinRow $range $matrix; throw 'Bad template accepted.' } catch { if ($_.Exception.Message -notmatch 'incomplete') { throw } }
Write-Output 'passed'
"""
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        result = subprocess.run([str(shell), "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand",
                                 base64.b64encode(script.encode("utf-16-le")).decode("ascii")],
                                input=json.dumps({"path": str(ROOT / "ir_feedback/excel_worker.ps1")}),
                                text=True, encoding="utf-8", errors="replace", capture_output=True,
                                timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.strip(), "passed")


if __name__ == "__main__":
    unittest.main()
