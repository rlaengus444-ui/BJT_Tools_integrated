"""Windows native transport checks against owned, off-screen WinForms fixtures."""

import base64
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest


IR = Path(__file__).resolve().parents[1] / "ir_feedback"
POWERSHELL = (Path(os.environ.get("SystemRoot", r"C:\Windows")) /
              "System32/WindowsPowerShell/v1.0/powershell.exe")
UNIX_EPOCH_TICKS = 621355968000000000

FIXTURE = r"""
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Runtime.InteropServices;
using System.Windows.Forms;

public sealed class ControllerFixture : Form
{
    protected override bool ShowWithoutActivation { get { return true; } }

    [DllImport("user32.dll")]
    private static extern uint InSendMessageEx(IntPtr reserved);

    private static string[] DelayIfRequested(string trigger)
    {
        if (trigger == null || !File.Exists(trigger)) return null;
        string[] stimulus = File.ReadAllLines(trigger);
        File.Move(trigger, trigger + ".fired");
        System.Threading.Thread.Sleep(int.Parse(stimulus[0]));
        return stimulus;
    }

    private sealed class TransientLabel : Label
    {
        public bool Armed;
        public string Marker;
        public string DelayTrigger;
        public Action DelayCompleted;

        protected override void WndProc(ref Message message)
        {
            if (message.Msg == 0x000D && InSendMessageEx(IntPtr.Zero) != 0)
            {
                if (Armed)
                {
                    Armed = false;
                    Hide();
                    File.WriteAllText(Marker, "hidden during native read");
                }
                // Only the native bridge's 4097-character WM_GETTEXT read consumes a delay.
                if (message.WParam.ToInt64() == 4097)
                {
                    string[] stimulus = DelayIfRequested(DelayTrigger);
                    if (stimulus != null)
                    {
                        if (stimulus.Length == 2) Text = stimulus[1];
                        if (DelayCompleted != null) DelayCompleted();
                    }
                }
            }
            base.WndProc(ref message);
        }
    }

    private sealed class RecipeInput : TextBox
    {
        public string MarkerPrefix;
        public Action<string> ReadDelayCompleted;
        private bool handlingEdit;

        protected override void WndProc(ref Message message)
        {
            string editTrigger = MarkerPrefix + ".delay-edit";
            // Arm after preparation. Synchronous navigation also creates and initializes this control.
            if (!handlingEdit && message.Msg == 0x000C && InSendMessageEx(IntPtr.Zero) != 0 &&
                (File.Exists(editTrigger) || File.Exists(editTrigger + ".fired")))
            {
                // InSendMessageEx also reports the outer send inside a nested WinForms setter.
                handlingEdit = true;
                try
                {
                    File.AppendAllText(MarkerPrefix + ".edited", "edited\n");
                    DelayIfRequested(editTrigger);
                    base.WndProc(ref message);
                }
                finally { handlingEdit = false; }
                return;
            }
            if (message.Msg == 0x000D && message.WParam.ToInt64() == 4097 && InSendMessageEx(IntPtr.Zero) != 0)
            {
                string[] stimulus = DelayIfRequested(MarkerPrefix + ".delay-recipe-read");
                if (stimulus != null && stimulus.Length == 2 && ReadDelayCompleted != null)
                    ReadDelayCompleted(stimulus[1]);
            }
            base.WndProc(ref message);
        }
    }

    [STAThread]
    public static void Main(string[] args)
    {
        var fixture = new ControllerFixture {
            Text = args[4], StartPosition = FormStartPosition.Manual,
            Location = new Point(-10000, -10000), ClientSize = new Size(300, 250)
        };
        var machine = new TransientLabel { Name = args[3], Text = args[2], Top = 0,
            DelayTrigger = args[1] + ".delay-machine" };
        var machineDecoy = new Label { Name = args[5], Text = args[2] == "M2" ? "M1" : args[2], Top = 20 };
        var m2Decoy = new Label { Name = "m2Caption", Text = "M2", Top = 100, Visible = args[2] == "M2" };
        string status = args[6];
        var state = new TransientLabel { Name = "labelTaskStatus", Text = status, Top = 40,
            DelayTrigger = args[1] + ".delay-state" };
        var stateDecoy = new Label { Name = "stateCaption", Text = status, Top = 60 };
        var sequences = new Button { Name = "btnSequences", Text = "Sequences", Top = 80 };
        var sequenceView = new Panel { Name = "sequenceView", Top = 125, Width = 300, Height = 110, Visible = false };
        var ir = new RecipeInput { Name = "textBoxHeatingOutput", Text = "50", Top = 0, MarkerPrefix = args[1] };
        var feed = new TextBox { Name = "textBoxFeedingAmount", Text = "250", Top = 24 };
        var heating = new CheckBox { Name = "checkBoxHeating", Text = "Heating", Checked = true, Top = 48 };
        var save = new Button { Name = "btnSave", Text = "Save", Top = 72 };
        sequenceView.Controls.AddRange(new Control[] { ir, feed, heating, save });
        save.Click += delegate {
            DelayIfRequested(args[1] + ".delay-save");
            File.AppendAllText(args[1] + ".saved", ir.Text + "," + feed.Text + "," + heating.Checked + "\n");
        };
        state.DelayCompleted = delegate {
            string feedTrigger = args[1] + ".change-feed";
            if (File.Exists(feedTrigger)) feed.Text = File.ReadAllText(feedTrigger);
            string logTrigger = args[1] + ".advance-log";
            if (File.Exists(logTrigger)) File.AppendAllText(File.ReadAllText(logTrigger), "[BJT - AUTO]: Layer: 9 -> Current Z = 14\n");
        };
        ir.ReadDelayCompleted = value => state.Text = value;
        ir.TextChanged += delegate {
            foreach (string trigger in new[] { state.DelayTrigger, args[1] + ".delay-recipe-read" }) {
                string delayAfterEdit = trigger + ".after-edit";
                if (File.Exists(delayAfterEdit)) File.Move(delayAfterEdit, trigger);
            }
        };
        sequences.Click += delegate {
            DelayIfRequested(args[1] + ".delay-navigation");
            sequenceView.Visible = true;
            File.AppendAllText(args[1], "clicked\n");
        };
        fixture.Controls.AddRange(new Control[] { machine, machineDecoy, m2Decoy, state, stateDecoy, sequences, sequenceView });
        TransientLabel navigationLeaf = null, metadataLeaf = null;
        if (args[7] == "transient") {
            navigationLeaf = new TransientLabel { Name = "volatileNavigationLabel", Text = "Changing navigation layout",
                Top = 100, Left = 115, Marker = args[1] + ".navigation-hidden" };
            metadataLeaf = new TransientLabel { Name = "volatileSequenceLabel", Text = "Changing Sequence layout",
                Top = 0, Left = 115, Marker = args[1] + ".metadata-hidden" };
            fixture.Controls.Add(navigationLeaf);
            sequenceView.Controls.Add(metadataLeaf);
        }
        else if (args[7] == "ambiguous") {
            var duplicate = new Button { Name = "otherSequences", Text = "Sequences", Top = 80, Left = 115 };
            duplicate.Click += delegate { File.AppendAllText(args[1], "duplicate clicked\n"); };
            fixture.Controls.Add(duplicate);
        }
        fixture.Shown += delegate {
            var handles = new long[] { Process.GetCurrentProcess().Id, fixture.Handle.ToInt64(),
                machine.Handle.ToInt64(), machineDecoy.Handle.ToInt64(), m2Decoy.Handle.ToInt64(), stateDecoy.Handle.ToInt64() };
            if (args[7] == "disabled") {
                sequences.Enabled = false;
                File.WriteAllText(args[1] + ".sequences", sequences.Handle.ToInt64().ToString());
            }
            if (navigationLeaf != null) { navigationLeaf.Armed = true; metadataLeaf.Armed = true; }
            File.WriteAllText(args[0] + ".tmp", string.Join(",", handles));
            File.Move(args[0] + ".tmp", args[0]);
        };
        Application.Run(fixture);
    }
}
"""


def powershell(script, **kwargs):
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    return subprocess.run([str(POWERSHELL), "-NoLogo", "-NoProfile", "-NonInteractive",
                           "-Mta", "-EncodedCommand", encoded],
                          encoding="utf-8", errors="replace", capture_output=True,
                          timeout=15, creationflags=subprocess.CREATE_NO_WINDOW, **kwargs)


def ps_literal(path):
    return "'" + str(path).replace("'", "''") + "'"


@unittest.skipUnless(os.name == "nt", "Native Windows PowerShell job verification")
class NativeJobProofTests(unittest.TestCase):
    def verify_log_change(self, machine, mutation, added=""):
        with tempfile.TemporaryDirectory(prefix="bjt-job-proof-") as temporary:
            directory = Path(temporary)
            logs = directory / "Logs"
            logs.mkdir()
            log = logs / f"current_{machine}.log"
            prefix = b"[BJT - AUTO]: AutoPrint started!\n[BJT - AUTO]: Layer: 7 -> Current Z = 14\n"
            log.write_bytes(prefix)
            proof = dict(path=str(log), start=0, offset=len(prefix), layer=7,
                         sha256=hashlib.sha256(prefix).hexdigest(), run_key="a" * 64)
            request = dict(machine=machine, image_path=str(directory / "BinderJetController.exe"),
                           case=mutation, added=added, proof=proof)
            script = f"$helper = {ps_literal(IR / 'native_helper.ps1')}\n" + r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Text.Encoding]::UTF8
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$request = ConvertFrom-Json -InputObject ([Console]::In.ReadToEnd())
$machineCaptions = @('M1','M2','S3')
$tokens = $null; $errors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile($helper, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw ($errors | Out-String) }
foreach ($definition in $ast.EndBlock.Statements) {
    if ($definition -is [Management.Automation.Language.FunctionDefinitionAst]) {
        . ([scriptblock]::Create($definition.Extent.Text))
    }
}
$originalSelection = ${function:SelectJobProofLog}
$script:selections = 0
function SelectJobProofLog([string]$directory, [string]$machine) {
    if ((++$script:selections) -eq 2) {
        switch ($request.case) {
            'append' { [IO.File]::AppendAllText($request.proof.path, $request.added) }
            'rewrite' {
                [IO.File]::WriteAllText($request.proof.path, $request.added)
                [IO.File]::SetLastWriteTimeUtc($request.proof.path, [DateTime]::UtcNow.AddSeconds(5))
            }
            'timestamp' {
                [IO.File]::SetLastWriteTimeUtc($request.proof.path, [DateTime]::UtcNow.AddSeconds(5))
            }
            'rotate' {
                $other = Join-Path $directory ('next_' + $machine + '.log')
                [IO.File]::Copy($request.proof.path, $other)
                [IO.File]::SetLastWriteTimeUtc($other, [DateTime]::UtcNow.AddSeconds(5))
            }
            'replace' {
                $replacement = Join-Path $directory 'replacement.tmp'
                [IO.File]::WriteAllText($replacement, $request.added)
                [IO.File]::Replace($replacement, $request.proof.path, (Join-Path $directory 'old.tmp'))
            }
        }
    }
    & $originalSelection $directory $machine
}
try {
    AssertJobProof $request.proof 7
    @{ accepted = $true; selections = $script:selections } | ConvertTo-Json -Compress
} catch {
    @{ accepted = $false; selections = $script:selections; error = $_.Exception.Message;
       observation_wait = [bool]$script:observationWait } | ConvertTo-Json -Compress
}
"""
            result = powershell(script, input=json.dumps(request))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        response = json.loads(result.stdout.lstrip("\ufeff"))
        self.assertGreaterEqual(response["selections"], 2, response)
        return response

    def test_same_job_can_append_during_verification_on_each_machine(self):
        for machine in ("M1", "M2", "S3"):
            with self.subTest(machine=machine):
                response = self.verify_log_change(
                    machine, "append", "[BJT]: Recoating pass completed\n[BJT - AUTO]: Layer: 8 -> Current Z = 15\n")
                self.assertTrue(response["accepted"], response)

    def test_timestamp_refresh_can_keep_unchanged_job_evidence(self):
        response = self.verify_log_change("M1", "timestamp")
        self.assertTrue(response["accepted"], response)

    def test_changed_or_incomplete_job_evidence_is_rejected(self):
        rewritten = "[BJT - AUTO]: AutoPrint started!\n[BJT - AUTO]: Layer: 7 -> Current Z = 99\n"
        cases = (
            ("append", "[BJT - AUTO]: AutoPrint started!\n"),
            ("append", "[BJT - AUTO]: AutoPrint finished!\n"),
            ("append", "[BJT - AUTO]: Layer: 9 -> Current Z = 16\n"),
            ("append", "[BJT - AUTO]: AutoPrint cancelled."),
            ("rewrite", rewritten),
            ("rotate", ""),
            ("replace", rewritten + "[BJT]: Recoating pass completed\n"),
        )
        for mutation, added in cases:
            with self.subTest(mutation=mutation, added=added):
                response = self.verify_log_change("M1", mutation, added)
                self.assertFalse(response["accepted"], response)
                self.assertTrue(response["observation_wait"], response)


@unittest.skipUnless(os.name == "nt", "Native Windows WinForms fixture")
class NativeM2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="bjt-ir-native-test-")
        cls.addClassCleanup(temporary.cleanup)
        cls.directory = Path(temporary.name)
        cls.image = cls.directory / "BinderJetControllerFixture.exe"
        source = cls.directory / "ControllerFixture.cs"
        source.write_text(FIXTURE, encoding="utf-8")
        result = powershell(
            "$ErrorActionPreference='Stop'\n"
            f"Add-Type -Path {ps_literal(source)} -OutputAssembly {ps_literal(cls.image)} "
            "-OutputType WindowsApplication -ReferencedAssemblies System.Windows.Forms,System.Drawing"
        )
        if result.returncode != 0:
            raise RuntimeError(result.stdout + result.stderr)

    def setUp(self):
        self.owned_windows = set()

    def start_controller(self, machine, *, label="labelMachineName", title="BinderJet Controller fixture",
                         decoy_label="machineCaption", status=None, layout="standard"):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory(dir=self.directory)))
        ready, clicked = directory / "ready", directory / "clicked"
        status = status or ("AUTO CLEANING" if machine == "M2" else "AUTO")
        process = subprocess.Popen([str(self.image), str(ready), str(clicked), machine, label, title, decoy_label, status, layout],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def retire():
            if process.poll() is None:
                process.kill()
            process.wait(5)

        self.addCleanup(retire)
        deadline = time.monotonic() + 5
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(ready.exists(), "Owned controller fixture failed to show its window")
        pid, hwnd, machine_handle, machine_decoy, m2_decoy, state_decoy = map(int, ready.read_text().split(","))
        self.assertEqual(pid, process.pid)
        self.owned_windows.add((pid, hwnd))
        endpoint = dict(pid=pid, hwnd=hwnd, image_path=str(self.image), machine=machine)
        return endpoint, machine_handle, machine_decoy, m2_decoy, state_decoy, clicked

    def call_helper(self, operation, **request):
        if operation == "discover":
            # Filter to the owned executable before the helper probes any window.
            request["expected_image_path"] = str(self.image)
        else:
            self.assertIn((request["pid"], request["hwnd"]), self.owned_windows)
        request.update(operation=operation, bridge_path=str(IR / "UiaBridge.dll"))
        result = powershell(f"& ([scriptblock]::Create([IO.File]::ReadAllText({ps_literal(IR / 'native_helper.ps1')})))",
                            input=json.dumps(request))
        try:
            response = json.loads(result.stdout.lstrip("\ufeff"))
        except json.JSONDecodeError:
            self.fail(result.stdout + result.stderr)
        self.assertEqual(result.returncode, 0 if response["success"] else 1, response)
        return response

    def test_discovery_and_reconnect_distinguish_m2_from_m1_with_same_image(self):
        m2, *_, clicked = self.start_controller("M2", title="BinderJet Controller M1")
        m1, *_ = self.start_controller("M1")
        found = self.call_helper("discover")
        self.assertTrue(found["complete"], found)
        self.assertEqual({(m2["pid"], "M2"), (m1["pid"], "M1")},
                         {(row["pid"], row["machine"]) for row in found["windows"]})
        clicked.with_suffix(".delay-machine").write_text("1200")
        reconnected = self.call_helper("discover", expected_machine="M2")
        self.assertTrue(reconnected["complete"], reconnected)
        self.assertEqual([(m2["pid"], "M2")], [(row["pid"], row["machine"]) for row in reconnected["windows"]])
        self.assertTrue(clicked.with_suffix(".delay-machine.fired").is_file())

    def test_filtered_reconnect_waits_for_legacy_m1_and_s3_labels(self):
        for machine in ("M1", "S3"):
            with self.subTest(machine=machine):
                endpoint, *_, clicked = self.start_controller(machine, label="legacyMachineCaption")
                clicked.with_suffix(".delay-machine").write_text("1200")
                reconnected = self.call_helper("discover", expected_machine=machine)
                self.assertTrue(clicked.with_suffix(".delay-machine.fired").is_file())
                self.assertTrue(reconnected["complete"], reconnected)
                self.assertEqual([(endpoint["pid"], machine)],
                                 [(row["pid"], row["machine"]) for row in reconnected["windows"]])

    def test_generic_discovery_keeps_bounded_label_reads(self):
        endpoint, *_, clicked = self.start_controller("M2")
        clicked.with_suffix(".delay-machine").write_text("1200")
        found = self.call_helper("discover")
        self.assertTrue(clicked.with_suffix(".delay-machine.fired").is_file())
        self.assertEqual([endpoint["pid"]], [row["pid"] for row in found["windows"]])
        self.assertNotEqual("M2", found["windows"][0]["machine"], found)

    def test_m2_caption_without_the_exact_machine_label_leaves_reconnect_incomplete(self):
        m2, *_ = self.start_controller("M2", label="otherLabel", title="BinderJet Controller M2")
        for options in ({}, {"expected_machine": "M2"}):
            found = self.call_helper("discover", **options)
            self.assertEqual(found["complete"], not bool(options), found)
            self.assertNotIn("M2", [row["machine"] for row in found["windows"]])
        result = self.call_helper("validate", **m2)
        self.assertEqual(result.get("error_kind"), "identity", result)

    def test_conflicting_exact_machine_captions_leave_reconnect_incomplete(self):
        m2, *_ = self.start_controller("M2", decoy_label="labelMachineName")
        result = self.call_helper("validate", **m2)
        self.assertEqual(result.get("error_kind"), "identity", result)
        found = self.call_helper("discover", expected_machine="M2")
        self.assertFalse(found["complete"], found)
        self.assertEqual(found["windows"], [])

    def test_validation_and_status_bind_m2_to_machine_label_and_executable(self):
        m2, machine, _, m2_decoy, state_decoy, _ = self.start_controller("M2")
        result = self.call_helper("validate", **m2)
        self.assertTrue(result["success"], result)
        self.assertEqual(result["machine"], "M2")
        self.assertEqual(result["handles"], {"machine": machine})
        status = self.call_helper("read_status", **m2, handles=result["handles"], bootstrap_status=True)
        self.assertTrue(status["success"], status)
        self.assertEqual(status["state"], "AUTO CLEANING")
        cached = self.call_helper("read_status", **m2, handles=status["handles"])
        self.assertTrue(cached["success"], cached)
        for handles in (dict(status["handles"], machine=m2_decoy), dict(status["handles"], state=state_decoy)):
            bad_status = self.call_helper("read_status", **m2, handles=handles)
            self.assertFalse(bad_status["success"], bad_status)
        wrong_image = self.call_helper("validate", **dict(m2, image_path=str(self.image.with_name("wrong.exe"))))
        self.assertEqual(wrong_image.get("error_kind"), "identity", wrong_image)

    def test_selected_production_transport_accepts_large_unicode_requests(self):
        sys.path.insert(0, str(IR.parent))
        try:
            from ir_feedback.windows_ui_adapter import WindowsUiAdapter
        finally:
            sys.path.pop(0)
        adapter = WindowsUiAdapter()
        self.addCleanup(adapter.disconnect)
        for family in ("M1", "M2", "S3"):
            with self.subTest(machine=family):
                endpoint, machine, *_ = self.start_controller(family)
                self.assertIn((endpoint["pid"], endpoint["hwnd"]), self.owned_windows)
                stop = threading.Event()
                timer = threading.Timer(15, stop.set)
                timer.daemon = True
                timer.start()
                try:
                    request = dict(endpoint, operation="validate", transport_padding="한글" * 2048)
                    response = adapter._request(request, stop)
                finally:
                    timer.cancel()
                self.assertTrue(response["success"], response)
                self.assertEqual(response["machine"], family)
                self.assertEqual(response["handles"], {"machine": machine} if family == "M2" else {})

    def test_sequence_operations_reject_wrong_machine_and_forged_cache(self):
        m2, machine, decoy, _, _, clicked = self.start_controller("M2")
        for operation in ("enter_sequence", "metadata", "prepare_control", "recover_control", "verify_control", "apply"):
            with self.subTest(operation=operation):
                mismatch = self.call_helper(operation, **dict(m2, machine="M1"), handles={"machine": machine})
                self.assertEqual(mismatch.get("error_kind"), "identity", mismatch)
        forged = self.call_helper("enter_sequence", **dict(m2, machine="M1"), handles={"machine": decoy})
        self.assertFalse(forged["success"], forged)
        self.assertIn("labelMachineName", forged.get("error", ""), forged)
        self.assertFalse(clicked.exists())

    def test_m1_and_s3_can_still_enter_sequence_on_an_owned_fixture(self):
        for machine in ("M1", "S3"):
            with self.subTest(machine=machine):
                endpoint, *_, clicked = self.start_controller(machine)
                wrong = dict(endpoint, image_path=str(self.image.with_name("wrong.exe")))
                blocked = self.call_helper("enter_sequence", **wrong)
                self.assertEqual(blocked.get("error_kind"), "identity", blocked)
                self.assertFalse(clicked.exists())
                entered = self.call_helper("enter_sequence", **endpoint)
                self.assertTrue(entered.get("entered"), entered)
                self.assertTrue(clicked.exists())

    def test_m2_retries_a_transient_read_but_clicks_sequences_once(self):
        endpoint, machine, *_, clicked = self.start_controller("M2", layout="transient")
        clicked.with_suffix(".delay-navigation").write_text("1200")
        handles = {"machine": machine}
        entered = self.call_helper("enter_sequence", **endpoint, handles=handles)
        self.assertTrue(entered.get("entered"), entered)
        self.assertTrue(clicked.with_suffix(".navigation-hidden").exists())
        self.assertTrue(clicked.with_suffix(".delay-navigation.fired").is_file())
        metadata = self.call_helper("metadata", **endpoint, handles=handles)
        self.assertTrue(metadata["success"], metadata)
        self.assertTrue(clicked.with_suffix(".metadata-hidden").exists())
        ids = {item["id"] for item in metadata["records"]}
        self.assertTrue({"textBoxHeatingOutput", "btnSave"}.issubset(ids), ids)
        self.assertNotIn("volatileSequenceLabel", ids)
        self.assertEqual(clicked.read_text().splitlines(), ["clicked"])

    def test_m2_does_not_click_an_ambiguous_sequences_button(self):
        endpoint, machine, *_, clicked = self.start_controller("M2", layout="ambiguous")
        entered = self.call_helper("enter_sequence", **endpoint, handles={"machine": machine})
        self.assertIn("navigation caption is ambiguous", entered.get("error", ""), entered)
        self.assertEqual(entered.get("error_kind"), "operation", entered)
        self.assertFalse(clicked.exists())

    def test_m2_disabled_sequences_waits_without_dispatching_a_click(self):
        endpoint, machine, *_, clicked = self.start_controller("M2", layout="disabled")
        button = int(clicked.with_suffix(".sequences").read_text())
        for cached, reason in (({}, "button is unavailable"), ({"sequences": button}, "not visible and enabled")):
            with self.subTest(cached=cached):
                rejected = self.call_helper("enter_sequence", **endpoint, handles=dict(cached, machine=machine))
                self.assertEqual(rejected.get("error_kind"), "control_wait", rejected)
                self.assertIn(reason, rejected.get("error", ""), rejected)
                self.assertFalse(clicked.exists())

    def test_legacy_requests_without_image_keep_bounded_s3_waits(self):
        endpoint, machine, *_, clicked = self.start_controller("S3")
        endpoint.pop("image_path")
        clicked.with_suffix(".delay-machine").write_text("1200")
        rejected = self.call_helper("enter_sequence", **endpoint, handles={"machine": machine})
        self.assertIn("WM_GETTEXT within 250 ms", rejected.get("error", ""), rejected)
        self.assertTrue(clicked.with_suffix(".delay-machine.fired").is_file())
        self.assertFalse(clicked.exists())

        endpoint, machine, *_, clicked = self.start_controller("S3")
        endpoint.pop("image_path")
        clicked.with_suffix(".delay-navigation").write_text("2500")
        rejected = self.call_helper("enter_sequence", **endpoint, handles={"machine": machine})
        self.assertIn("did not acknowledge queued page navigation", rejected.get("error", ""), rejected)
        self.assertTrue(clicked.with_suffix(".delay-navigation.fired").is_file())
        deadline = time.monotonic() + 5
        while not clicked.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(clicked.read_text().splitlines(), ["clicked"])

    def prepare_sequence(self, endpoint):
        connected = self.call_helper("validate", **endpoint)
        self.assertTrue(connected["success"], connected)
        entered = self.call_helper("enter_sequence", **endpoint, handles=connected["handles"])
        self.assertTrue(entered.get("entered"), entered)
        metadata = self.call_helper("metadata", **endpoint, handles=connected["handles"])
        self.assertTrue(metadata["success"], metadata)
        prepared = self.call_helper("prepare_control", **endpoint, handles=connected["handles"], metadata=metadata["records"])
        self.assertTrue(prepared["success"], prepared)
        self.assertEqual(prepared["fields"], {"textBoxHeatingOutput": "50", "textBoxFeedingAmount": "250",
                                               "checkBoxHeating": "toggle:1"})
        return prepared

    def observation_token(self, directory, machine="M2"):
        started = datetime.now().replace(microsecond=0) - timedelta(minutes=1)
        start = started.strftime("%Y-%m-%d %H:%M:%S")
        logs = self.image.parent / "Logs"
        logs.mkdir(exist_ok=True)
        log = logs / f"fixture_{machine}.log"
        log_bytes = (f"{start}...[BJT - AUTO]: AutoPrint started!\n"
                     f"{start}...[BJT - AUTO]: Layer: 7 -> Current Z = 14\n").encode()
        log.write_bytes(log_bytes)
        proof = dict(path=str(log), start=0, offset=len(log_bytes), layer=7,
                     sha256=hashlib.sha256(log_bytes).hexdigest(), run_key=hashlib.sha256(start.encode()).hexdigest())
        csv = directory / started.strftime("LayerDatasheet_%Y%m%d_%H%M%S.csv")
        row_times = [started + timedelta(seconds=offset) for offset in (1, 5, 12)]
        times = ",".join(value.strftime("%m/%d/%Y %H:%M:%S") for value in row_times)
        csv_bytes = ("Id,TimeStart,TimeRecoatingFinished,TimePrintingFinished,TemperaturePostRecoating\n"
                     f"8,{times},65.0\n").encode()
        csv.write_bytes(csv_bytes)
        token = dict(path=str(csv), size=len(csv_bytes), sha256=hashlib.sha256(csv_bytes).hexdigest(),
                     mtime_ticks=csv.stat().st_mtime_ns // 100 + UNIX_EPOCH_TICKS,
                     finished_ticks=int(row_times[-1].timestamp()) * 10000000 + UNIX_EPOCH_TICKS,
                     job=proof)
        return token

    def apply_request(self, endpoint, prepared, token, directory, power):
        return dict(endpoint, handles=prepared["handles"], field_map=prepared["field_map"],
                    csv_token=token, observation={"row_index": 7}, baseline=prepared["fields"],
                    expected_ir="50", power=power, transaction_id="owned-m2-transaction",
                    edit_marker=str(directory / "edit"), save_marker=str(directory / "save"),
                    dispatch_receipt=str(directory / "receipt.json"))

    def test_selected_apply_waits_for_reads_edit_and_save_once(self):
        for machine in ("M1", "M2", "S3"):
            with self.subTest(machine=machine):
                endpoint, *_, clicked = self.start_controller(machine, status="AUTO")
                clicked.with_suffix(".delay-navigation").write_text("1200")
                prepared = self.prepare_sequence(endpoint)
                self.assertTrue(clicked.with_suffix(".delay-navigation.fired").is_file())
                self.assertEqual(clicked.read_text().splitlines(), ["clicked"])
                token = self.observation_token(clicked.parent, machine=machine)
                apply = self.apply_request(endpoint, prepared, token, clicked.parent, power="80")
                clicked.with_suffix(".delay-machine").write_text("4100" if machine == "M2" else "1600")
                clicked.with_suffix(".delay-recipe-read").write_text("1200")
                clicked.with_suffix(".delay-state.after-edit").write_text("1200")
                clicked.with_suffix(".delay-edit").write_text("1200")
                clicked.with_suffix(".delay-save").write_text("1200")

                applied = self.call_helper("apply", **apply)
                self.assertTrue(applied.get("save_invoked"), applied)
                self.assertEqual(applied["setting"], "80")
                for delay in ("machine", "recipe-read", "state", "edit", "save"):
                    self.assertTrue(clicked.with_suffix(f".delay-{delay}.fired").is_file(), delay)
                self.assertEqual(clicked.with_suffix(".edited").read_text().splitlines(), ["edited"])
                self.assertEqual(clicked.with_suffix(".saved").read_text().splitlines(), ["80,250,True"])

    def test_m2_apply_checks_fresh_state_after_a_delayed_read(self):
        endpoint, *_, clicked = self.start_controller("M2", status="AUTO")
        prepared = self.prepare_sequence(endpoint)
        token = self.observation_token(clicked.parent)
        apply = self.apply_request(endpoint, prepared, token, clicked.parent, power="80")
        clicked.with_suffix(".delay-state").write_text("1200\nIDLE")

        rejected = self.call_helper("apply", **apply)
        self.assertTrue(clicked.with_suffix(".delay-state.fired").is_file())
        self.assertEqual(rejected.get("error_kind"), "control_wait", rejected)
        self.assertIn("require a fresh AUTO/RUNNING state", rejected.get("error", ""), rejected)
        for marker in ("edit_marker", "save_marker", "dispatch_receipt"):
            self.assertFalse(Path(apply[marker]).exists())
        self.assertFalse(clicked.with_suffix(".saved").exists())

    def test_m2_verify_control_waits_for_status_and_recipe_reads(self):
        endpoint, *_, clicked = self.start_controller("M2", status="AUTO")
        prepared = self.prepare_sequence(endpoint)
        token = self.observation_token(clicked.parent)
        clicked.with_suffix(".delay-state").write_text("1200")
        clicked.with_suffix(".delay-recipe-read").write_text("1200")

        verified = self.call_helper("verify_control", **endpoint, handles=prepared["handles"],
                                    field_map=prepared["field_map"], csv_token=token, observation={"row_index": 7})
        self.assertTrue(verified["success"], verified)
        self.assertEqual(verified["fields"], prepared["fields"])
        self.assertTrue(clicked.with_suffix(".delay-state.fired").is_file())
        self.assertTrue(clicked.with_suffix(".delay-recipe-read.fired").is_file())
        self.assertFalse(clicked.with_suffix(".saved").exists())

    def test_m2_only_saves_a_verified_decision_once(self):
        endpoint, _, _, _, state_decoy, clicked = self.start_controller("M2", status="AUTO")
        prepared = self.prepare_sequence(endpoint)
        recovered = self.call_helper("recover_control", **endpoint, handles=prepared["handles"])
        self.assertTrue(recovered["success"], recovered)
        self.assertEqual(recovered["machine"], "M2")
        token = self.observation_token(clicked.parent)
        apply = self.apply_request(endpoint, recovered, token, clicked.parent, power="0.3")
        verified = self.call_helper("verify_control", **endpoint, handles=recovered["handles"],
                                    field_map=recovered["field_map"], csv_token=token, observation={"row_index": 7})
        self.assertTrue(verified["success"], verified)
        self.assertEqual(verified["fields"], prepared["fields"])

        log = Path(token["job"]["path"])
        wrong_log = log.with_name("fixture_M1.log")
        wrong_log.write_bytes(log.read_bytes())
        rejected = self.call_helper("apply", **dict(apply, csv_token=dict(token, job=dict(token["job"], path=str(wrong_log)))))
        self.assertEqual(rejected.get("error_kind"), "observation_wait", rejected)
        csv = Path(token["path"])
        before = csv.read_bytes()
        stamps = csv.stat()
        csv.write_bytes(before.replace(b"65.0", b"75.0"))
        os.utime(csv, ns=(stamps.st_atime_ns, stamps.st_mtime_ns))
        rejected = self.call_helper("apply", **apply)
        self.assertIn("Monitoring CSV content changed", rejected.get("error", ""), rejected)
        csv.write_bytes(before)
        os.utime(csv, ns=(stamps.st_atime_ns, stamps.st_mtime_ns))
        rejected = self.call_helper("apply", **dict(apply, baseline=dict(apply["baseline"], textBoxFeedingAmount="340")))
        self.assertIn("non-IR Sequence input changed", rejected.get("error", ""), rejected)
        rejected = self.call_helper("apply", **dict(apply, handles=dict(apply["handles"], state=state_decoy)))
        self.assertIn("labelTaskStatus", rejected.get("error", ""), rejected)
        for power in ("0", "0.29"):
            rejected = self.call_helper("apply", **dict(apply, power=power))
            self.assertEqual(rejected.get("error_kind"), "control_wait", rejected)
            self.assertIn("at least 0.3 percent", rejected.get("error", ""), rejected)
        saved = clicked.with_suffix(".saved")
        self.assertFalse(saved.exists())
        self.assertFalse(Path(apply["edit_marker"]).exists())

        applied = self.call_helper("apply", **apply)
        self.assertTrue(applied.get("save_invoked"), applied)
        self.assertEqual(applied["setting"], "0.3")
        self.assertTrue(Path(apply["edit_marker"]).exists())
        self.assertTrue(Path(apply["save_marker"]).exists())
        receipt = json.loads(Path(apply["dispatch_receipt"]).read_text())
        self.assertEqual(receipt, dict(transaction_id=apply["transaction_id"], pid=endpoint["pid"], hwnd=endpoint["hwnd"],
                                       power="0.3", completed=True))
        rejected = self.call_helper("apply", **apply)
        self.assertIn("IR setting changed", rejected.get("error", ""), rejected)
        self.assertEqual(saved.read_text().splitlines(), ["0.3,250,True"])

    def test_m2_rechecks_non_ir_fields_after_a_delayed_pre_save_state_read(self):
        endpoint, *_, clicked = self.start_controller("M2", status="AUTO")
        prepared = self.prepare_sequence(endpoint)
        token = self.observation_token(clicked.parent)
        apply = self.apply_request(endpoint, prepared, token, clicked.parent, power="80")
        clicked.with_suffix(".delay-state.after-edit").write_text("1200")
        clicked.with_suffix(".change-feed").write_text("340")

        rejected = self.call_helper("apply", **apply)
        self.assertTrue(clicked.with_suffix(".delay-state.fired").is_file())
        self.assertFalse(rejected["success"], rejected)
        self.assertIn("non-IR Sequence input changed", rejected.get("error", ""), rejected)
        self.assertTrue(Path(apply["edit_marker"]).exists())
        self.assertFalse(Path(apply["save_marker"]).exists())
        self.assertFalse(Path(apply["dispatch_receipt"]).exists())
        self.assertFalse(clicked.with_suffix(".saved").exists())

    def test_selected_apply_rechecks_automatic_state_after_delayed_recipe_read(self):
        for machine, state in (("M1", "IDLE"), ("M2", "IDLE"), ("M2", "ESTOP"), ("S3", "ESTOP")):
            with self.subTest(machine=machine, state=state):
                endpoint, *_, clicked = self.start_controller(machine, status="AUTO")
                prepared = self.prepare_sequence(endpoint)
                token = self.observation_token(clicked.parent, machine=machine)
                apply = self.apply_request(endpoint, prepared, token, clicked.parent, power="80")
                clicked.with_suffix(".delay-recipe-read.after-edit").write_text(f"1200\n{state}")

                rejected = self.call_helper("apply", **apply)
                self.assertTrue(clicked.with_suffix(".delay-recipe-read.fired").is_file())
                self.assertEqual(rejected.get("error_kind"), "control_wait", rejected)
                self.assertIn("require a fresh AUTO/RUNNING state", rejected.get("error", ""), rejected)
                self.assertTrue(Path(apply["edit_marker"]).is_file())
                self.assertFalse(Path(apply["save_marker"]).exists())
                self.assertFalse(Path(apply["dispatch_receipt"]).exists())
                self.assertFalse(clicked.with_suffix(".saved").exists())

    def test_admitted_save_completes_after_same_job_log_advances(self):
        for machine in ("M1", "M2", "S3"):
            with self.subTest(machine=machine):
                endpoint, *_, clicked = self.start_controller(machine, status="AUTO")
                prepared = self.prepare_sequence(endpoint)
                token = self.observation_token(clicked.parent, machine)
                log = Path(token["job"]["path"])
                clicked.with_suffix(".advance-log").write_text(str(log))
                clicked.with_suffix(".delay-state.after-edit").write_text("1200")
                apply = self.apply_request(endpoint, prepared, token, clicked.parent, power="62.5")
                response = self.call_helper("apply", **apply)
                self.assertTrue(clicked.with_suffix(".delay-state.fired").is_file())
                self.assertIn("Layer: 9", log.read_text(encoding="utf-8"))
                self.assertTrue(response["success"], response)
                self.assertTrue(Path(apply["save_marker"]).exists())
                self.assertTrue(Path(apply["dispatch_receipt"]).exists())
                self.assertEqual(clicked.with_suffix(".saved").read_text().splitlines(), ["62.5,250,True"])


if __name__ == "__main__":
    unittest.main()
