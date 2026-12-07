"""Windows native transport checks against owned, off-screen WinForms fixtures."""

import base64
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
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

    private sealed class TransientLabel : Label
    {
        [DllImport("user32.dll")]
        private static extern uint InSendMessageEx(IntPtr reserved);

        public bool Armed;
        public string Marker;

        protected override void WndProc(ref Message message)
        {
            if (Armed && message.Msg == 0x000D && InSendMessageEx(IntPtr.Zero) != 0)
            {
                Armed = false;
                Hide();
                File.WriteAllText(Marker, "hidden during native read");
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
        var machine = new Label { Name = args[3], Text = args[2], Top = 0 };
        var machineDecoy = new Label { Name = args[5], Text = "M1", Top = 20 };
        var m2Decoy = new Label { Name = "m2Caption", Text = "M2", Top = 100, Visible = args[2] == "M2" };
        string status = args[6];
        var state = new Label { Name = "labelTaskStatus", Text = status, Top = 40 };
        var stateDecoy = new Label { Name = "stateCaption", Text = status, Top = 60 };
        var sequences = new Button { Name = "btnSequences", Text = "Sequences", Top = 80 };
        var sequenceView = new Panel { Name = "sequenceView", Top = 125, Width = 300, Height = 110, Visible = false };
        var ir = new TextBox { Name = "textBoxHeatingOutput", Text = "50", Top = 0 };
        var feed = new TextBox { Name = "textBoxFeedingAmount", Text = "250", Top = 24 };
        var heating = new CheckBox { Name = "checkBoxHeating", Text = "Heating", Checked = true, Top = 48 };
        var save = new Button { Name = "btnSave", Text = "Save", Top = 72 };
        sequenceView.Controls.AddRange(new Control[] { ir, feed, heating, save });
        save.Click += delegate { File.AppendAllText(args[1] + ".saved", ir.Text + "," + feed.Text + "," + heating.Checked + "\n"); };
        ir.TextChanged += delegate {
            string trigger = args[1] + ".advance-log";
            if (File.Exists(trigger)) File.AppendAllText(File.ReadAllText(trigger), "[BJT - AUTO]: Layer: 9 -> Current Z = 14\n");
        };
        sequences.Click += delegate {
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
        m2, *_ = self.start_controller("M2", title="BinderJet Controller M1")
        m1, *_ = self.start_controller("M1")
        found = self.call_helper("discover")
        self.assertTrue(found["complete"], found)
        self.assertEqual({(m2["pid"], "M2"), (m1["pid"], "M1")},
                         {(row["pid"], row["machine"]) for row in found["windows"]})
        reconnected = self.call_helper("discover", expected_machine="M2")
        self.assertTrue(reconnected["complete"], reconnected)
        self.assertEqual([(m2["pid"], "M2")], [(row["pid"], row["machine"]) for row in reconnected["windows"]])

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
                entered = self.call_helper("enter_sequence", **endpoint)
                self.assertTrue(entered.get("entered"), entered)
                self.assertTrue(clicked.exists())

    def test_m2_retries_a_transient_read_but_clicks_sequences_once(self):
        endpoint, machine, *_, clicked = self.start_controller("M2", layout="transient")
        handles = {"machine": machine}
        entered = self.call_helper("enter_sequence", **endpoint, handles=handles)
        self.assertTrue(entered.get("entered"), entered)
        self.assertTrue(clicked.with_suffix(".navigation-hidden").exists())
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
        self.assertFalse(clicked.exists())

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

    def observation_token(self, directory):
        started = datetime.now().replace(microsecond=0) - timedelta(minutes=1)
        start = started.strftime("%Y-%m-%d %H:%M:%S")
        logs = self.image.parent / "Logs"
        logs.mkdir(exist_ok=True)
        log = logs / "fixture_M2.log"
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

    def test_m2_rechecks_the_job_between_edit_and_save(self):
        endpoint, *_, clicked = self.start_controller("M2", status="AUTO")
        prepared = self.prepare_sequence(endpoint)
        token = self.observation_token(clicked.parent)
        clicked.with_suffix(".advance-log").write_text(token["job"]["path"])
        apply = self.apply_request(endpoint, prepared, token, clicked.parent, power="62.5")
        rejected = self.call_helper("apply", **apply)
        self.assertEqual(rejected.get("error_kind"), "observation_wait", rejected)
        self.assertIn("production layer advanced", rejected.get("error", ""), rejected)
        self.assertTrue(Path(apply["edit_marker"]).exists())
        self.assertFalse(Path(apply["save_marker"]).exists())
        self.assertFalse(Path(apply["dispatch_receipt"]).exists())
        self.assertFalse(clicked.with_suffix(".saved").exists())


if __name__ == "__main__":
    unittest.main()
