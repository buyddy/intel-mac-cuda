"""Exercise the CLI against isolated fixtures. No GPU or running service needed."""
import json
import os
from pathlib import Path
import plistlib
import select
import signal
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

TOOL = Path(__file__).resolve().with_name("tinygpu-smi")
CARDS = """\
{"card":"card0","chip":"GA106","fw":"570.144","pstate":256,"gpu_busy_pct":0,"vram_used_mib":50.5}
{"card":"card1","chip":"AD102","fw":"570.144","pstate":1,"gpu_busy_pct":92,"gpu_temp_c":59.1}
"""
ONE = CARDS.splitlines()[0]


def sessions(*rows):
    return json.dumps(dict(json.loads(ONE), clients=[{"pid": p, "vram_bytes": n} for p, n in rows]))


class MonitorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.calls = self.root / "calls"
        self.stub("tinygpu-fw-server", """
echo "$*" >> calls
if [ -n "$FAIL" ]; then echo "server offline" >&2; exit 3; fi
case "$1" in
  --version) echo 'tinygpu-fw-server 1.5.0' ;;
  --list-cards)
    echo 'card0 GA106 /tmp/test.sock 00000000000000ff path'
    echo 'card1 AD102 /tmp/test.sock.1 0000000000000001 path' ;;
  *) printf '%s' "$RESPONSE" ;;
esac
""")
        self.stub("ioreg", 'if [ -f "$4" ]; then /bin/cat "$4"; fi')
        self.stub("kmutil", "echo 'com.buyddy.TinyGPUCompat (1.3.2)'")
        self.stub("ps", "echo '/bin/compute'")
        self.stub("lsof", "if [ -f sockets ]; then /bin/cat sockets; fi")
        # A private PATH also prevents the power test from changing system settings.
        self.env = dict(os.environ, PATH=str(self.root), COLUMNS="89", RESPONSE=CARDS, FAIL="")

    def stub(self, name, body):
        script = self.root / name
        script.write_text("#!/bin/sh\n" + body + "\n")
        script.chmod(0o755)

    def cli(self, *args, response=CARDS, fail=False):
        return subprocess.run([sys.executable, str(TOOL), *args], cwd=self.root,
                              env=dict(self.env, RESPONSE=response, FAIL="1" if fail else ""),
                              capture_output=True, text=True, timeout=5)

    def output(self, *args, **kwargs):
        result = self.cli(*args, **kwargs)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_summary(self):
        for width in (80, 89):
            self.env["COLUMNS"] = str(width)
            output = self.output()
            for line in output.splitlines()[1:]:
                if line:
                    self.assertEqual(len(line), width)
            for text in ("TinyGPUCompat: 1.3.2", "Firmware: 570.144", "GA106", "AD102",
                         "0%", "59C", "P8", "P0", "Processes:", "information unavailable"):
                self.assertIn(text, output)
            self.assertNotIn("\x1b", output)

    def test_listing_and_pci_filter(self):
        child = {"IORegistryEntryID": 255, "IOObjectClass": "TinyGPUCompat"}
        parent = {"pcidebug": "10:0:0", "device-id": b"\x04\x25", "vendor-id": b"\xde\x10",
                  "IOPCIExpressLinkStatus": 0x103,
                  "IORegistryEntryChildren": [child, {"IOObjectClass": "TinyGPUNoFB"}]}
        (self.root / "IOPCIDevice").write_bytes(plistlib.dumps([parent]))
        (self.root / "TinyGPUCompat").write_bytes(plistlib.dumps([dict(child, **{"TinyGPU-GPUName": "sm_86"})]))
        self.assertEqual(self.output("-L"), "GPU 0: NVIDIA GeForce RTX 3060 (Bus-Id: 00000000:0A:00.0)\n"
                         "GPU 1: AD102 (Bus-Id: N/A)\n")
        result = self.output("-i", "0a:00.0,0", "--format=csv,noheader,nounits",
                             "--query-gpu=index,compute_cap,display_active,pcie.link.width.current")
        self.assertEqual(result, "0,8.6,Disabled,16\n")
        self.assertEqual(self.cli("-i", "0B:00.0").returncode, 1)

    def test_csv(self):
        self.assertEqual(self.output("--query-gpu=index,name,utilization.gpu,temperature.gpu"),
                         "index,name,utilization.gpu [%],temperature.gpu [C]\n"
                         "0,GA106,0 %,N/A\n1,AD102,92 %,59.1 C\n")

    def test_selected_card(self):
        out = self.output("-i", "1", "--query-gpu=temperature.gpu,index",
                          "--format=csv,noheader,nounits", response=CARDS.splitlines()[1])
        self.assertEqual(self.calls.read_text(), "status card1 --json\n")
        self.assertEqual(out, "59.1,1\n")

    def test_multiple_cards(self):
        self.assertEqual(self.output("-i", "1,0,1", "--query-gpu=index"), "index\n1\n0\n")

    def test_raw(self):
        self.assertEqual(self.output("--raw", "-i", "0", response="details\n"), "details\n")
        self.assertEqual(self.calls.read_text(), "status card0\n")

    def test_filtered_details(self):
        text = self.output("-q", "-d", "MEMORY,POWER")
        self.assertIn("FB Memory Usage", text)
        self.assertIn("Power Draw", text)
        self.assertNotIn("Performance State", text)
        self.assertNotIn("Processes", text)

    def test_xml_and_json(self):
        card = sessions((42, 3 << 20))
        xml = ET.fromstring(self.output("-q", "-x", response=card))
        self.assertEqual(xml.findtext("./gpu/processes/process_info/pid"), "42")
        self.assertEqual(xml.findtext("./gpu/memory/memory_used"), "50.5 MiB")
        data = json.loads(self.output("--json", response=card))[0]
        self.assertEqual(data["apps"], [{"pid": 42, "process_name": "compute", "used_memory": 3.0}])

    def test_socket_fallback_excludes_monitors_and_unrelated_clients(self):
        (self.root / "sockets").write_text(
            "p15\ncserver\nf5\nd0xa\nn/tmp/test.sock\nf6\nd0xb\nn/tmp/test.sock.mon\n"
            "p42\nccompute\nf7\nd0xc\nn->0xa\nf8\nn->0xa\n"
            "p43\ncmonitor\nf9\nn->0xb\np44\ncother\nf2\nn->0x123\n")
        result = self.output("--query-compute-apps=pid,process_name,used_gpu_memory", response=ONE)
        self.assertEqual(result, "pid,process_name,used_gpu_memory [MiB]\n42,compute,N/A\n")

    def test_session_accounting(self):
        result = self.output("--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits",
                             response=sessions((42, 4 << 30), (42, 1 << 19), (46, 0)))
        self.assertEqual(result, "42,4096.5\n46,0.0\n")
        self.assertEqual(self.calls.read_text(), "status --json\n")

    def test_no_processes_vs_missing_data(self):
        self.assertIn("No visible compute processes", self.output(response=sessions()))
        self.assertEqual(self.output("--query-compute-apps=pid", response=sessions()), "pid\n")
        self.assertEqual(self.cli("--query-compute-apps=pid", response=ONE).returncode, 1)

    def test_streams(self):
        out = self.output("dmon", "-s", "pm", "-c", "1", "--format=csv,nounits", response=ONE)
        self.assertEqual(out, "gpu,pwr,gtemp,mtemp,fb,bar1,ccpm\n0,-,-,-,50.5,-,-\n")
        out = self.output("pmon", "-s", "m", "-c", "1", "--format=csv,noheader",
                          response=sessions((42, 3 << 20)))
        self.assertEqual(out, "0,42,C,3.0,-,compute\n")

    def test_file(self):
        self.assertEqual(self.output("-f", "file.csv", "--query-gpu=index"), "")
        self.assertEqual((self.root / "file.csv").read_text(), "index\n0\n1\n")

    def test_polling_prints_one_header_and_stops_on_interrupt(self):
        # A background shell may ignore SIGINT. Give the child the same
        # signal disposition it would have in a foreground terminal.
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous)
        cmd = [sys.executable, str(TOOL), "-lms", "200", "--query-gpu=index"]
        with subprocess.Popen(cmd, cwd=self.root, env=self.env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, bufsize=0) as proc:
            try:
                for expected in (b"index", b"0", b"1", b"0", b"1"):
                    self.assertTrue(select.select([proc.stdout], [], [], 5)[0])
                    self.assertEqual(proc.stdout.readline().strip(), expected)
                proc.send_signal(signal.SIGINT)
                _, err = proc.communicate(timeout=5)
                self.assertEqual(proc.returncode, 0, err)
            finally:
                if proc.poll() is None:
                    proc.kill()

    def test_power_delegation(self):
        self.output("-i", "0", "-pl", "135.5")
        self.output("-i", "1", "-pl", "default")
        self.assertEqual(self.calls.read_text(), "set card0 --power-limit 135.5\nset card1 --power-limit default\n")

    def test_invalid_options_never_invoke_server(self):
        for args in [("-l", "0"), ("-i", "-1"), ("-i", "1", "-L"), ("--query-gpu=unknown",),
                     ("--format=csv",), ("--query-gpu=name", "--format=xml"), ("--power", "lock"),
                     ("-x",), ("-q", "-d", "bad"), ("pmon", "-s", "p"), ("dmon", "-c", "0"),
                     ("-pl", "140"), ("-i", "0,1", "-pl", "100"), ("-i", "0", "-pl", "NaN"),
                     ("-i", "0", "-pl", "100", "-l"), ("-i", "0", "-pl", "0")]:
            with self.subTest(args=args):
                self.assertEqual(self.cli(*args).returncode, 2)
        self.assertFalse(self.calls.exists())

    def test_bad_status(self):
        for response in ["", "bad json", "{}", "[]"]:
            with self.subTest(response=response):
                result = self.cli(response=response)
                self.assertEqual(result.returncode, 1)
                self.assertIn("tinygpu-smi:", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_server_error(self):
        result = self.cli(fail=True)
        self.assertEqual(result.returncode, 3)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "server offline\n")


if __name__ == "__main__":
    unittest.main()
