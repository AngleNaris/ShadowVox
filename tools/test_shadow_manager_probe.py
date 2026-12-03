"""Tests for THE SHADOW Manager headless version & self-test probes."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_probe(flag: str):
    with tempfile.TemporaryDirectory() as td:
        report_file = Path(td) / "probe.json"
        env = {**os.environ, "SHADOW_PROBE_REPORT_FILE": str(report_file)}
        proc = subprocess.run(
            [sys.executable, str(ROOT / "desktop.py"), flag, "--json"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"{flag} failed: {proc.stderr or proc.stdout}"
        assert report_file.is_file(), "SHADOW_PROBE_REPORT_FILE was not written"
        report_disk = json.loads(report_file.read_text(encoding="utf-8"))
        report_stdout = json.loads(proc.stdout.strip())
        assert report_disk == report_stdout
        assert report_disk["schemaVersion"] == 1
        assert report_disk["productId"] == "shadowvox"
        assert report_disk["ok"] is True
        assert report_disk["version"]
        assert isinstance(report_disk["checks"], list) and len(report_disk["checks"]) > 0


def main():
    run_probe("--shadow-version")
    run_probe("--shadow-self-test")
    print("ShadowVox Manager probe tests OK")


if __name__ == "__main__":
    main()
