"""Offline integrity checks for the committed aggregate results."""

from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_replay_checks_the_actual_selection(tmp_path):
    command = [
        sys.executable, "-I", str(ROOT / "benchmarks/pair_forecast/verify_history.py"),
        "--research", str(ROOT / "research"),
    ]
    expected = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "selected pooled_state" in expected.stdout
    assert "selected all_signals" in expected.stdout

    trial = tmp_path / "copy"
    shutil.copytree(ROOT / "research/channel-results", trial)
    result = trial / "selection.json"
    result.write_text(result.read_text().replace('"selected": "all_signals"', '"selected": "channels"'))
    failed = subprocess.run([*command, "--channels", str(trial)], capture_output=True, text=True)
    assert failed.returncode == 1 and "selection mismatch" in failed.stderr
