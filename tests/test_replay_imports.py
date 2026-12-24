"""The documented forecast replays run with the package dependencies alone."""

import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = textwrap.dedent(
    """
    import sys
    from datetime import date
    from pathlib import Path

    OPTIONAL = {"torch", "safetensors", "chronos", "transformers", "sklearn"}

    class Blocked:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in OPTIONAL:
                raise ModuleNotFoundError("blocked optional dependency " + name)

    sys.meta_path.insert(0, Blocked())
    sys.path[:0] = [str(Path("benchmarks/pair_forecast").resolve()), "."]

    import channel_study, check_channels, check_history, history_data
    import history_sites, history_study, repeat_confirm, repeat_screen
    import short_sites, short_study, verify_history, verify_sites

    station = "USW00000000"
    rows = []
    for field, value in (("TMAX", 300), ("PRCP", 300)):
        for year in range(2000, 2026):
            for month in range(1, 13):
                days = "".join(f"{value:5d}   " for _ in range(31))
                rows.append(f"{station}{year}{month:02d}{field}{days}")
    folder = Path(sys.argv[1])
    raw = ("\\n".join(rows) + "\\n").encode("ascii")
    (folder / (station + ".dly")).write_bytes(raw)

    import unittest

    one = check_history.TestHistoryStudy("test_monthly_methods_equal_the_released_ones")
    result = unittest.TextTestRunner().run(one)
    assert result.wasSuccessful()

    assert history_data.weather(folder, station).sum() > 0
    assert channel_study.weather(folder, station)[0].sum() > 0
    assert history_sites.weather_share(raw, station) == [1.0, 1.0]
    """
)


def test_replay_entry_points_run_without_optional_dependencies(tmp_path):
    done = subprocess.run(
        [sys.executable, "-B", "-c", SCRIPT, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert done.returncode == 0, done.stderr
