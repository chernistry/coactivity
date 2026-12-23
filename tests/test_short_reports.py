"""Check archived support, paired decisions and simulation oracles without network access."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
RESULTS = RESEARCH / "short-results"
METHODS = ("all_signals", "continuation")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_new_panel_is_disjoint_and_bound_to_inputs():
    previous = set()
    panel = read(RESEARCH / "short-sites.json")
    for key in ("history", "channel"):
        path = RESEARCH / f"{key}-sites.json"
        selection = read(path)
        order = "first" if key == "history" else "second"
        assert panel[f"{order}_selection_sha256"] == sha(path)
        assert panel["catalogs"] == selection["catalogs"]
        for row in selection["weather"].values():
            previous.update(row["chosen"])
        for row in selection["rivers"].values():
            pairs = row["chosen"]
            for pair in pairs.values() if key == "history" else pairs:
                previous.update(pair["pair"])
    public = read(RESULTS / "public.json")
    assert public["protocol"]["sites_sha256"] == sha(RESEARCH / "short-sites.json")
    for scenario in (public, read(RESULTS / "simulation.json")):
        for filename, digest in scenario["protocol"]["code_sha256"].items():
            folder = (
                "coactivity"
                if filename in ("channels.py", "continuation.py")
                else "benchmarks/pair_forecast"
            )
            assert sha(ROOT / folder / filename) == digest
    expected = {"weather": {}, "rivers": {}}
    for row in panel["weather"].values():
        chosen = [r for r in row["log"] if r["status"] == "chosen"]
        assert row["chosen"] == [r["station"] for r in chosen]
        for station in chosen:
            name = station["station"]
            assert name not in previous
            previous.add(name)
            expected["weather"][name] = [station["file_sha256"]]
    for row in panel["rivers"].values():
        assert row["chosen"] == [r for r in row["log"] if r["status"] == "chosen"]
        for pair in row["chosen"]:
            for station in pair["pair"]:
                assert station not in previous
                previous.add(station)
            expected["rivers"]["-".join(pair["pair"])] = pair["file_sha256"]
    for domain, files in expected.items():
        assert files == {
            k: r["file_sha256"] for k, r in public[domain]["series"].items()
        }


def test_calibration_counts_and_decision():
    report = read(RESULTS / "public.json")
    for domain in ("weather", "rivers"):
        data = report[domain]
        rows = list(data["series"].values())
        assert all(
            sum(r[k] for k in ("scored", "unresolved", "abstained", "thin")) == 2192
            for r in rows
        )
        assert sum(r["scored"] for r in rows) == data["all_days"]["days"]
        assert data["warm"].get("changed", 0) == 0
        for part in ("after_unknown", "after_absence", "no_exposure"):
            assert data[part].get("changed", 0) == 0
        cold = data["cold"]
        for field in ("observed", "changed", "days"):
            assert cold[field] == sum(r["cold"].get(field, 0) for r in rows)
            assert cold[field] == sum(
                data[k].get(field, 0)
                for k in ("after_event", "after_absence", "after_unknown")
            )
            assert data["all_days"][field] == cold[field] + data["warm"].get(field, 0)
        for model in METHODS:
            assert sum(
                r["cold"][model]["expected"] for r in rows if r["cold"]["days"]
            ) == pytest.approx(cold[model]["expected"])
            for metric in ("brier", "logloss", "ece"):
                value = sum(
                    r["cold"]["days"] * r["cold"][model][metric]
                    for r in rows
                    if r["cold"]["days"]
                )
                if metric == "ece":
                    value = sum(abs(b[3] - b[4]) for b in cold[model]["bins"])
                assert value / cold["days"] == pytest.approx(
                    cold[model][metric], abs=1e-8
                )
        for k in ("brier_95", "logloss_95", "logloss_99"):
            metric = k.split("_")[0]
            assert cold["difference"][k][0] == pytest.approx(
                cold[METHODS[1]][metric] - cold[METHODS[0]][metric], abs=1e-8
            )
    main = report["rivers"]["cold"]
    thresholds = main["difference"]
    adverse = report["weather"]["cold"]["difference"]
    errors = [abs(main[m]["expected"] - main["observed"]) for m in METHODS]
    assert report["checks"] == {
        "logloss": thresholds["logloss_99"][2] < 0,
        "brier": thresholds["brier_95"][2] < 0,
        "absolute_gap": errors[1] < errors[0],
        "weather": max(adverse[m][1] for m in ("logloss_95", "brier_95")) <= 0,
    }


def test_simulation_totals():
    trials = read(RESULTS / "simulation.json")["scenarios"]
    assert len(trials) == 9
    for row in trials.values():
        assert row["groups"] == 6 and row["streams"] == 60
        for key in ("cold", "zero_year", "all_days"):
            section = row[key]
            if not section["days"]:
                assert section["changed"] == 0
                continue
            groups = np.array(section["groups"])
            assert groups.shape == (6, 9)
            n, changes, truth, *sums = groups.sum(axis=0)
            assert n == section["days"] and changes == section["changed"]
            assert truth == pytest.approx(section["true_mass"])
            for name, (mass, kl, mse) in zip(METHODS, (sums[:3], sums[3:])):
                assert mass == pytest.approx(section[name]["expected"])
                assert kl / n == pytest.approx(section[name]["excess_logloss"])
                assert mse / n == pytest.approx(section[name]["excess_brier"])
