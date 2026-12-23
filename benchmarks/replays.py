"""Repeat the stored studies and record which sources reproduce each report.

    python -m benchmarks.replays --archives DATA --out NEW_FOLDER [--only NAME ...]

Reports in research/ are never edited. They keep the digests of the sources
that first made them. When a source changes later, this script runs the study
again on the same inputs. If the new report equals the stored one in everything
except source digests and library versions, research/replays.json gets a record
with the digest of the stored report and of every repository file the study
imports. The tests compare those records with the current files exactly, so a
changed source needs a new replay.
"""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RESEARCH, RECORDS = ROOT / "research", ROOT / "research/replays.json"
FORECAST = "benchmarks/pair_forecast"
COMMUNITY = "benchmarks/community_selection/study.py"
PANELS = ("weather.json", "rivers.json", "selection.json")

# name: (script, arguments with {data} and {out}, folder in research/, reports).
# Stages of one study are separated by a semicolon.
STUDIES = {
    "history-public": (
        f"{FORECAST}/history_study.py",
        "public --sites research/history-sites.json --weather {data}/history "
        "--rivers {data}/rivers/confirmation --workers 2 --out {out}",
        "history-results",
        PANELS,
    ),
    "history-simulation": (
        f"{FORECAST}/history_study.py",
        "simulation --workers 2 --out {out}",
        "history-results",
        ("simulation.json",),
    ),
    "channel-public": (
        f"{FORECAST}/channel_study.py",
        "public --sites research/channel-sites.json --weather {data}/channels/weather "
        "--rivers {data}/channels/rivers --workers 2 --out {out}",
        "channel-results",
        PANELS,
    ),
    "channel-simulation": (
        f"{FORECAST}/channel_study.py",
        "simulation --workers 2 --out {out}",
        "channel-results",
        ("simulation.json",),
    ),
    "short-public": (
        f"{FORECAST}/short_study.py",
        "public --data {data}/short --workers 2 --out {out}",
        "short-results",
        ("public.json",),
    ),
    "short-simulation": (
        f"{FORECAST}/short_study.py",
        "simulation --workers 2 --out {out}",
        "short-results",
        ("simulation.json",),
    ),
    "repeat-screen": (
        f"{FORECAST}/repeat_screen.py",
        "--archives {data} --third {data}/short --out {out}/development.json",
        "repeat-results",
        ("development.json",),
    ),
    "repeat-public": (
        f"{FORECAST}/repeat_confirm.py",
        "public --data {data}/fourth --workers 2 --out {out}",
        "repeat-results",
        ("public.json",),
    ),
    "repeat-simulation": (
        f"{FORECAST}/repeat_confirm.py",
        "simulation --workers 2 --out {out}",
        "repeat-results",
        ("simulation.json",),
    ),
    "community": (
        COMMUNITY,
        "development {out}/development.json ; holdout {out}/holdout.json --receipt {out}/development.json",
        "community-selection-results",
        ("development.json", "holdout.json"),
    ),
    "onset": (
        "benchmarks/onset_feedback/study.py",
        "--archive {data}/onset/climateshift75.zip --sites research/onset-sites.json --out {out}",
        "onset-results",
        ("public.json",),
    ),
    "fresh-rivers": (
        "benchmarks/fresh_rivers/river_study.py",
        "--data {data}/fresh-rivers --out {out}",
        "fresh-river-results",
        ("public.json",),
    ),
    "earlier-panels": (
        f"{FORECAST}/earlier_panels.py",
        "--archives {data} --out {out}",
        "fresh-river-results",
        ("earlier-panels.json",),
    ),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def imported(path):
    """Repository files named by the import statements of one file.

    The package's __init__.py and _version.py are left out. Names have to come
    from the module that defines them.
    """
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            folder, names = None, [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            folder = path.parents[node.level - 1] if node.level else None
            stem = node.module or ""
            names = [stem, *(f"{stem}.{a.name}".strip(".") for a in node.names)]
            if stem == "coactivity" and not all((ROOT / f"coactivity/{a.name}.py").exists() for a in node.names):
                raise ValueError(f"{path}: import from the defining module, not from the package")
        else:
            continue
        for name in filter(None, names):
            for base in [folder] if folder else [path.parent, ROOT]:
                found = base.joinpath(*name.split(".")).with_suffix(".py")
                if found.exists() and found.name != "_version.py":
                    yield found


def sources(script):
    """Digest of every repository file a study uses, by path, from the import statements."""
    found, queue = set(), [Path(script).resolve()]
    while queue:
        path = queue.pop()
        if path not in found:
            found.add(path)
            queue.extend(imported(path))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(found)}


def stored():
    return json.loads(RECORDS.read_text(encoding="utf-8")) if RECORDS.exists() else {}


def content(path):
    """A report without source digests and library versions."""
    body = json.loads(path.read_text(encoding="utf-8"))
    for key in ("source_sha256", "development_sha256"):
        body.pop(key, None)
    for part in (body, *(v for v in body.values() if isinstance(v, dict))):
        for key in ("code_sha256", "versions"):
            part.get("protocol", {}).pop(key, None)
    return body


def replay(name, data, out):
    script, arguments, folder, reports = STUDIES[name]
    before = sources(ROOT / script)
    target = out / name
    target.mkdir(parents=True)
    module = script.removesuffix(".py").replace("/", ".")
    command = [sys.executable, "-B", *(["-m", module] if script == COMMUNITY else [script])]
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    for stage, part in enumerate(arguments.split(" ; ")):
        words = [w.format(data=data, out=target) for w in part.split()]
        done = subprocess.run([*command, *words], cwd=ROOT, env=env, capture_output=True, text=True)
        log = target / f"stage{stage}.log"
        log.write_text(done.stdout + done.stderr, encoding="utf-8")
        if done.returncode:
            raise RuntimeError(f"{name} failed, see {log}")
    if sources(ROOT / script) != before:
        raise RuntimeError(f"{name}: a source changed during the replay")
    records = {}
    for report in reports:
        old = RESEARCH / folder / report
        if content(old) != content(target / report):
            raise RuntimeError(f"{name}: {report} differs from the stored report")
        records[f"{folder}/{report}"] = dict(
            report_sha256=sha(old), script=script, python=platform.python_version(), source_sha256=before
        )
    print(name, "equals the stored report" + "s" * (len(reports) > 1), flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archives", type=Path, required=True, help="folder with the preserved inputs")
    parser.add_argument("--out", type=Path, required=True, help="new folder for the regenerated reports")
    parser.add_argument("--only", nargs="+", choices=STUDIES, default=list(STUDIES))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    data, out = args.archives.resolve(), args.out.resolve()
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(replay, name, data, out) for name in args.only]
    records = stored()
    for job in jobs:
        if job.exception() is None:
            records.update(job.result())
    RECORDS.write_text(json.dumps(dict(sorted(records.items())), indent=1) + "\n", encoding="utf-8")
    failed = [str(job.exception()) for job in jobs if job.exception() is not None]
    if failed:
        raise SystemExit("\n".join(failed))


if __name__ == "__main__":
    main()
