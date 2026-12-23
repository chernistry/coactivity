"""Screen 30 repeat estimators on previously used panels. Never open the fourth here."""

import argparse
from datetime import timedelta, datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from coactivity import channels, continuation
from history_data import STARTS, MONTH
from history_study import losses, write
from short_study import series, YEARS, weather, river, file_hash

IDS = [f"G{g}E{e}" for g in range(1, 7) for e in range(1, 6)]


def alternatives(counts, site, p):
    """Only called after a confirmed joint event in an eligible cold month."""
    c = counts[site]
    peers = [v for j, v in enumerate(counts) if j != site and v.opportunities]
    result = np.tile(p, (len(IDS), 1))
    if len(peers) < 2 or sum(sum(v.hits) for v in counts) > 0.05 * sum(
        sum(v.days) for v in counts
    ):
        return result
    n = np.array([v.opportunities for v in peers])
    k = np.array([v.repeats for v in peers])
    total, successes = n.sum(), k.sum()
    r = (successes + 0.5) / (total + 1)
    if total < 20 or r < 1 / 3:
        return result
    rates = (k + 0.5) / (n + 1)
    freq = successes / total
    z = 1.96
    lower = (
        freq
        + z * z / (2 * total)
        - z * np.sqrt((freq * (1 - freq) + z * z / (4 * total)) / total)
    ) / (1 + z * z / total)
    big = n.argmax()
    remaining = total - n[big]
    checks = [
        True,
        lower > 1 / 3,
        np.median(rates) > 1 / 3,
        remaining >= 20 and (successes - k[big] + 0.5) / (remaining + 1) > 1 / 3,
        np.sum((n >= 3) & (k >= 0.4 * n)) >= 5,
        total >= 50 and freq >= 0.5,
    ]
    cap = np.minimum(n, 10)
    capped = (np.sum(k / n * cap) + 0.5) / (cap.sum() + 1)
    strength = np.clip(r * (1 - r) / max(np.var(rates), 1e-12) - 1, 2, 32)

    def shrink(weight, center):
        return (c.repeats + weight * center) / (c.opportunities + weight)

    pooled = shrink(8, r)
    mixed = expit(0.75 * logit(pooled) + 0.25 * logit(np.clip(p, 1e-12, 1 - 1e-12)))
    estimates = (r, pooled, mixed, shrink(8, capped), shrink(strength, r))
    for g, ok in enumerate(checks):
        if ok:
            for e, value in enumerate(estimates):
                result[5 * g + e] = value
    return result


def evaluate(data):
    totals = np.zeros((len(IDS) + 1, 4))
    for year in YEARS:
        lo, cut, end = STARTS[year - 2001 : year - 1998]
        stamp = datetime(year, 1, 1, tzinfo=timezone.utc)
        start = stamp - timedelta(days=int(cut - lo + 64))
        train = {
            name: dict(start=start, a=s["a"][lo - 64 : cut], b=s["b"][lo - 64 : cut])
            for name, s in data.items()
            if s["usable"][lo:cut].sum() >= 180
        }
        if not train:
            continue
        model = continuation.fit_continuation(train, as_of=stamp)
        for i, c in enumerate(model.counts):
            s = data[c.name]
            rows = np.flatnonzero(s["usable"][cut:end]) + cut
            rows = rows[np.asarray(c.hits)[MONTH[rows] - 1] == 0]
            if not rows.size:
                continue
            y = s["y"][rows]
            u = channels._inputs(
                *(
                    channels._contexts(s[k][cut - 64 : end])[rows - cut + 64]
                    for k in ("a", "b")
                )
            )
            p = channels._probability(
                model.base.places[i], rows * (timedelta(days=1) / channels._YEAR), u
            )
            mask = (np.asarray(c.days)[MONTH[rows] - 1] >= 14) & (s["y"][rows - 1] == 1)
            matrix = np.tile(p, (len(totals), 1))
            if mask.any():
                matrix[1:, mask] = alternatives(model.counts, i, p[mask])
            loss, brier = losses(y, matrix)
            totals += np.column_stack(
                [
                    np.full(len(totals), len(rows)),
                    (matrix != p).sum(1),
                    loss.sum(1),
                    brier.sum(1),
                ]
            )
    return totals


def screen(root, archive, third):
    report = {}
    for prefix in ("history", "channel", "short"):
        file = root / f"{prefix}-sites.json"
        sites = json.loads(file.read_text())
        folders = {
            "history": (archive / "history", archive / "rivers/confirmation"),
            "channel": (archive / "channels/weather", archive / "channels/rivers"),
            "short": (third / "weather", third / "rivers"),
        }
        w, r = folders[prefix]
        jobs = {"weather": [], "rivers": [{}]}
        for part in sites["weather"].values():
            members = {}
            for rec in part["log"]:
                if rec["status"] == "chosen":
                    key = rec["station"]
                    if file_hash(w / f"{key}.dly") != rec["file_sha256"]:
                        raise ValueError("Weather archive mismatch")
                    members[key] = series(*weather(w, key))
            jobs["weather"].append(members)
        for part in sites["rivers"].values():
            entries = (
                [part["chosen"]["confirmation"]]
                if prefix == "history"
                else part["chosen"]
            )
            for rec in entries:
                pair = rec["pair"]
                if [file_hash(r / f"{s}.rdb") for s in pair] != rec["file_sha256"]:
                    raise ValueError("River archive mismatch")
                jobs["rivers"][0]["-".join(pair)] = series(*river(r, pair))
        report[prefix] = {"manifest": file_hash(file)}
        for kind, groups in jobs.items():
            scores = sum(evaluate(g) for g in groups)
            report[prefix][kind] = {
                name: dict(days=int(n), changed=int(ch), logloss=ll / n, brier=b / n)
                for name, (n, ch, ll, b) in zip(["direct", *IDS], scores)
            }
        print(prefix, "complete", flush=True)
    return report


def ranking(report):
    ranked = []
    for name in IDS:
        ratios = []
        for block in report.values():
            rows = block["rivers"]
            if (
                block["weather"][name]["changed"]
                or rows[name]["brier"] >= rows["direct"]["brier"]
            ):
                break
            ratios.append(rows[name]["logloss"] / rows["direct"]["logloss"])
        if len(ratios) == len(report) and max(ratios) < 1:
            ranked.append((max(ratios), sum(ratios) / len(ratios), name))
    return sorted(ranked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", type=Path, default=Path("research"))
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--third", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = screen(args.research, args.archives, args.third)
    ranked = ranking(data)
    selected = ranked[0][2] if ranked else "direct"
    print("selected", selected, "eligible", len(ranked))
    write(
        args.out,
        dict(
            selected=selected,
            ranking=ranked,
            panels=data,
            screen_sha256=file_hash(Path(__file__)),
        ),
    )
