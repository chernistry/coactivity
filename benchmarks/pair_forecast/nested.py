"""Whether one gauge lies downstream of another, from USGS NLDI navigation.

Different hydrologic unit codes do not show that two gauges are on separate
rivers. The navigation follows the main stem downstream of a gauge, so it
finds nesting and not a shared confluence further down.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path
import urllib.error
import urllib.request

NAVIGATE = "https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-{}/navigation/DM/nwissite"
DISTANCE_KM = 9999  # the largest distance the service accepts


def get(url):
    """The parsed response, or None when the service does not know the gauge."""
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    try:
        with urllib.request.urlopen(request, timeout=90) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def downstream(site, fetch=get):
    body = fetch(f"{NAVIGATE.format(site)}?distance={DISTANCE_KM}&f=json")
    if body is None:
        return None
    return {f["properties"]["identifier"].removeprefix("USGS-") for f in body["features"]}


def relation(a, b, fetch=get):
    """Return "nested", "separate" or "unknown" for two gauge numbers."""
    below_a, below_b = downstream(a, fetch), downstream(b, fetch)
    if (below_a is not None and b in below_a) or (below_b is not None and a in below_b):
        return "nested"
    return "unknown" if below_a is None or below_b is None else "separate"


def main():
    parser = argparse.ArgumentParser(description="Report nested gauges in site manifests.")
    parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    seen = {}

    def fetch(url):
        if url not in seen:
            seen[url] = get(url)
        return seen[url]

    for path in args.manifests:
        pairs = []
        for part in json.loads(path.read_text(encoding="utf-8"))["rivers"].values():
            chosen = part["chosen"]
            rows = chosen.values() if isinstance(chosen, dict) else chosen
            pairs.extend(row["pair"] for row in rows)
        for pair in pairs:
            status = relation(*pair, fetch)
            if status != "separate":
                print(path.name, status, "within pair", *pair)
        for first, second in combinations(pairs, 2):
            if any(relation(a, b, fetch) == "nested" for a in first for b in second):
                print(path.name, "nested across pairs", "-".join(first), "-".join(second))


if __name__ == "__main__":
    main()
