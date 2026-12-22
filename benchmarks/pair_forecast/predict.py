"""Replay one pair forecast from a local JSON document. No model downloads."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coactivity.forecast import forecast_next, read_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("model", type=Path)
    args = p.parse_args()
    payload = json.loads(args.input.read_bytes())
    result = forecast_next(model=read_model(args.model), **payload)
    print(json.dumps(result.to_dict(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
