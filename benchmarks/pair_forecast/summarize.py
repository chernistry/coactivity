"""Extract aggregate research receipts from a complete offline run."""

import argparse
import json
from pathlib import Path


def compact(value):
    """Omit optimizer state, fitted parameters, artifact digests and long tables."""
    if isinstance(value, dict):
        return {
            key: compact(item)
            for key, item in value.items()
            if key
            not in {
                "fit",
                "training",
                "model_digest",
                "reliability",
                "brier_by_year",
                "by_regime",
                "brier_by_site",
            }
        }
    if isinstance(value, list):
        return [compact(item) for item in value]
    return value


def summarize(directory):
    report = {}
    for name in (
        "scores",
        "missingness",
        "public",
        "local",
        "comparison",
        "components",
    ):
        result = json.loads((directory / f"{name}.json").read_text())
        if name == "comparison":
            result.pop("models", None)
            models = result["test"]
            result["macro_brier"] = {
                arm: sum(case["models"][arm]["brier"] for case in models.values())
                / len(models)
                for arm in next(iter(models.values()))["models"]
            }
        report[name] = compact(result)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(summarize(args.directory), sort_keys=True, indent=2, allow_nan=False)
    )
