"""Offline event analytics command line, sharing the public Python pipeline."""
import argparse
import json
import sys

from coactivity.ingest import _unique_object, read_csv, read_jsonl
from coactivity.pipeline import analyze_events, load_manifest, replay_manifest
from coactivity.schema import ContractError


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ContractError("invalid_command_arguments")


def demo_rows():
    return [dict(event_id=f"incident-{day}-{actor}", actor_id=actor,
                 event_time=f"2031-02-0{day}T10:0{minute}:00Z",
                 observed_time=f"2031-02-0{day}T11:00:00Z", event_type="acknowledge",
                 object_id=f"alert-{day}", episode_id=f"incident-{day}",
                 layer="ops", source_system="synthetic")
            for day in (1, 2, 3) for actor, minute in (("dispatch", 0), ("queue", 4))]


def _document(path, kind):
    if path == "-":
        data = sys.stdin.buffer.read(8 * 1024 * 1024 + 1)
    else:
        with open(path, "rb") as stream:
            data = stream.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise ContractError(f"{kind}_document_too_large")
    try:
        document = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise ContractError(f"invalid_{kind}_json") from None
    return document


def _coverage(path):
    from coactivity.coverage import coverage_run
    document = _document(path, "coverage")
    if not isinstance(document, dict) or set(document) != {"actors", "episodes"}:
        raise ContractError("expected_public_coverage_document")
    return coverage_run(**document).to_dict()


def _forecast(path, method, calibration_path=None, model_path=None, place=None, rule=None):
    from coactivity.boost import forecast_boosted
    from coactivity.online import forecast_online

    if calibration_path is not None and (method != "rare" or calibration_path == "-"):
        raise ContractError("expected_rare_calibration_file")
    fitted = method in ("all_signals", "continuation")
    if fitted != (model_path is not None) or model_path == "-":
        raise ContractError("expected_channel_model_file")
    if place is not None and not fitted:
        raise ContractError("place_requires_channel_model")
    if rule is not None and method != "continuation":
        raise ContractError("rule_requires_continuation_model")
    doc = _document(path, "forecast")
    if not isinstance(doc, dict) or set(doc) != {"actors", "episodes", "as_of"}:
        raise ContractError("expected_public_forecast_document")
    if fitted:
        if method == "all_signals":
            from coactivity.channels import ChannelModel as Model, forecast_channels as predict
        else:
            from coactivity.continuation import ContinuationModel as Model, forecast_continuation as predict

        data = _document(model_path, "model")
        try:
            model = Model(**data)
        except TypeError:
            raise ContractError("invalid_channel_model") from None
        return predict(**doc, model=model, place=place, **({"rule": rule} if rule else {})).to_dict()
    if method == "rare":
        from coactivity.rare import RareCalibration, forecast_rare

        mapping = None
        if calibration_path is not None:
            data = _document(calibration_path, "calibration")
            try:
                mapping = RareCalibration(**data)
            except TypeError:
                raise ContractError("invalid_rare_calibration") from None
        return forecast_rare(**doc, calibration=mapping).to_dict()
    if method == "boosted":
        return forecast_boosted(**doc).to_dict()
    return forecast_online(method=method, **doc).to_dict()


def main(argv=None):
    parser = _Parser(prog="coactivity", description="Explore recurring event patterns with explicit statistical assumptions. Offline; no telemetry.")
    commands = parser.add_subparsers(dest="command", required=True)
    coverage = commands.add_parser("coverage", help="bound pair presence and order from public JSON")
    coverage.add_argument("input")
    forecast = commands.add_parser("forecast", help="experimental joint forecast for non-personal process signals")
    forecast.add_argument("input", help="public JSON with 64 completed windows, or - for stdin")
    forecast.add_argument("--method", choices=("mixture", "changepoint", "history", "boosted", "rare", "all_signals", "continuation"),
                          default="mixture", help="use rare only for low-incidence processes, all_signals or continuation with --model")
    forecast.add_argument("--calibration", help="data-only JSON fitted for the rare method")
    forecast.add_argument("--model", help="data-only JSON from fit_channels or fit_continuation")
    forecast.add_argument("--place", help="fitted place to forecast, optional if the model holds one")
    forecast.add_argument("--rule", choices=("peers", "simple"), help="repeat rule of the continuation method, default peers")
    analyze = commands.add_parser("analyze", help="analyze local CSV or JSONL")
    analyze.add_argument("input")
    analyze.add_argument("--output", required=True)
    analyze.add_argument("--mapping", default="{}", help="JSON canonical-to-input column map")
    analyze.add_argument("--window-seconds", type=float, default=300)
    analyze.add_argument("--min-support", type=int, default=2)
    analyze.add_argument("--seed", type=int, default=7)
    analyze.add_argument("--max-rows", type=int, default=1_000_000)
    demo = commands.add_parser("demo", help="run invented service incidents")
    demo.add_argument("--output", required=True)
    replay = commands.add_parser("replay", help="verify a local accepted-event manifest")
    replay.add_argument("manifest")
    try:
        args = parser.parse_args(argv)
        if args.command == "forecast":
            result = _forecast(args.input, args.method, args.calibration, args.model, args.place, args.rule)
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return 0
        if args.command == "coverage":
            print(json.dumps(_coverage(args.input), sort_keys=True))
            return 0
        if args.command == "replay":
            bundle = replay_manifest(load_manifest(args.manifest))
            print(json.dumps({"verified": True, "results": len(bundle.results)}))
            return 0
        if args.command == "demo":
            bundle = analyze_events(demo_rows())
        else:
            if args.input.endswith(".csv"):
                reader = read_csv
            elif args.input.endswith(".jsonl"):
                reader = read_jsonl
            else:
                raise ContractError("expected_csv_or_jsonl")
            try:
                mapping = json.loads(args.mapping, object_pairs_hook=_unique_object)
            except (ValueError, RecursionError):
                raise ContractError("invalid_column_mapping_json") from None
            ingestion = reader(args.input, column_mapping=mapping, max_rows=args.max_rows)
            bundle = analyze_events(ingestion, window_seconds=args.window_seconds,
                                    min_support=args.min_support, seed=args.seed, max_rows=args.max_rows)
        receipt = bundle.write(args.output)
        receipt.update(accepted_events=len(bundle.ingestion.events), rejected_rows=len(bundle.ingestion.rejected),
                       candidate_pairs=len(bundle.candidates.pairs), results=len(bundle.results), warnings=bundle.ingestion.warnings)
        print(json.dumps(receipt, sort_keys=True))
        return 0
    except ContractError as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 2
    except OSError:
        print(json.dumps({"error": "local_io_failed"}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
