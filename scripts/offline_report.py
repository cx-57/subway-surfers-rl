"""Summarize saved logs and optionally regression-check current RL encoding offline."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.offline import build_report, compare_replay, markdown_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Saved log files or folders (recursive)")
    parser.add_argument("--output", required=True, type=Path, help="New folder for JSON and Markdown reports")
    parser.add_argument("--replay-encoder", action="store_true", help="Encode saved states; no detector inference")
    parser.add_argument("--baseline", type=Path, help="Prior report.json for exact encoder regression comparison")
    parser.add_argument("--max-age", type=float, default=.5, help="Stale observation threshold in seconds")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new folder to preserve previous reports")
    if args.baseline and not args.replay_encoder:
        parser.error("--baseline requires --replay-encoder")
    try:
        report = build_report(args.inputs, args.replay_encoder, args.max_age)
        if args.baseline:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
            report["baseline"] = str(args.baseline.resolve())
            report["errors"].extend(compare_replay(report, baseline))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output / "report.md").write_text(markdown_report(report), encoding="utf-8")
    empty = sum(source["status"] == "empty" for source in report["sources"])
    print(f"{len(report['sources'])} sources; {empty} empty; {len(report['errors'])} failed checks. {args.output / 'report.md'}")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
