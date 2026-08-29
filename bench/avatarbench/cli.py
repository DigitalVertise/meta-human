"""Command line entry point: ``python -m avatarbench run``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from .catalog import load
from .discovery import discover
from .engine import Engine, EngineConfig
from .journal import Journal
from .models import Candidate, Record, Tier
from .report import render
from .runners import RunContext

BENCH_ROOT = Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="avatarbench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="evaluate every candidate and write RESULTS.md")
    run.add_argument("--catalog", type=Path, default=BENCH_ROOT / "candidates.json")
    run.add_argument("--portrait", type=Path, default=BENCH_ROOT / "inputs" / "portrait_en.png")
    run.add_argument("--audio", type=Path, default=BENCH_ROOT / "inputs" / "speech_en.wav")
    run.add_argument(
        "--driving-video",
        type=Path,
        default=BENCH_ROOT / "inputs" / "driving_en.mp4",
        help="idle clip for models that inpaint a mouth instead of animating a still",
    )
    run.add_argument("--out", type=Path, default=BENCH_ROOT / "results")
    run.add_argument("--language", default="en")
    run.add_argument(
        "--start-tier",
        default=Tier.T3_SELFHOST.value,
        choices=[tier.value for tier in Tier],
        help="strongest tier to attempt; the engine demotes from here",
    )
    run.add_argument("--deadline-s", type=float, default=None)
    run.add_argument("--offline", action="store_true", help="skip every network tier")
    run.add_argument("--discover", action="store_true", help="add trending Hub candidates")
    run.add_argument("--no-quality-metrics", action="store_true")

    discovery = subparsers.add_parser("discover", help="list newer permissive candidates")
    discovery.add_argument("--catalog", type=Path, default=BENCH_ROOT / "candidates.json")
    discovery.add_argument("--limit", type=int, default=10)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "discover":
        return _discover(args)
    return _run(args)


def _discover(args: argparse.Namespace) -> int:
    candidates, _ = load(args.catalog)
    found = discover([candidate.hf_repo for candidate in candidates], limit=args.limit)
    for candidate in found:
        print(f"{candidate.hf_repo}\t{candidate.license}\t{candidate.notes}")
    if not found:
        print("no new permissively licensed candidates found", file=sys.stderr)
    return 0


def _run(args: argparse.Namespace) -> int:
    candidates, excluded = load(args.catalog)
    if args.discover and not args.offline:
        candidates = candidates + discover([item.hf_repo for item in candidates])

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = RunContext(
        portrait=args.portrait,
        audio=args.audio,
        driving_video=args.driving_video,
        out_dir=out_dir / "artifacts",
        language=args.language,
        offline=args.offline,
    )
    engine = Engine(
        ctx=ctx,
        journal=Journal(out_dir / "journal.jsonl"),
        config=EngineConfig(
            deadline_s=args.deadline_s,
            start_tier=Tier(args.start_tier),
            compute_quality_metrics=not args.no_quality_metrics,
        ),
    )

    records: List[Record] = engine.evaluate_all(candidates)
    _write(out_dir, candidates, records, excluded)
    print(f"wrote {out_dir / 'RESULTS.md'}")
    for record in records:
        print(f"  {record.candidate_id}: {record.tier.value} ok={record.ok}")
    return 0


def _write(out_dir: Path, candidates: Sequence[Candidate], records: Sequence[Record], excluded) -> None:
    (out_dir / "RESULTS.md").write_text(render(candidates, records, excluded), encoding="utf-8")
    (out_dir / "records.json").write_text(
        json.dumps(
            [
                {
                    "candidate_id": record.candidate_id,
                    "tier": record.tier.value,
                    "ok": record.ok,
                    "confidence": record.confidence,
                    "artifact": record.artifact,
                    "attempts": record.attempts,
                    "demotions": record.demotions,
                    "metrics": {
                        key: value
                        for key, value in vars(record.metrics).items()
                        if key != "unavailable"
                    },
                    "unavailable": record.metrics.unavailable,
                }
                for record in records
            ],
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
