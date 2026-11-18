#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Score an existing evaluation log with custom scorers.

Usage:
    uv run score-log <log_file> <scorer_names> [options]

Examples:
    uv run score-log logs/my_log.eval behavior
    uv run score-log logs/my_log.eval behavior,user_classification
    uv run score-log logs/my_log.eval quality -o logs/rescored.eval
    uv run score-log logs/my_log.eval behavior --judge-model openai/gpt-4.1-mini
"""

import argparse
import sys
from pathlib import Path

from inspect_ai import score
from inspect_ai.log import read_eval_log, write_eval_log

from humanlike_behavior_eval.scorers import create_scorers, parse_scorers_arg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score an existing evaluation log with custom scorers"
    )
    parser.add_argument("log_file", help="Path to the eval log file")
    parser.add_argument(
        "scorers",
        help="Comma-separated scorer names (behavior, quality, user_classification)",
    )
    parser.add_argument(
        "-o", "--output", help="Output file (default: overwrites input file)"
    )
    parser.add_argument(
        "--judge-model",
        default="openai/gpt-5.2",
        help="Judge model to use (default: openai/gpt-5.2)",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Disable caching for model calls"
    )
    parser.add_argument(
        "--action",
        choices=["append", "overwrite"],
        default="append",
        help="How to handle existing scores (default: append)",
    )
    parser.add_argument(
        "--max-connections",
        type=int,
        default=None,
        metavar="N",
        help="Max concurrent API connections per scorer (default: inspect_ai default of 10)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Limit scoring to N samples (use with --offset for chunked scoring)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=None,
        metavar="N",
        help="Skip the first N samples before scoring",
    )

    args = parser.parse_args()

    # Validate log file exists
    log_path = Path(args.log_file)
    if not log_path.exists():
        print(f"Error: Log file not found: {args.log_file}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading log from: {args.log_file}")
    log = read_eval_log(args.log_file)
    assert log.samples is not None, f"Log file has no samples: {args.log_file}"
    print(f"Loaded {len(log.samples)} samples")

    # Apply --offset and --limit
    assert log.samples is not None
    if args.offset is not None:
        log.samples = log.samples[args.offset :]
        print(f"Skipped first {args.offset} samples")
    if args.limit is not None:
        log.samples = log.samples[: args.limit]
        print(f"Limited to {len(log.samples)} samples")

    # Configure scorers
    print(f"Configuring scorers: {args.scorers}")
    cache = not args.no_cache
    scorer_config = parse_scorers_arg(
        args.scorers,
        judge_model=args.judge_model,
        cache=cache,
        max_connections=args.max_connections,
    )
    scorers = create_scorers(scorer_config)

    if not scorers:
        print("Error: No valid scorers configured", file=sys.stderr)
        sys.exit(1)

    # Score the log
    print("Scoring samples...")
    scored_log = score(log=log, scorers=scorers, action=args.action)

    # Write output
    output_path = args.output if args.output else args.log_file
    print(f"Writing scored log to: {output_path}")
    write_eval_log(scored_log, output_path)

    print("Scoring complete!")


if __name__ == "__main__":
    main()
