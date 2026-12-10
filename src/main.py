"""CLI entrypoint for seeding, training, scoring, and evaluation."""

from __future__ import annotations

import argparse
from src.config import get_config
from src.data.db import init_sqlite_schema


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(description="Churn Decision Engine CLI")
    parser.add_argument("--seed", action="store_true", help="Initialize DB schema and seed synthetic B2B data")
    parser.add_argument("--train", action="store_true", help="Run model training pipeline")
    parser.add_argument("--score", action="store_true", help="Run batch churn scoring")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate saved model artifacts")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute requested CLI action."""
    args = build_parser().parse_args(argv)
    config = get_config()

    if args.seed:
        init_sqlite_schema(config.db_path)
        print(f"Initialized SQLite schema at {config.db_path}")
        return 0
    if args.train:
        print("Training pipeline placeholder: implement in Phase 2.")
        return 0
    if args.score:
        print("Batch scoring placeholder: implement in Phase 2.")
        return 0
    if args.evaluate:
        print("Evaluation placeholder: implement in Phase 2.")
        return 0

    build_parser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
