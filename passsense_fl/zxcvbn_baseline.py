"""Aggregate zxcvbn baseline evaluation without writing input records to disk."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from zxcvbn import zxcvbn

from .data import read_approved_lines
from .vocab import Vocabulary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate zxcvbn on an approved held-out corpus")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/zxcvbn_summary.json"))
    args = parser.parse_args()
    values = read_approved_lines(args.input, Vocabulary())
    if not values:
        raise ValueError("The approved input produced zero valid records")
    log10_guesses = [float(zxcvbn(value)["guesses_log10"]) for value in values]
    budgets = [3, 6, 9, 12]
    summary = {
        "input_count": len(values),
        "mean_log10_guesses": sum(log10_guesses) / len(log10_guesses),
        "fraction_within_guess_budget": {
            f"1e{budget}": sum(score <= budget for score in log10_guesses) / len(log10_guesses)
            for budget in budgets
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
