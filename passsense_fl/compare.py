"""Create aggregate-only charts for a PassSense model comparison.

The held-out corpus is read only to calculate aggregate results. Password text is
never written to the JSON summary, plot labels, or console output.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from .api import LstmScorer, _zxcvbn_score
from .data import read_approved_lines
from .vocab import Vocabulary


MODEL_NAMES = ("zxcvbn", "centralized_lstm", "federated_lstm")


def _plotting():
    """Load the optional plotting dependency only when a chart is requested."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError("Chart generation requires matplotlib; install the project dependencies") from exc
    return plt


def _load_history(path: Path | None) -> list[dict[str, float | int]]:
    if path is None or not path.is_file():
        return []
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, list):
        raise ValueError(f"Metrics file must contain a JSON list: {path}")
    return loaded


def _risk_bands(values: list[float]) -> list[int]:
    """Return decile bands where 0 is most predictable (highest relative risk)."""
    if not values:
        return []
    bands = [0] * len(values)
    for position, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        bands[index] = min(9, (position * 10) // len(values))
    return bands


def _band_counts(bands: list[int]) -> list[int]:
    return [bands.count(band) for band in range(10)]


def _agreement(first: list[int], second: list[int]) -> dict[str, float]:
    if len(first) != len(second) or not first:
        return {"exact": 0.0, "same_or_adjacent": 0.0}
    exact = sum(left == right for left, right in zip(first, second))
    adjacent = sum(abs(left - right) <= 1 for left, right in zip(first, second))
    return {"exact": exact / len(first), "same_or_adjacent": adjacent / len(first)}


def _save_loss_plot(
    central_history: list[dict[str, float | int]],
    federated_history: list[dict[str, float | int]],
    destination: Path,
) -> None:
    plt = _plotting()
    fig, axis = plt.subplots(figsize=(9, 5))
    if central_history:
        epochs = [int(item["epoch"]) for item in central_history]
        axis.plot(epochs, [float(item["train_loss"]) for item in central_history], label="Central train")
        axis.plot(epochs, [float(item["val_loss"]) for item in central_history], label="Central validation")
    if federated_history:
        rounds = [int(item["round"]) for item in federated_history]
        axis.plot(rounds, [float(item["train_loss"]) for item in federated_history], label="Federated train")
        axis.plot(rounds, [float(item["val_loss"]) for item in federated_history], label="Federated validation")
    axis.set(title="Training and validation loss", xlabel="Epoch / federated round", ylabel="Loss")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def _save_band_plot(counts: dict[str, list[int]], destination: Path) -> None:
    plt = _plotting()
    positions = np.arange(10)
    width = 0.25
    fig, axis = plt.subplots(figsize=(10, 5))
    for offset, name in zip((-width, 0, width), MODEL_NAMES):
        axis.bar(positions + offset, counts[name], width, label=name.replace("_", " ").title())
    axis.set(
        title="Model-relative predictability bands",
        xlabel="Band: 0 = most predictable / highest relative risk; 9 = least predictable",
        ylabel="Held-out sample count",
    )
    axis.set_xticks(positions)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def _save_agreement_plot(agreement: dict[str, dict[str, float]], destination: Path) -> None:
    plt = _plotting()
    labels = [label.replace("_vs_", " vs ").replace("_", " ") for label in agreement]
    exact = [100 * values["exact"] for values in agreement.values()]
    adjacent = [100 * values["same_or_adjacent"] for values in agreement.values()]
    positions = np.arange(len(labels))
    fig, axis = plt.subplots(figsize=(10, 5))
    axis.bar(positions - 0.18, exact, 0.36, label="Same band")
    axis.bar(positions + 0.18, adjacent, 0.36, label="Same or adjacent band")
    axis.set(
        title="Agreement between model-relative risk bands",
        ylabel="Held-out samples (%)",
        ylim=(0, 100),
    )
    axis.set_xticks(positions, labels, rotation=12, ha="right")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create aggregate PassSense comparison artifacts")
    parser.add_argument("--input", type=Path, required=True, help="Approved held-out test.txt file")
    parser.add_argument("--central-checkpoint", type=Path, required=True)
    parser.add_argument("--federated-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/comparison"))
    parser.add_argument("--central-metrics", type=Path)
    parser.add_argument("--federated-metrics", type=Path)
    parser.add_argument("--max-records", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", default="held_out_evaluation")
    args = parser.parse_args()
    if args.max_records < 1:
        raise ValueError("max-records must be positive")

    vocab = Vocabulary()
    records = read_approved_lines(args.input, vocab)
    if not records:
        raise ValueError("The held-out input contains no supported records")
    sample_size = min(args.max_records, len(records))
    if sample_size < len(records):
        records = random.Random(args.seed).sample(records, sample_size)

    central = LstmScorer("centralized_lstm", args.central_checkpoint)
    federated = LstmScorer("federated_lstm", args.federated_checkpoint)
    central.load()
    federated.load()
    if not central.available or not federated.available:
        raise ValueError("Both supplied checkpoints must be trusted, compatible PassSense models")

    zxcvbn_values: list[float] = []
    central_values: list[float] = []
    federated_values: list[float] = []
    for password in records:
        zxcvbn_values.append(float(_zxcvbn_score(password)["guesses_log10"]))
        central_values.append(float(central.score(password)["average_negative_log_likelihood"]))
        federated_values.append(float(federated.score(password)["average_negative_log_likelihood"]))
    del records

    # All values are oriented so lower means more predictable / higher relative risk.
    bands = {
        "zxcvbn": _risk_bands(zxcvbn_values),
        "centralized_lstm": _risk_bands(central_values),
        "federated_lstm": _risk_bands(federated_values),
    }
    counts = {name: _band_counts(model_bands) for name, model_bands in bands.items()}
    summary: dict[str, Any] = {
        "schema_version": 1,
        "sample_size": sample_size,
        "seed": args.seed,
        "evaluation_label": args.label,
        "risk_band_definition": "0 is most predictable / highest model-relative risk; 9 is least predictable",
        "raw_password_values_written": False,
        "band_counts": counts,
        "agreement": {
            "zxcvbn_vs_centralized": _agreement(bands["zxcvbn"], bands["centralized_lstm"]),
            "zxcvbn_vs_federated": _agreement(bands["zxcvbn"], bands["federated_lstm"]),
            "centralized_vs_federated": _agreement(bands["centralized_lstm"], bands["federated_lstm"]),
        },
        "mean_scores": {
            "zxcvbn_log10_guesses": float(np.mean(zxcvbn_values)),
            "centralized_average_negative_log_likelihood": float(np.mean(central_values)),
            "federated_average_negative_log_likelihood": float(np.mean(federated_values)),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _save_band_plot(counts, args.output_dir / "risk_band_counts.png")
    _save_agreement_plot(summary["agreement"], args.output_dir / "band_agreement.png")
    _save_loss_plot(
        _load_history(args.central_metrics),
        _load_history(args.federated_metrics),
        args.output_dir / "loss_comparison.png",
    )
    print(json.dumps({"sample_size": sample_size, "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
