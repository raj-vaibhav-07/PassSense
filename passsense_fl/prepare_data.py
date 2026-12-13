"""Create reproducible private splits and five client partitions.

This module deliberately reads and writes raw records only under the caller's chosen
private directory. Its console output and manifest contain aggregate statistics only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .vocab import MAX_PASSWORD_LENGTH, MIN_PASSWORD_LENGTH, Vocabulary


CLIENT_FILENAMES = tuple(f"client_{index:02d}.txt" for index in range(1, 6))
SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class IntakeResult:
    frequencies: Counter[str]
    total_rows: int
    accepted_source_rows: int
    rejected_empty: int
    rejected_length: int
    rejected_characters: int


def _clean_intake(
    path: Path, vocab: Vocabulary, max_records: int | None = None, seed: int = 42
) -> IntakeResult:
    """Load approved records, optionally using deterministic reservoir sampling.

    Reservoir sampling reads the whole file but keeps at most ``max_records`` values
    in memory. Every accepted source row has an equal chance to be selected, which is
    less biased than taking the first N lines of a frequency-ordered corpus.
    """
    if max_records is not None and max_records <= 0:
        raise ValueError("max_records must be a positive integer")
    frequencies: Counter[str] = Counter()
    reservoir: list[str] = []
    sampler = random.Random(seed)
    total_rows = rejected_empty = rejected_length = rejected_characters = 0
    accepted_source_rows = 0
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for raw in source:
            total_rows += 1
            value = raw.rstrip("\r\n")
            if not value:
                rejected_empty += 1
            elif not MIN_PASSWORD_LENGTH <= len(value) <= MAX_PASSWORD_LENGTH:
                rejected_length += 1
            elif not vocab.is_allowed(value):
                rejected_characters += 1
            else:
                accepted_source_rows += 1
                if max_records is None:
                    # Frequency is retained because common values must remain common.
                    frequencies[value] += 1
                elif len(reservoir) < max_records:
                    reservoir.append(value)
                else:
                    replacement_index = sampler.randrange(accepted_source_rows)
                    if replacement_index < max_records:
                        reservoir[replacement_index] = value
    if max_records is not None:
        frequencies = Counter(reservoir)
    return IntakeResult(
        frequencies=frequencies,
        total_rows=total_rows,
        accepted_source_rows=accepted_source_rows,
        rejected_empty=rejected_empty,
        rejected_length=rejected_length,
        rejected_characters=rejected_characters,
    )


def _split_unique_values(
    frequencies: Counter[str], seed: int, train_fraction: float, val_fraction: float
) -> dict[str, Counter[str]]:
    """Assign each distinct value to exactly one global split, retaining its frequency."""
    if not 0 < train_fraction < 1 or not 0 < val_fraction < 1 or train_fraction + val_fraction >= 1:
        raise ValueError("train and validation fractions must be positive and leave room for test")
    values = list(frequencies)
    random.Random(seed).shuffle(values)
    total = sum(frequencies.values())
    targets = {
        "train": total * train_fraction,
        "val": total * val_fraction,
        "test": total * (1 - train_fraction - val_fraction),
    }
    assigned = {name: 0 for name in SPLIT_NAMES}
    splits = {name: Counter() for name in SPLIT_NAMES}
    for value in values:
        # Greedy weighted assignment keeps frequency groups intact, preventing a
        # repeated value from leaking between train, validation, and test.
        split = max(SPLIT_NAMES, key=lambda name: targets[name] - assigned[name])
        count = frequencies[value]
        splits[split][value] = count
        assigned[split] += count
    if any(not splits[name] for name in SPLIT_NAMES):
        raise ValueError("Too few distinct accepted values to create all three splits")
    return splits


def _client_index_for_non_iid(value: str) -> int:
    """Map a value to one documented synthetic-organisation profile."""
    letters = sum(character.isalpha() for character in value)
    digits = sum(character.isdigit() for character in value)
    symbols = len(value) - letters - digits
    lowered = value.lower()
    keyboard_markers = ("qwerty", "asdf", "zxcv", "1234", "4321", "!@#", "#$%")
    if symbols / len(value) >= 0.25 or any(marker in lowered for marker in keyboard_markers):
        return 2  # C3: gaming, keyboard walks and symbols
    if digits / len(value) >= 0.50:
        return 1  # C2: bank, digit-heavy values
    if letters and digits:
        return 3  # C4: university, mixed letters and digits
    if letters / len(value) >= 0.80:
        return 0  # C1: social site, mostly letters
    return 4  # C5: general service, remaining values


def _partition_train(
    train: Counter[str], scheme: str, seed: int
) -> list[Counter[str]]:
    clients = [Counter() for _ in range(5)]
    if scheme == "non_iid":
        values = list(train)
        random.Random(seed).shuffle(values)
        # C5 represents a general service, so reserve a deterministic random fifth
        # before assigning the remaining records to deliberately biased profiles.
        reserve_count = max(1, len(values) // 5)
        for value in values[:reserve_count]:
            clients[4][value] = train[value]
        for value in values[reserve_count:]:
            count = train[value]
            clients[_client_index_for_non_iid(value)][value] = count
    else:
        values = list(train)
        random.Random(seed).shuffle(values)
        client_counts = [0] * 5
        for value in values:
            client_index = min(range(5), key=lambda index: client_counts[index])
            count = train[value]
            clients[client_index][value] = count
            client_counts[client_index] += count
    if any(not client for client in clients):
        raise ValueError("At least one client is empty; use more diverse approved training data")
    return clients


def _expand_and_shuffle(frequencies: Counter[str], rng: random.Random) -> Iterable[str]:
    values = [value for value, count in frequencies.items() for _ in range(count)]
    rng.shuffle(values)
    return values


def _write_new_file(path: Path, values: Iterable[str]) -> None:
    """Write only new files; existing private partitions are never overwritten silently."""
    with path.open("x", encoding="utf-8", newline="\n") as destination:
        for value in values:
            destination.write(value)
            destination.write("\n")


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create private, disjoint global splits and five client partitions"
    )
    parser.add_argument("--input", type=Path, required=True, help="Approved source file outside Git")
    parser.add_argument("--output-dir", type=Path, default=Path("private_data"))
    parser.add_argument("--partition", choices=("iid", "non_iid"), default="non_iid")
    parser.add_argument("--train-fraction", type=float, default=0.80)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Uniformly sample this many accepted rows; scans the full source without printing records",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.input.is_file():
        raise ValueError("The approved input file does not exist or is not a regular file")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    expected = ["train.txt", "val.txt", "test.txt", *CLIENT_FILENAMES, "manifest.json"]
    existing = [name for name in expected if (args.output_dir / name).exists()]
    if existing:
        raise FileExistsError("Output directory already contains prepared data; choose a new directory")

    intake = _clean_intake(args.input, Vocabulary(), args.max_records, args.seed)
    if len(intake.frequencies) < 15:
        raise ValueError("At least 15 distinct accepted values are required for five clients and three splits")
    splits = _split_unique_values(
        intake.frequencies, args.seed, args.train_fraction, args.val_fraction
    )
    clients = _partition_train(splits["train"], args.partition, args.seed + 1)
    rng = random.Random(args.seed + 2)
    for name in SPLIT_NAMES:
        _write_new_file(args.output_dir / f"{name}.txt", _expand_and_shuffle(splits[name], rng))
    for filename, client in zip(CLIENT_FILENAMES, clients, strict=True):
        _write_new_file(args.output_dir / filename, _expand_and_shuffle(client, rng))

    split_sets = {name: set(counter) for name, counter in splits.items()}
    assert not split_sets["train"] & split_sets["val"]
    assert not split_sets["train"] & split_sets["test"]
    assert not split_sets["val"] & split_sets["test"]
    manifest = {
        "schema_version": 1,
        "seed": args.seed,
        "partition_scheme": args.partition,
        "input_sha256": _file_digest(args.input),
        "sampling": {
            "method": "all_accepted_rows" if args.max_records is None else "reservoir_sampling",
            "max_records": args.max_records,
        },
        "filter": {
            "min_length": MIN_PASSWORD_LENGTH,
            "max_length": MAX_PASSWORD_LENGTH,
            "character_set": "printable_ascii",
        },
        "intake": {
            "total_rows": intake.total_rows,
            "accepted_source_rows": intake.accepted_source_rows,
            "selected_rows": sum(intake.frequencies.values()),
            "accepted_distinct_values": len(intake.frequencies),
            "rejected_empty": intake.rejected_empty,
            "rejected_length": intake.rejected_length,
            "rejected_characters": intake.rejected_characters,
        },
        "global_splits": {
            name: {"rows": sum(counter.values()), "distinct_values": len(counter)}
            for name, counter in splits.items()
        },
        "clients": {
            filename.removesuffix(".txt"): {"rows": sum(client.values()), "distinct_values": len(client)}
            for filename, client in zip(CLIENT_FILENAMES, clients, strict=True)
        },
        "invariants": {
            "global_splits_have_no_shared_distinct_values": True,
            "frequency_is_retained_within_each_assigned_group": True,
            "raw_records_are_not_written_to_manifest": True,
        },
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
