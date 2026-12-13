"""Safety and reproducibility checks for the private data-preparation stage."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from passsense_fl.prepare_data import _clean_intake, _partition_train, _split_unique_values
from passsense_fl.vocab import Vocabulary


class PrepareDataTests(unittest.TestCase):
    def test_cleaning_filters_invalid_rows_without_exposing_them(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.txt"
            source.write_text("Abcd1!\nbad\n" + "A" * 31 + "\ninvalid☃\n", encoding="utf-8")
            result = _clean_intake(source, Vocabulary())
        self.assertEqual(result.frequencies, Counter({"Abcd1!": 1}))
        self.assertEqual(result.rejected_length, 2)
        self.assertEqual(result.rejected_characters, 1)

    def test_repeated_values_stay_in_one_global_split(self) -> None:
        frequencies = Counter({f"Abcd{index:02d}!": index + 1 for index in range(20)})
        splits = _split_unique_values(frequencies, seed=42, train_fraction=0.8, val_fraction=0.1)
        sets = [set(split) for split in splits.values()]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])
        self.assertEqual(sum(sum(split.values()) for split in splits.values()), sum(frequencies.values()))

    def test_sample_is_reproducible_and_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.txt"
            source.write_text(
                "".join(f"Abcd{index:03d}!\n" for index in range(100)), encoding="utf-8"
            )
            first = _clean_intake(source, Vocabulary(), max_records=20, seed=42)
            second = _clean_intake(source, Vocabulary(), max_records=20, seed=42)
        self.assertEqual(first.accepted_source_rows, 100)
        self.assertEqual(sum(first.frequencies.values()), 20)
        self.assertEqual(first.frequencies, second.frequencies)

    def test_non_iid_partition_populates_all_synthetic_clients(self) -> None:
        groups = {}
        for index in range(8):
            groups[f"letteronly{chr(97 + index)}"] = 1
            groups[f"9027{index:02d}"] = 1
            groups[f"ab!!{index:02d}"] = 1
            groups[f"Abcd{index:02d}"] = 1
        clients = _partition_train(Counter(groups), scheme="non_iid", seed=42)
        self.assertTrue(all(client for client in clients))
        self.assertEqual(sum(sum(client.values()) for client in clients), sum(groups.values()))


if __name__ == "__main__":
    unittest.main()
