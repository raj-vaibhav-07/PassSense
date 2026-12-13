"""Tests for aggregate-only comparison helpers."""

from __future__ import annotations

import unittest

from passsense_fl.compare import _agreement, _band_counts, _risk_bands


class CompareTests(unittest.TestCase):
    def test_risk_bands_cover_each_decile_without_writing_values(self) -> None:
        bands = _risk_bands([float(value) for value in range(20)])
        self.assertEqual(_band_counts(bands), [2] * 10)
        self.assertEqual(bands[0], 0)
        self.assertEqual(bands[-1], 9)

    def test_agreement_reports_exact_and_adjacent_fraction(self) -> None:
        result = _agreement([0, 3, 7], [0, 4, 9])
        self.assertAlmostEqual(result["exact"], 1 / 3)
        self.assertAlmostEqual(result["same_or_adjacent"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
