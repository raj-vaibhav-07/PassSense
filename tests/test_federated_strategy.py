"""Safety checks for the five-client federated experiment."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from passsense_fl.server_app import CompleteRoundFedAvg


class CompleteRoundFedAvgTests(unittest.TestCase):
    def test_requires_every_expected_client_update(self) -> None:
        strategy = CompleteRoundFedAvg(
            expected_train_nodes=5,
            fraction_train=1.0,
            fraction_evaluate=0.0,
            min_train_nodes=5,
            min_available_nodes=5,
        )
        with patch.object(strategy, "_check_and_log_replies", return_value=([], [])):
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                strategy.aggregate_train(1, [])

    def test_requires_five_nodes_to_be_available_and_sampled(self) -> None:
        strategy = CompleteRoundFedAvg(
            expected_train_nodes=5,
            fraction_train=1.0,
            fraction_evaluate=0.0,
            min_train_nodes=5,
            min_available_nodes=5,
        )
        self.assertEqual(strategy.min_train_nodes, 5)
        self.assertEqual(strategy.min_available_nodes, 5)


if __name__ == "__main__":
    unittest.main()
