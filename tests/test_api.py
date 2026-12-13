"""Tests for the local scoring API using project-owned temporary checkpoints."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from passsense_fl.api import ScoreRequest, create_app
from passsense_fl.checkpoints import checkpoint_payload
from passsense_fl.model import CharacterLSTM
from passsense_fl.vocab import Vocabulary


class ApiTests(unittest.TestCase):
    @staticmethod
    def _endpoint(app, path: str):
        return next(route.endpoint for route in app.routes if route.path == path)

    def test_health_models_and_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            vocabulary = Vocabulary()
            model = CharacterLSTM(vocabulary.size, vocabulary.pad_id)
            torch.save(checkpoint_payload(model.state_dict(), model, "test"), checkpoint)
            app = create_app(checkpoint, checkpoint)
            self.assertEqual(self._endpoint(app, "/api/health")()["loaded_lstm_models"], 2)
            self.assertIn("zxcvbn", self._endpoint(app, "/api/models")())
            body = self._endpoint(app, "/api/score")(ScoreRequest(password="Test9!word"))
            self.assertEqual(body["zxcvbn"]["status"], "ready")
            self.assertEqual(body["centralized_lstm"]["status"], "ready")
            self.assertEqual(body["federated_lstm"]["status"], "ready")
            self.assertNotIn("password", body)

    def test_lstm_rejects_unsupported_input_without_echoing_it(self) -> None:
        app = create_app(Path("missing-central.pt"), Path("missing-federated.pt"))
        body = self._endpoint(app, "/api/score")(ScoreRequest(password="abc☃123"))
        self.assertEqual(body["centralized_lstm"]["status"], "unavailable")
        self.assertNotIn("abc", str(body))


if __name__ == "__main__":
    unittest.main()
