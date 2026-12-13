"""Local-only FastAPI inference service for PassSense smoke-test models.

The API does not persist submitted passwords. It intentionally reports LSTM
predictability, not a guess rank: model-specific rank tables are a later artifact.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from zxcvbn import zxcvbn

from .model import CharacterLSTM
from .vocab import MAX_PASSWORD_LENGTH, MIN_PASSWORD_LENGTH, Vocabulary


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ScoreRequest(BaseModel):
    """A request is used only for the lifetime of one in-memory response."""

    password: str = Field(min_length=1, max_length=128)


@dataclass
class LstmScorer:
    name: str
    checkpoint_path: Path
    model: CharacterLSTM | None = None
    unavailable_reason: str | None = None

    def load(self) -> None:
        """Load only a trusted local checkpoint created by this project."""
        if not self.checkpoint_path.is_file():
            self.unavailable_reason = "checkpoint_not_found"
            return
        try:
            checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
            state_dict: dict[str, torch.Tensor]
            config: dict[str, Any] = {}
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
                config = checkpoint.get("model_config", {})
            else:
                state_dict = checkpoint
            vocab = Vocabulary()
            model = CharacterLSTM(
                vocab_size=int(config.get("vocab_size", vocab.size)),
                pad_id=int(config.get("pad_id", vocab.pad_id)),
                embedding_dim=int(config.get("embedding_dim", 64)),
                hidden_dim=int(config.get("hidden_dim", 256)),
                num_layers=int(config.get("num_layers", 2)),
                dropout=float(config.get("dropout", 0.2)),
            )
            if model.vocab_size != vocab.size or model.pad_id != vocab.pad_id:
                raise ValueError("checkpoint uses an incompatible vocabulary")
            model.load_state_dict(state_dict)
            model.eval()
            self.model = model
        except (OSError, RuntimeError, TypeError, ValueError):
            self.unavailable_reason = "checkpoint_incompatible"

    @property
    def available(self) -> bool:
        return self.model is not None

    @torch.inference_mode()
    def score(self, password: str) -> dict[str, Any]:
        vocab = Vocabulary()
        if not self.available:
            return {"status": "unavailable", "reason": self.unavailable_reason}
        if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH or not vocab.is_allowed(password):
            return {
                "status": "unsupported_input",
                "reason": "lstm_supports_printable_ascii_passwords_of_length_4_to_30",
            }
        tokens = torch.tensor(vocab.encode(password), dtype=torch.long)
        inputs = tokens[:-1].unsqueeze(0)
        targets = tokens[1:]
        logits = self.model(inputs).squeeze(0)
        token_log_probabilities = torch.log_softmax(logits, dim=-1).gather(
            dim=1, index=targets.unsqueeze(1)
        ).squeeze(1)
        log_probability = float(token_log_probabilities.sum().item())
        return {
            "status": "ready",
            "scoring_type": "predictability_not_rank",
            "average_negative_log_likelihood": float(-token_log_probabilities.mean().item()),
            "log_probability": log_probability,
        }


def _zxcvbn_score(password: str) -> dict[str, Any]:
    result = zxcvbn(password)
    return {
        "status": "ready",
        "scoring_type": "estimated_guesses",
        "score": int(result["score"]),
        "guesses_log10": float(result["guesses_log10"]),
        "estimated_guesses": float(result["guesses"]),
    }


def create_app(
    central_checkpoint: Path | None = None, federated_checkpoint: Path | None = None
) -> FastAPI:
    """Create an application whose models load once, at application construction."""
    central = LstmScorer(
        "centralized_lstm",
        central_checkpoint or Path(os.getenv("PASSENSE_CENTRAL_CHECKPOINT", PROJECT_ROOT / "artifacts/smoke-central-3epochs/best.pt")),
    )
    federated = LstmScorer(
        "federated_lstm",
        federated_checkpoint or Path(os.getenv("PASSENSE_FEDERATED_CHECKPOINT", PROJECT_ROOT / "artifacts/federated/final.pt")),
    )
    for scorer in (central, federated):
        scorer.load()

    application = FastAPI(
        title="PassSense local scoring API",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "loaded_lstm_models": sum(scorer.available for scorer in (central, federated)),
        }

    @application.get("/api/models")
    def models() -> dict[str, Any]:
        return {
            "zxcvbn": {"status": "ready", "scoring_type": "estimated_guesses"},
            central.name: {
                "status": "ready" if central.available else "unavailable",
                "scoring_type": "predictability_not_rank",
            },
            federated.name: {
                "status": "ready" if federated.available else "unavailable",
                "scoring_type": "predictability_not_rank",
            },
        }

    @application.post("/api/score")
    def score(request: ScoreRequest) -> dict[str, Any]:
        # Do not log, cache, store, or return the submitted password.
        return {
            "zxcvbn": _zxcvbn_score(request.password),
            central.name: central.score(request.password),
            federated.name: federated.score(request.password),
        }

    return application


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local-only PassSense scoring API")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    import uvicorn

    # Bind to loopback only: the smoke-test server must not be publicly exposed.
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
