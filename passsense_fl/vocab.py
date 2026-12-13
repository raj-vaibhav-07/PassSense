"""Fixed printable-ASCII vocabulary for character-level password modeling."""

from __future__ import annotations

from dataclasses import dataclass


PRINTABLE_ASCII = "".join(chr(codepoint) for codepoint in range(32, 127))
MIN_PASSWORD_LENGTH = 4
MAX_PASSWORD_LENGTH = 30


@dataclass(frozen=True)
class Vocabulary:
    """Maps approved characters to model IDs without data-dependent vocabulary growth."""

    pad_token: str = "<pad>"
    start_token: str = "<s>"
    end_token: str = "</s>"

    def __post_init__(self) -> None:
        tokens = (self.pad_token, self.start_token, self.end_token, *PRINTABLE_ASCII)
        object.__setattr__(self, "tokens", tokens)
        object.__setattr__(self, "token_to_id", {token: index for index, token in enumerate(tokens)})

    @property
    def size(self) -> int:
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.pad_token]

    @property
    def start_id(self) -> int:
        return self.token_to_id[self.start_token]

    @property
    def end_id(self) -> int:
        return self.token_to_id[self.end_token]

    def is_allowed(self, value: str) -> bool:
        return all(char in self.token_to_id for char in value)

    def encode(self, value: str) -> list[int]:
        if not self.is_allowed(value):
            raise ValueError("Input contains characters outside the fixed vocabulary")
        return [self.start_id, *(self.token_to_id[char] for char in value), self.end_id]
