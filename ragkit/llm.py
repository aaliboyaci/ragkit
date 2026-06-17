"""Claude client wrapper.

A thin adapter over the official ``anthropic`` SDK so the rest of the pipeline
depends on a tiny, stable surface (``complete`` / ``stream`` / ``complete_json``)
instead of the full SDK. Defaults follow Anthropic's current guidance:
``claude-opus-4-8`` with adaptive thinking, and streaming for the longer answer
path.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterator, Optional

from .config import DEFAULT_MAX_TOKENS, DEFAULT_MODEL


class LLMError(RuntimeError):
    """Raised when the language model is unavailable or misconfigured."""


class ClaudeClient:
    """Minimal wrapper around ``anthropic.Anthropic`` for grounded generation."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        api_key: Optional[str] = None,
    ) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - exercised only without the SDK
            raise LLMError(
                "The 'anthropic' package is required for answer generation. "
                "Install it with: pip install anthropic"
            ) from exc

        self.model = model
        self.max_tokens = max_tokens
        try:
            self._client = (
                anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
            )
        except Exception as exc:  # pragma: no cover - depends on env
            raise LLMError(f"Could not initialize the Anthropic client: {exc}") from exc

    def complete(self, *, system: str, prompt: str) -> str:
        """Return the full completion as a single string."""
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")

    def stream(self, *, system: str, prompt: str) -> Iterator[str]:
        """Yield the completion incrementally as text deltas."""
        with self._client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            yield from stream.text_stream

    def complete_json(self, *, system: str, prompt: str, schema: Dict[str, Any]) -> Any:
        """Return a structured response validated against ``schema``.

        Uses the Messages API ``output_config.format`` so the model is constrained
        to emit JSON matching the schema — no brittle parsing of free text. The
        first text block is guaranteed to be valid JSON for the given schema.
        """
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": prompt}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        return json.loads(text)
