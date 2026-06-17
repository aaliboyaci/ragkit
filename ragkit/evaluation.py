"""Faithfulness evaluation (LLM-as-judge).

A grounded answer is only trustworthy if every claim it makes is actually
supported by the passages it cites. *Faithfulness* measures exactly that: break
the answer into atomic claims and, for each one, decide whether the provided
context supports it. An unsupported claim is a hallucination, even if it sounds
right.

This is deliberately model-agnostic about *which* answer it judges — give it the
question, the answer text, and the passages that were shown to the model, and it
returns a per-claim verdict plus an overall faithfulness score
(supported claims / total claims).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from .llm import ClaudeClient

JUDGE_SYSTEM = (
    "You are a strict factuality judge. You are given a question, an answer, and the "
    "numbered context passages that were available when the answer was written. "
    "Break the answer into atomic factual claims. For each claim decide whether it is "
    "supported by the passages. A claim is 'supported' only if a passage directly "
    "entails it; do not rely on outside knowledge. Cite the passage number that "
    "supports each claim, or null if none does."
)


class _SupportsPassage(Protocol):
    """Anything with an ``index`` and ``text`` (e.g. a pipeline Citation)."""

    index: int
    text: str


@dataclass
class ClaimVerdict:
    """The judge's verdict on a single atomic claim."""

    claim: str
    supported: bool
    support_passage: Optional[int]
    reason: str


@dataclass
class FaithfulnessReport:
    """Per-claim verdicts plus an overall faithfulness score."""

    verdicts: List[ClaimVerdict] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.verdicts)

    @property
    def supported(self) -> int:
        return sum(1 for v in self.verdicts if v.supported)

    @property
    def score(self) -> float:
        """Fraction of claims supported by the cited context (1.0 == fully faithful)."""
        return self.supported / self.total if self.total else 1.0

    @property
    def unsupported_claims(self) -> List[ClaimVerdict]:
        return [v for v in self.verdicts if not v.supported]


_JUDGE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "supported": {"type": "boolean"},
                    "support_passage": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "reason": {"type": "string"},
                },
                "required": ["claim", "supported", "support_passage", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


class FaithfulnessJudge:
    """Judge whether an answer's claims are supported by its cited passages."""

    def __init__(self, llm: ClaudeClient) -> None:
        self._llm = llm

    def judge(
        self, question: str, answer: str, passages: List[_SupportsPassage]
    ) -> FaithfulnessReport:
        """Return a :class:`FaithfulnessReport` for ``answer`` given ``passages``."""
        prompt = self._build_prompt(question, answer, passages)
        result = self._llm.complete_json(
            system=JUDGE_SYSTEM, prompt=prompt, schema=_JUDGE_SCHEMA
        )
        claims = result.get("claims", []) if isinstance(result, dict) else []
        verdicts = [
            ClaimVerdict(
                claim=str(c.get("claim", "")),
                supported=bool(c.get("supported", False)),
                support_passage=c.get("support_passage"),
                reason=str(c.get("reason", "")),
            )
            for c in claims
        ]
        return FaithfulnessReport(verdicts=verdicts)

    def _build_prompt(
        self, question: str, answer: str, passages: List[_SupportsPassage]
    ) -> str:
        blocks = [f"[{p.index}] {p.text.strip()}" for p in passages]
        context = "\n\n".join(blocks) if blocks else "(no passages were provided)"
        return (
            f"Question: {question}\n\n"
            f"Context passages:\n\n{context}\n\n"
            f"Answer to judge:\n{answer.strip()}\n\n"
            "List the atomic claims in the answer and judge each for support."
        )
