from ragkit.evaluation import ClaimVerdict, FaithfulnessJudge, FaithfulnessReport
from ragkit.pipeline import Citation


class FakeLLM:
    def __init__(self, claims):
        self._claims = claims
        self.last_prompt = None

    def complete_json(self, *, system, prompt, schema):
        self.last_prompt = prompt
        return {"claims": self._claims}


def test_report_score_math():
    report = FaithfulnessReport(
        verdicts=[
            ClaimVerdict("a", True, 1, "ok"),
            ClaimVerdict("b", False, None, "no support"),
        ]
    )
    assert report.total == 2
    assert report.supported == 1
    assert report.score == 0.5
    assert len(report.unsupported_claims) == 1


def test_empty_report_is_fully_faithful():
    assert FaithfulnessReport().score == 1.0


def test_judge_builds_report_from_llm():
    passages = [Citation(index=1, source="a.md", score=0.5, text="RAG grounds answers in passages.")]
    llm = FakeLLM(
        [
            {"claim": "RAG grounds answers", "supported": True, "support_passage": 1, "reason": "p1"},
            {"claim": "RAG was invented in 1990", "supported": False, "support_passage": None, "reason": "not in context"},
        ]
    )
    report = FaithfulnessJudge(llm).judge("what is rag?", "RAG grounds answers; it was invented in 1990.", passages)
    assert report.total == 2
    assert report.score == 0.5
    assert report.unsupported_claims[0].claim == "RAG was invented in 1990"
    # the passage text must have been placed into the judge prompt
    assert "RAG grounds answers in passages." in llm.last_prompt


def test_judge_handles_no_passages():
    llm = FakeLLM([{"claim": "x", "supported": False, "support_passage": None, "reason": "no context"}])
    report = FaithfulnessJudge(llm).judge("q", "x", [])
    assert report.score == 0.0
