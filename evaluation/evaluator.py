from typing import List, Tuple
from dataclasses import dataclass
import re

from rag.chain import RAGChain


@dataclass
class EvaluationSample:
    question: str
    expected_keywords: List[str]
    expected_answer_type: str = "informative"


@dataclass
class EvaluationResult:
    question: str
    answer: str
    has_keywords: bool
    keywords_found: List[str]
    keywords_missing: List[str]
    is_hallucination_risk: bool
    score: float


class Evaluator:
    """Basic evaluation loop for RAG answer quality."""

    def __init__(self, rag_chain: RAGChain):
        self.rag_chain = rag_chain

    def _check_keywords(self, answer: str, keywords: List[str]) -> Tuple[bool, List[str], List[str]]:
        answer_lower = answer.lower()
        found = [k for k in keywords if k.lower() in answer_lower]
        missing = [k for k in keywords if k.lower() not in answer_lower]
        return len(missing) == 0, found, missing

    def _check_hallucination_risk(self, answer: str) -> bool:
        hallucination_phrases = [
            "i could not find",
            "not in the provided",
            "i don't have",
            "cannot find",
        ]
        answer_lower = answer.lower()
        return any(phrase in answer_lower for phrase in hallucination_phrases)

    def evaluate_sample(self, sample: EvaluationSample) -> EvaluationResult:
        result = self.rag_chain.query(sample.question)
        has_keywords, found, missing = self._check_keywords(
            result.answer, sample.expected_keywords
        )
        hallucination_risk = self._check_hallucination_risk(result.answer)

        keyword_score = len(found) / len(sample.expected_keywords) if sample.expected_keywords else 1.0
        hallucination_penalty = 0.5 if hallucination_risk else 1.0
        score = keyword_score * hallucination_penalty

        return EvaluationResult(
            question=sample.question,
            answer=result.answer,
            has_keywords=has_keywords,
            keywords_found=found,
            keywords_missing=missing,
            is_hallucination_risk=hallucination_risk,
            score=score,
        )

    def run_evaluation(self, samples: List[EvaluationSample]) -> List[EvaluationResult]:
        results = []
        for sample in samples:
            result = self.evaluate_sample(sample)
            results.append(result)
        return results

    def aggregate_scores(self, results: List[EvaluationResult]) -> dict:
        if not results:
            return {"avg_score": 0, "total": 0, "passed": 0}
        scores = [r.score for r in results]
        passed = sum(1 for r in results if r.score >= 0.7)
        return {
            "avg_score": sum(scores) / len(scores),
            "total": len(results),
            "passed": passed,
        }
