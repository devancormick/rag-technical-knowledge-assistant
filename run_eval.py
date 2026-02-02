#!/usr/bin/env python3
"""Run evaluation loop on sample Q&A pairs."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ingestion.pipeline import IngestionPipeline
from vector_store.store import VectorStore
from rag.chain import RAGChain
from evaluation.evaluator import Evaluator, EvaluationSample


def main():
    vector_store = VectorStore()
    rag_chain = RAGChain(vector_store)
    evaluator = Evaluator(rag_chain)

    samples = [
        EvaluationSample(
            question="What is the main topic of this documentation?",
            expected_keywords=[],
        ),
        EvaluationSample(
            question="How do I get started?",
            expected_keywords=["start", "setup", "install"],
        ),
    ]

    print("Running evaluation...")
    results = evaluator.run_evaluation(samples)
    for r in results:
        print(f"\nQ: {r.question}")
        print(f"A: {(r.answer[:200] + '...') if len(r.answer) > 200 else r.answer}")
        print(f"Score: {r.score:.2f}, Hallucination risk: {r.is_hallucination_risk}")

    agg = evaluator.aggregate_scores(results)
    print(f"\n--- Summary ---")
    print(f"Average score: {agg['avg_score']:.2f}")
    print(f"Passed (>=0.7): {agg['passed']}/{agg['total']}")


if __name__ == "__main__":
    main()
