"""
run_eval.py

YEH FILE KYA KARTI HAI:
eval_questions.json ke saare questions pe system ko test karti hai, aur
MEASURABLE metrics deti hai:
  1. Retrieval Precision@k -- top-k retrieved chunks mein kitne sahi quarter se hain
  2. Answer Accuracy -- kya final generated answer mein expected keyword mila

WHY THIS EXISTS (Phase 3 theory se):
  - "Lag accha hai" subjective hai -- interviewer ko numbers chahiye
  - Yeh eval-driven development ka proof hai -- maine system ko subjectively
    judge nahi kiya, measurable ground-truth ke against test kiya
"""

import json
from retriever import HybridRetriever
from reranker import Reranker
from chunker import parse_all_documents
from orchestrator import Orchestrator


def evaluate_retrieval(retriever: HybridRetriever, reranker: Reranker, questions: list[dict], k: int = 3) -> dict:
    """
    RETRIEVAL EVAL: Har question ke liye top-k chunks retrieve karo, check karo
    kitne sahi quarter se aaye (jo relevant_quarter field mein specify hai).

    Precision@k = (retrieved chunks jo sahi quarter se hain) / k
    """
    results = []

    for q in questions:
        if q["relevant_quarter"] is None:
            # Cross-quarter questions ko retrieval-precision eval mein skip
            # karte hain -- inka "correct quarter" concept hi apply nahi hota
            continue

        candidates = retriever.search_hybrid(q["query"], k=k)
        reranked = reranker.rerank(q["query"], candidates, top_k=k)

        # Kitne retrieved chunks sahi quarter se hain
        correct = sum(1 for r in reranked if r.chunk.quarter == q["relevant_quarter"])
        precision_at_k = correct / k

        results.append({
            "id": q["id"],
            "query": q["query"],
            "precision_at_k": precision_at_k,
        })

    avg_precision = sum(r["precision_at_k"] for r in results) / len(results)

    return {
        "per_question": results,
        "average_precision_at_k": round(avg_precision, 3),
        "k": k,
    }


def evaluate_end_to_end(orchestrator: Orchestrator, questions: list[dict]) -> dict:
    """
    END-TO-END EVAL: Poora pipeline chalao (plan -> execute -> generate),
    check karo kya expected keyword final answer mein present hai.

    NOTE: Yeh ek SIMPLE proxy hai groundedness ke liye -- production system
    mein hum LLM-as-judge use karte (Phase 3 mein padha tha) for nuanced
    evaluation. Yeh keyword-match approach chhoti eval-set ke liye pragmatic
    hai, lekin main is limitation ko explicitly acknowledge kar raha hoon.
    """
    results = []

    for q in questions:
        answer = orchestrator.run_query(q["query"])
        contains_expected = q["expected_answer_contains"].lower() in answer.lower()

        results.append({
            "id": q["id"],
            "query": q["query"],
            "expected_keyword": q["expected_answer_contains"],
            "passed": contains_expected,
        })

    pass_rate = sum(1 for r in results if r["passed"]) / len(results)

    return {
        "per_question": results,
        "pass_rate": round(pass_rate, 3),
    }


if __name__ == "__main__":
    with open("evals/eval_questions.json") as f:
        questions = json.load(f)

    print("=" * 60)
    print("RETRIEVAL EVAL (Precision@3)")
    print("=" * 60)
    chunks = parse_all_documents("data")
    retriever = HybridRetriever(chunks)
    reranker = Reranker()

    retrieval_results = evaluate_retrieval(retriever, reranker, questions, k=3)
    for r in retrieval_results["per_question"]:
        status = "PASS" if r["precision_at_k"] > 0 else "FAIL"
        print(f"  [{status}] {r['id']}: precision@3 = {r['precision_at_k']:.2f} -- {r['query'][:50]}")
    print(f"\n  AVERAGE PRECISION@3: {retrieval_results['average_precision_at_k']}")

    print("\n" + "=" * 60)
    print("END-TO-END EVAL (this will take a few minutes -- multiple LLM calls per question)")
    print("=" * 60)
    orchestrator = Orchestrator()

    e2e_results = evaluate_end_to_end(orchestrator, questions)
    for r in e2e_results["per_question"]:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"  [{status}] {r['id']}: expected '{r['expected_keyword']}' -- {r['query'][:50]}")
    print(f"\n  PASS RATE: {e2e_results['pass_rate']}")

    with open("evals/eval_results.json", "w") as f:
        json.dump({
            "retrieval_eval": retrieval_results,
            "end_to_end_eval": e2e_results,
        }, f, indent=2)
    print("\nResults saved to evals/eval_results.json")