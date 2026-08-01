"""
reranker.py

YEH FILE KYA KARTI HAI:
Hybrid retrieval se jo top-N candidates milte hain (approximate, fast), unko
ek CROSS-ENCODER model se dobara score karti hai -- zyada precise, but slow.

WHY RERANKING (Phase 2 theory se):
  - Bi-encoder (jo retriever.py mein use kiya) query aur document ko ALAG-ALAG
    embed karta hai -- fast, precompute ho sakta hai, but interaction capture
    nahi karta (kyunki dono independently process hote hain)
  - Cross-encoder query+document ko EK SAATH model mein daalta hai -- slow
    (precompute nahi ho sakta), but bahut zyada accurate kyunki model dono
    ko simultaneously "dekh" ke relevance judge karta hai

TWO-STAGE FUNNEL DESIGN:
  Stage 1 (retriever.py): 22 chunks -> top-15 candidates (fast, bi-encoder+BM25)
  Stage 2 (reranker.py):  15 candidates -> top-5 final (slow but precise, cross-encoder)

  Yeh design isliye hai kyunki cross-encoder ko SAARE 22 chunks pe chalana bhi
  possible hota (chhota dataset hai), but real-world mein jab lakhon documents
  hote hain, cross-encoder ko sabpe chalana impossible slow hoga. Isliye yeh
  pattern practice kar rahe hain chhote scale pe bhi -- production-realistic habit.
"""

from dataclasses import dataclass
from sentence_transformers import CrossEncoder

from chunker import Chunk, parse_all_documents
from retriever import HybridRetriever, RetrievalResult


@dataclass
class RerankedResult:
    chunk: Chunk
    rerank_score: float
    original_rank: int   # kis position pe tha before reranking (dikhane ke liye
                          # ki reranking se order actually badla ya nahi)


class Reranker:
    def __init__(self):
        # ms-marco-MiniLM-L-6-v2 -- ek popular, chhota cross-encoder model
        # jo specifically query-document relevance ke liye train hua hai
        print("Loading cross-encoder model...")
        self.model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def rerank(self, query: str, candidates: list[RetrievalResult], top_k: int = 5) -> list[RerankedResult]:
        """
        Har candidate ko query ke saath PAIR bana ke cross-encoder ko dete hain.
        Model directly ek relevance score deta hai (bi-encoder mein hum khud
        cosine similarity calculate karte the -- yahan model khud judge karta hai).
        """
        # Cross-encoder ko [query, document_text] pairs ki list chahiye
        pairs = [[query, result.chunk.text] for result in candidates]

        # predict() saare pairs ke liye relevance scores deta hai ek saath (batch)
        scores = self.model.predict(pairs)

        # Original rank track kar rahe hain taaki dikha sakein reranking se
        # kya actually order change hua (yeh interview mein dikhane ke liye achha hai)
        reranked = [
            RerankedResult(
                chunk=candidates[i].chunk,
                rerank_score=float(scores[i]),
                original_rank=i + 1,
            )
            for i in range(len(candidates))
        ]

        # Naye score ke hisaab se sort karo, descending
        reranked.sort(key=lambda r: r.rerank_score, reverse=True)

        return reranked[:top_k]


if __name__ == "__main__":
    # FULL PIPELINE TEST: Hybrid retrieval -> Reranking
    chunks = parse_all_documents("data")
    retriever = HybridRetriever(chunks)
    reranker = Reranker()

    test_query = "What was the operating margin trend across quarters?"

    print(f"\nQUERY: '{test_query}'\n")

    # Stage 1: Hybrid retrieval se wide net (top-10 candidates)
    candidates = retriever.search_hybrid(test_query, k=10)
    print("=" * 60)
    print("STAGE 1 -- Hybrid Retrieval (before reranking):")
    for i, r in enumerate(candidates):
        print(f"  {i+1}. [{r.score:.4f}] {r.chunk.chunk_id}: {r.chunk.text[:60]}...")

    # Stage 2: Cross-encoder se precise rerank (top-5 final)
    final_results = reranker.rerank(test_query, candidates, top_k=5)
    print("\n" + "=" * 60)
    print("STAGE 2 -- After Cross-Encoder Reranking (final top-5):")
    for r in final_results:
        moved = "  (moved up!)" if r.original_rank > final_results.index(r) + 1 else ""
        print(f"  [{r.rerank_score:.3f}] (was #{r.original_rank}) {r.chunk.chunk_id}: {r.chunk.text[:60]}...{moved}")