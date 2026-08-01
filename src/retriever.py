"""
retriever.py

YEH FILE KYA KARTI HAI:
Hybrid retrieval system banati hai -- do tarah ke retrievers combine karke:
  1. BM25 (sparse/keyword) -- exact term matching, jaise "Operating Margin", "Q3"
  2. Dense embeddings (semantic) -- meaning-based matching, jaise "profitability"
     query se "Operating Margin" document match ho jaaye bina exact word ke

WHY HYBRID (Phase 2 theory se):
  - BM25 akela fail hota hai paraphrased/semantic queries pe
  - Dense akela fail hota hai exact-match queries pe (IDs, specific terms, numbers)
  - Dono ko combine karna real queries ke liye zaroori hai jo dono type ki hoti hain

FUSION METHOD: Reciprocal Rank Fusion (RRF)
  - Har retriever se ek RANKING milti hai (1st, 2nd, 3rd...)
  - RRF score = sum of 1/(k + rank) across both retrievers
  - Yeh scale-independent hai -- BM25 scores aur cosine-similarity scores
    alag scale pe hote hain, unhe directly add nahi kar sakte. Rank use karna safe hai.
"""

from dataclasses import dataclass
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from chunker import Chunk, parse_all_documents


@dataclass
class RetrievalResult:
    """Ek retrieved chunk, uske score aur kis method se mila iske saath."""
    chunk: Chunk
    score: float
    method: str  # "bm25", "dense", ya "hybrid"


class HybridRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks

        # ============ BM25 SETUP ============
        # BM25 ko tokenized text chahiye (list of words), raw string nahi
        # Simple whitespace + lowercase tokenization -- production mein better
        # tokenizer use karte (jaise NLTK), but yeh kaafi hai humare use-case ke liye
        tokenized_corpus = [c.text.lower().split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # ============ DENSE EMBEDDING SETUP ============
        # all-MiniLM-L6-v2 -- chhota (80MB), fast model, achha balance
        # speed aur quality ke beech. Production mein bada model (jaise
        # all-mpnet-base-v2) use karte agar accuracy zyada priority ho.
        print("Loading embedding model (pehli baar thoda time lagega)...")
        self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")

        # Saare chunks ko ek saath embed kar rahe hain (batch processing -- fast hai
        # ek-ek karke embed karne se)
        chunk_texts = [c.text for c in chunks]
        self.chunk_embeddings = self.embed_model.encode(chunk_texts)
        print(f"Indexed {len(chunks)} chunks (BM25 + Dense embeddings ready)\n")

    def search_bm25(self, query: str, k: int = 5) -> list[RetrievalResult]:
        """
        BM25 se top-k results. Query ko bhi same tarike se tokenize karte hain
        jaise documents ko kiya tha.
        """
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # scores array mein har chunk ka score hai (index se match karta hai self.chunks se)
        # argsort se descending order mein top-k indices nikalte hain
        top_indices = np.argsort(scores)[::-1][:k]

        return [
            RetrievalResult(chunk=self.chunks[i], score=float(scores[i]), method="bm25")
            for i in top_indices
        ]

    def search_dense(self, query: str, k: int = 5) -> list[RetrievalResult]:
        """
        Dense embedding se top-k results. Query ko embed karte hain, phir
        cosine similarity nikalte hain har chunk embedding ke saath.
        """
        query_embedding = self.embed_model.encode([query])
        similarities = cosine_similarity(query_embedding, self.chunk_embeddings)[0]

        top_indices = np.argsort(similarities)[::-1][:k]

        return [
            RetrievalResult(chunk=self.chunks[i], score=float(similarities[i]), method="dense")
            for i in top_indices
        ]

    def search_hybrid(self, query: str, k: int = 5, rrf_k: int = 60) -> list[RetrievalResult]:
        """
        BM25 aur Dense dono se retrieve karke Reciprocal Rank Fusion se combine karte hain.

        RRF FORMULA: score(chunk) = sum over each retriever of  1 / (rrf_k + rank)
        rrf_k=60 ek standard default hai RRF papers mein -- yeh higher-ranked results
        ko bahut zyada dominate nahi karne deta, thoda smoothing karta hai.
        """
        # Zyada candidates lo dono retrievers se (k se zyada), taaki fusion ke
        # baad bhi hume achhe k results milein
        bm25_results = self.search_bm25(query, k=k * 3)
        dense_results = self.search_dense(query, k=k * 3)

        # Har chunk_id ke liye RRF score accumulate karenge
        rrf_scores: dict[str, float] = {}
        chunk_lookup: dict[str, Chunk] = {}

        for rank, result in enumerate(bm25_results):
            cid = result.chunk.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1.0 / (rrf_k + rank + 1)
            chunk_lookup[cid] = result.chunk

        for rank, result in enumerate(dense_results):
            cid = result.chunk.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1.0 / (rrf_k + rank + 1)
            chunk_lookup[cid] = result.chunk

        # Sort by combined RRF score, descending
        sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

        return [
            RetrievalResult(chunk=chunk_lookup[cid], score=rrf_scores[cid], method="hybrid")
            for cid in sorted_ids[:k]
        ]


if __name__ == "__main__":
    # QUICK TEST -- teeno retrieval methods compare karte hain same query pe
    chunks = parse_all_documents("data")
    retriever = HybridRetriever(chunks)

    test_query = "What was the operating margin trend?"

    print(f"QUERY: '{test_query}'\n")

    print("=" * 60)
    print("BM25 RESULTS (keyword match):")
    for r in retriever.search_bm25(test_query, k=3):
        print(f"  [{r.score:.2f}] {r.chunk.chunk_id}: {r.chunk.text[:70]}...")

    print("\n" + "=" * 60)
    print("DENSE RESULTS (semantic match):")
    for r in retriever.search_dense(test_query, k=3):
        print(f"  [{r.score:.3f}] {r.chunk.chunk_id}: {r.chunk.text[:70]}...")

    print("\n" + "=" * 60)
    print("HYBRID RESULTS (RRF fusion):")
    for r in retriever.search_hybrid(test_query, k=3):
        print(f"  [{r.score:.4f}] {r.chunk.chunk_id}: {r.chunk.text[:70]}...")