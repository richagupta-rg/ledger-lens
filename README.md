# Ledger Lens

An AI-powered financial document analysis system that helps analysts quickly 
surface anomalies and trends across multi-quarter financial filings — without 
replacing analyst judgment.

🔗 **[Live Demo](https://ledger-lens-yjempn5yznmnpgmpjkyc33.streamlit.app/)**

> **Status**: Core pipeline complete and deployed. Retrieval, agentic orchestration, 
> numeric analysis, and evaluation are all functional end-to-end.

## Why This Project

Financial documents (earnings reports, quarterly filings) are long, and important 
signals — anomalies, trend shifts — are often buried across unstructured narrative 
text and structured tables. Manually cross-referencing multiple quarters is 
time-consuming and error-prone.

Generic "chat with PDF" tools fall short here for three reasons:
1. Tables and narrative text need different handling — naive chunking corrupts numbers
2. LLMs are not reliable at arithmetic (tokenization makes multi-digit math error-prone)
3. Complex comparative queries ("compare Q3 vs Q4 margin trends") need multi-step 
   reasoning, not single-shot retrieval

**Design philosophy**: This system is built to be an evidence-surfacer, not a 
decision-maker. It flags statistical anomalies with source citations — the analyst 
makes the final call.

## Architecture
Document (.txt, 10-Q style)
|
v
[Structure-Aware Chunker] --> Table chunks (kept whole) + Narrative chunks (paragraph-level)
|
v
[Hybrid Retriever] --> BM25 (keyword) + Dense Embeddings (semantic) --> RRF Fusion
|
v
[Cross-Encoder Reranker] --> Precise top-k reranking
|
v
[Numeric Tools] --> Regex-based extraction + Statistical anomaly detection (z-score)
|
v
[Generation Agent] --> (in progress) LLM explains flagged anomalies with citations

## Features Implemented So Far

- **Structure-aware chunking**: Tables preserved as single units; narrative text 
  split at paragraph boundaries (not fixed-size cutting that corrupts context)
- **Hybrid retrieval**: BM25 (sparse/keyword) + Dense embeddings (semantic), 
  combined via Reciprocal Rank Fusion — handles both exact-term and paraphrased queries
- **Cross-encoder reranking**: Two-stage funnel (fast bi-encoder retrieval → precise 
  cross-encoder rerank) for better top-k accuracy
- **Statistical anomaly detection**: Z-score based detection, decoupled from LLM — 
  numbers are extracted and calculated in pure Python, never LLM-generated, to 
  eliminate hallucination risk on financial figures

## Tech Stack

| Component | Choice | Why |
|---|---|---|
| Sparse retrieval | `rank_bm25` | Keyword/exact-match search |
| Dense embeddings | `sentence-transformers` (all-MiniLM-L6-v2) | Fast, good speed/quality balance |
| Reranking | Cross-encoder (`ms-marco-MiniLM-L-6-v2`) | Precision on final candidates |
| Numeric extraction | Regex + Python | Deterministic, no hallucination risk |
| Language | Python 3.12 | — |

## Project Structure
ledger-lens/
├── data/ # Sample financial documents (synthetic, 3 quarters)
├── src/
│ ├── chunker.py # Structure-aware document chunking
│ ├── retriever.py # Hybrid BM25 + Dense retrieval with RRF fusion
│ ├── reranker.py # Cross-encoder reranking
│ └── numeric_tools.py # Numeric extraction + statistical anomaly detection
├── evals/ # Evaluation question sets (in progress)
├── docs/
│ └── DECISIONS.md # Full design decision log with reasoning for each choice
└── requirements.txt

## Setup

```bash
git clone https://github.com/richagupta-rg/ledger-lens.git
cd ledger-lens
python -m venv venv
venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

## Running

```bash
python src/chunker.py        # Test chunking
python src/retriever.py      # Test hybrid retrieval
python src/reranker.py       # Test reranking pipeline
python src/numeric_tools.py  # Test numeric extraction + anomaly detection
```

## Design Decisions

See [`docs/DECISIONS.md`](docs/DECISIONS.md) for the full reasoning behind every 
architectural choice — why hybrid retrieval over pure semantic search, why RRF 
over weighted score averaging, why numeric calculation is kept out of the LLM's hands, 
and more.

## Roadmap

- [✅] LLM-based generation agent (with citation-linked output)
- [✅] Multi-agent query planner for complex comparative queries
- [✅] Evaluation harness (precision/recall/MRR + groundedness scoring)
- [✅] Simple UI for demo purposes