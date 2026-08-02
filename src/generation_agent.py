"""
generation_agent.py

YEH FILE KYA KARTI HAI:
Retrieved chunks (Step 3-4 se) aur numeric findings (Step 5 se) ko combine karke
LLM se ek analyst-style explanation generate karwati hai -- with citations.

CORE DESIGN PRINCIPLE (Phase 5 se -- confidence-gating, evidence-surfacer mindset):
  - LLM sirf EXPLANATION generate karta hai, kabhi raw numbers khud nahi banata
    (numbers hamesha numeric_tools.py se already-calculated aate hain)
  - LLM ko explicitly bola jata hai ki agar context mein kaafi info nahi hai,
    to "insufficient information" bole -- confidently wrong answer na de
  - Har claim ke saath source citation (chunk_id) attach karte hain traceability ke liye

WHY LOW TEMPERATURE (Phase 1 theory se):
  - Yeh factual/analytical output hai, creative nahi -- isliye temperature
    low (0.1-0.2) rakhte hain taaki consistent, focused response aaye
"""

import os
from dotenv import load_dotenv
from groq import Groq

from chunker import parse_all_documents
from retriever import HybridRetriever
from reranker import Reranker
from numeric_tools import extract_metrics_from_table, compute_qoq_delta, detect_anomaly

# .env file se GROQ_API_KEY load karta hai environment variable mein
load_dotenv()


class GenerationAgent:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY nahi mili. .env file check karo -- "
                "GROQ_API_KEY=your_key_here hona chahiye"
            )
        self.client = Groq(api_key=api_key)
        # llama-3.1-8b-instant -- Groq ka fast, free-tier model
        # Chhota model isliye choose kiya kyunki yeh task (explanation generation,
        # given already-retrieved context) complex reasoning nahi maangta -- yeh
        # latency/cost vs capability ka conscious tradeoff hai
        self.model_name = "llama-3.1-8b-instant"

    def generate_anomaly_explanation(self, anomaly_data: dict, supporting_chunks: list) -> str:
        """
        Ek statistical anomaly finding ko human-readable explanation mein convert karta hai,
        supporting narrative context (retrieved chunks) use karke.

        NOTE: anomaly_data pehle se calculated hai (numeric_tools.py se) -- LLM
        isko generate NAHI kar raha, sirf explain kar raha hai.
        """

        # Retrieved chunks ko ek context string mein format karte hain, saath
        # citation ke liye chunk_id bhi include karte hain
        context_text = "\n\n".join([
            f"[Source: {c.chunk_id}]\n{c.text}"
            for c in supporting_chunks
        ])

        # SYSTEM PROMPT -- yahan hi confidence-gating aur "evidence surfacer"
        # design philosophy ko explicitly LLM ko instruct kar rahe hain
        system_prompt = """You are a financial analysis assistant. Your job is to explain 
statistical findings using ONLY the provided context. Follow these rules strictly:

1. NEVER invent or calculate numbers yourself -- only use numbers given to you explicitly
2. Every claim must cite its source using the format [Source: chunk_id]
3. If the provided context does not explain WHY an anomaly occurred, say so explicitly -- 
   do not speculate or fill gaps with assumptions
4. You are surfacing evidence for a human analyst to review, not making a final judgment. 
   End your response with a note that this requires analyst verification.
5. Keep the tone factual and neutral, not alarmist."""

        user_prompt = f"""STATISTICAL FINDING (already calculated, do not recompute):
{anomaly_data}

RETRIEVED DOCUMENT CONTEXT:
{context_text}

Explain this finding: what happened, and whether the retrieved context explains why. 
Cite sources for every claim."""

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.15,  # Low -- factual/analytical task, consistency chahiye
            max_tokens=500,
        )

        return response.choices[0].message.content


if __name__ == "__main__":
    # FULL PIPELINE TEST: Retrieval + Numeric Tools + Generation, sab saath
    chunks = parse_all_documents("data")
    retriever = HybridRetriever(chunks)
    reranker = Reranker()
    agent = GenerationAgent()

    # Step A: Numeric tools se statistical anomaly nikalo (Step 5 se)
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    metrics = {tc.quarter: extract_metrics_from_table(tc.text, tc.quarter) for tc in table_chunks}

    q1, q2, q3 = metrics["Q1 2024"], metrics["Q2 2024"], metrics["Q3 2024"]
    anomaly = detect_anomaly(q3, [q1, q2], "ga_expense", std_dev_threshold=1.5)

    print("STATISTICAL FINDING (from numeric_tools.py):")
    print(anomaly)

    # Step B: Retrieval se relevant narrative context dhoondo (Step 3-4 se)
    query = "Why did General and Administrative expenses change in Q3?"
    candidates = retriever.search_hybrid(query, k=8)
    reranked = reranker.rerank(query, candidates, top_k=3)
    supporting_chunks = [r.chunk for r in reranked]

    print(f"\nSUPPORTING CONTEXT (top {len(supporting_chunks)} chunks retrieved):")
    for c in supporting_chunks:
        print(f"  - {c.chunk_id}")

    # Step C: LLM se explanation generate karwao (yeh naya step hai)
    print("\n" + "=" * 60)
    print("GENERATED EXPLANATION:")
    print("=" * 60)
    explanation = agent.generate_anomaly_explanation(anomaly, supporting_chunks)
    print(explanation)