"""
orchestrator.py

YEH FILE KYA KARTI HAI:
Planner ka JSON plan leti hai aur har step ko ACTUALLY EXECUTE karti hai --
retrieval chalati hai, numeric calculations karti hai -- phir saare results ko
Generation Agent ko deti hai final, synthesized answer banane ke liye.

WHY THIS IS THE "CENTRAL ORCHESTRATOR" PATTERN (Phase 4 theory se):
  - Planner = "kya karna hai" decide karta hai (brain)
  - Orchestrator = "actually karta hai" (hands) -- har action ko real function
    call mein translate karta hai
  - Generation Agent = "results ko explain karta hai" (voice)
  Yeh separation of concerns hai -- teeno agents ka apna clear role hai,
  jaisa AarthMitra mein bhi tha (orchestrator + specialized micro-agents)
"""

from chunker import parse_all_documents
from retriever import HybridRetriever
from reranker import Reranker
from numeric_tools import extract_metrics_from_table, compute_qoq_delta, detect_anomaly
from planner_agent import PlannerAgent
from generation_agent import GenerationAgent


class Orchestrator:
    def __init__(self):
        print("Initializing Ledger Lens pipeline...\n")
        self.chunks = parse_all_documents("data")
        self.retriever = HybridRetriever(self.chunks)
        self.reranker = Reranker()
        self.planner = PlannerAgent()
        self.generator = GenerationAgent()

        # Saare quarters ke numeric metrics precompute kar rahe hain startup pe --
        # baar-baar table parse karne se better hai ek baar karke cache rakhna
        table_chunks = [c for c in self.chunks if c.chunk_type == "table"]
        self.metrics_by_quarter = {
            tc.quarter: extract_metrics_from_table(tc.text, tc.quarter)
            for tc in table_chunks
        }
        print(f"Ready. Loaded {len(self.chunks)} chunks across {len(self.metrics_by_quarter)} quarters.\n")

    def _execute_step(self, step: dict) -> dict:
        """
        Ek single plan-step ko execute karta hai, action type ke hisaab se
        sahi function call karta hai. Yeh "router" hai jo planner ke abstract
        action-name ko real Python function mein map karta hai.
        """
        action = step.get("action")
        params = step.get("params", {})

        if action == "retrieve_context":
            query = params.get("query", "")
            candidates = self.retriever.search_hybrid(query, k=8)
            reranked = self.reranker.rerank(query, candidates, top_k=3)
            chunks = [r.chunk for r in reranked]
            return {"type": "context", "chunks": chunks}

        elif action == "compute_delta":
            metric = params.get("metric")
            q_a = params.get("quarter_a")
            q_b = params.get("quarter_b")

            # FAILURE HANDLING: agar quarter data available nahi hai (LLM ne
            # galat quarter name generate kar diya), crash mat karo -- error
            # ko structured result mein wrap karo taaki upstream handle kar sake
            if q_a not in self.metrics_by_quarter or q_b not in self.metrics_by_quarter:
                return {"type": "delta", "error": f"Data not available for {q_a} or {q_b}"}

            delta = compute_qoq_delta(
                self.metrics_by_quarter[q_b], self.metrics_by_quarter[q_a], metric
            )
            return {"type": "delta", "result": delta}

        elif action == "detect_anomaly":
            metric = params.get("metric")
            quarter = params.get("quarter")

            if quarter not in self.metrics_by_quarter:
                return {"type": "anomaly", "error": f"Data not available for {quarter}"}

            current = self.metrics_by_quarter[quarter]
            historical = [m for q, m in self.metrics_by_quarter.items() if q != quarter]

            if not historical:
                return {"type": "anomaly", "error": "No historical data to compare against"}

            anomaly = detect_anomaly(current, historical, metric, std_dev_threshold=1.5)
            return {"type": "anomaly", "result": anomaly}

        else:
            # UNKNOWN ACTION -- graceful handling agar planner ne kisi wajah se
            # invalid action bhej diya (safety net, Phase 4 failure handling)
            return {"type": "error", "error": f"Unknown action: {action}"}
    
    def _validate_plan(self, plan: list[dict]) -> list[dict]:
        """
        VALIDATION LAYER -- yeh LLM ke output pe BLIND TRUST nahi karta.

        WHY THIS EXISTS: Maine planner ke prompt mein instruction diya tha ki
        sirf Q1/Q2/Q3 2024 quarters valid hain -- lekin practically dekha ki
        chhota LLM (8B, free-tier) instructions ko HAMESHA follow nahi karta,
        chahe explicitly bola ho. Yeh normal LLM limitation hai.

        DESIGN LESSON: Prompt-level instructions ek "soft" guardrail hain --
        reliable guarantee ke liye CODE-level validation chahiye (defense in
        depth). Yeh function har step ko check karta hai, agar invalid quarter
        reference kare (jo self.metrics_by_quarter mein exist nahi karta),
        us step ko silently DROP kar deta hai -- execute hi nahi hone dete,
        LLM ke bharose nahi rehte.
        """
        valid_quarters = set(self.metrics_by_quarter.keys())
        validated_plan = []

        for step in plan:
            action = step.get("action")
            params = step.get("params", {})

            if action == "compute_delta":
                q_a, q_b = params.get("quarter_a"), params.get("quarter_b")
                if q_a not in valid_quarters or q_b not in valid_quarters:
                    print(f"[VALIDATION] Dropping invalid compute_delta step: {q_a}, {q_b} (not in {valid_quarters})")
                    continue  # yeh step plan mein include hi nahi hoga

            elif action == "detect_anomaly":
                q = params.get("quarter")
                if q not in valid_quarters:
                    print(f"[VALIDATION] Dropping invalid detect_anomaly step: {q} (not in {valid_quarters})")
                    continue

            validated_plan.append(step)

        # SAFETY NET: agar validation ke baad plan khali reh jaaye (sab steps
        # invalid the), ek fallback retrieval step guarantee karte hain --
        # taaki system kam se kam kuch context to de sake, khali response na de
        if not validated_plan:
            validated_plan.append({"action": "retrieve_context", "params": {"query": "general query"}})

        return validated_plan
    
    def run_query(self, user_query: str) -> str:
        """
        FULL PIPELINE: query -> plan -> execute steps -> synthesize final answer

        Yeh hi function hai jo poore system ka entry point hai -- user query
        andar jaati hai, final analyst-ready explanation bahar aata hai.
        """
        print(f"QUERY: {user_query}\n")

        # STEP 1: Plan banao
        raw_plan = self.planner.create_plan(user_query)
        print(f"RAW PLAN: {raw_plan}\n")

        # STEP 1.5: Plan ko VALIDATE karo -- LLM pe blind trust nahi karte
        plan = self._validate_plan(raw_plan)
        print(f"VALIDATED PLAN: {plan}\n")

        # STEP 2: Har step execute karo, results collect karo
        numeric_results = []
        all_chunks = []

       
        for step in plan:
            result = self._execute_step(step)
            if result["type"] == "context":
                all_chunks.extend(result["chunks"])
            elif result["type"] in ("delta", "anomaly"):
                # DEFENSIVE CHECK: agar is step mein "error" key hai (jaise
                # invalid quarter reference), isse LLM ko bilkul mat bhejo --
                # sirf log karo aur skip karo. Yeh isliye zaroori hai kyunki
                # LLM (planner) ka instruction-following kabhi-kabhi imperfect
                # hota hai -- humein orchestrator level pe bhi safety chahiye,
                # sirf prompt-level instructions pe depend nahi kar sakte.
                if "error" in result:
                    print(f"[STEP SKIPPED] {result['error']}")
                else:
                    numeric_results.append(result)
            elif result["type"] == "error":
                print(f"[STEP FAILED] {result['error']}")   

        # STEP 3: Duplicate chunks hata do (agar multiple retrieve steps ne
        # same chunk laaya ho) -- chunk_id se dedupe
        seen_ids = set()
        unique_chunks = []
        for c in all_chunks:
            if c.chunk_id not in seen_ids:
                unique_chunks.append(c)
                seen_ids.add(c.chunk_id)

        # STEP 4: Generation agent ko sab kuch deke final answer banwao
        combined_findings = numeric_results if numeric_results else "No specific numeric computation was needed for this query -- answer directly from the retrieved context below."

        final_answer = self.generator.generate_anomaly_explanation(
            anomaly_data=combined_findings,
            supporting_chunks=unique_chunks,
        )

        return final_answer


if __name__ == "__main__":
    orchestrator = Orchestrator()

    # END-TO-END TEST -- complex query jo multiple steps maangta hai
    query = "Compare operating margin from Q2 to Q3 and tell me if the G&A expense change looks unusual."

    answer = orchestrator.run_query(query)

    print("=" * 60)
    print("FINAL ANSWER:")
    print("=" * 60)
    print(answer)