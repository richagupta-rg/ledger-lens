"""
planner_agent.py

YEH FILE KYA KARTI HAI:
Ek complex user query ko LLM se DECOMPOSE karwati hai chhote, structured
sub-steps mein -- jaise "retrieve context", "compute delta", "check anomaly".

WHY THIS EXISTS (Phase 4 theory se -- agentic orchestration):
  - Single-shot RAG sirf simple lookup queries handle kar sakta hai
  - Complex queries (jaise "Q1 vs Q3 compare karo aur anomaly batao") mein
    MULTIPLE steps chahiye: retrieval + calculation + anomaly-check + synthesis
  - Planner yeh decide karta hai KAUNSE steps chahiye aur KIS ORDER mein,
    phir orchestrator.py unhe actually execute karta hai

DESIGN CHOICE -- FIXED ACTION VOCABULARY:
  LLM ko free-form plan banane nahi dete -- ek FIXED set of actions dete hain
  jo LLM choose kar sakta hai. Yeh isliye kyunki agar LLM khud naye action-names
  invent kare, orchestrator unhe execute nahi kar payega (hallucinated tool call
  ka classic failure mode, Phase 4 mein padha tha). Fixed vocabulary = predictable,
  executable plans.
"""

import os
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# YEH FIXED ACTIONS HAIN JO PLANNER CHOOSE KAR SAKTA HAI -- orchestrator.py
# mein inhi ka implementation hoga. LLM sirf INHI mein se choose karega.
AVAILABLE_ACTIONS = """
- retrieve_context(query: str) -> fetches relevant narrative/table chunks for a query
- compute_delta(metric: str, quarter_a: str, quarter_b: str) -> calculates change between two quarters for a metric (metric options: total_revenue, operating_margin_pct, net_margin_pct, ga_expense, rnd_expense, cash)
- detect_anomaly(metric: str, quarter: str) -> checks if a metric value is a statistical outlier vs historical data
"""


class PlannerAgent:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        self.client = Groq(api_key=api_key)
        self.model_name = "llama-3.1-8b-instant"

    def create_plan(self, user_query: str) -> list[dict]:
        """
        User ke complex query ko ek JSON plan mein todta hai -- list of steps,
        har step ek fixed action ke saath.

        Returns: list of dicts, e.g.:
        [
          {"action": "compute_delta", "params": {"metric": "operating_margin_pct", "quarter_a": "Q2 2024", "quarter_b": "Q3 2024"}},
          {"action": "detect_anomaly", "params": {"metric": "ga_expense", "quarter": "Q3 2024"}},
          {"action": "retrieve_context", "params": {"query": "explanation for margin decline"}}
        ]
        """

        system_prompt = f"""You are a query planner for a financial analysis system. 
Break down the user's query into a sequence of steps using ONLY these available actions:

{AVAILABLE_ACTIONS}

IMPORTANT CONSTRAINTS:
- The ONLY valid quarters in this system are: "Q1 2024", "Q2 2024", "Q3 2024". 
  No other quarter or year exists in the data (no 2023 data, no Q4 2024). 
  NEVER reference a quarter outside this list, even if the user's query implies 
  a year-over-year comparison -- if the needed quarter doesn't exist, simply 
  don't create a step for it.
- For SIMPLE single-fact lookup queries (e.g. "what was revenue in Q1"), use 
  ONLY a retrieve_context step. Do NOT add compute_delta or detect_anomaly 
  unless the user explicitly asks for a comparison, change, or anomaly check.
- Only use compute_delta when the user asks to compare TWO quarters that both 
  exist in the valid list above.
- Only use detect_anomaly when the user asks if something is unusual/anomalous.

Rules:
- Output ONLY valid JSON, no other text, no markdown code fences
- Output format: a JSON list of objects, each with "action" and "params" keys
- Use ONLY the actions listed above -- do not invent new actions
- Quarters must be formatted like "Q1 2024", "Q2 2024", "Q3 2024"
- Keep the plan minimal -- only include steps actually needed to answer the query
- Always include at least one retrieve_context step if the query asks "why" something happened"""

        user_prompt = f"User query: {user_query}\n\nProvide the JSON plan."

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,  # Bahut low -- plan generation deterministic hona chahiye
            max_tokens=400,
        )

        raw_output = response.choices[0].message.content.strip()

        # LLM kabhi-kabhi ```json ... ``` fences add kar deta hai bawajood
        # instruction ke -- safety ke liye strip kar rahe hain
        if raw_output.startswith("```"):
            raw_output = raw_output.split("```")[1]
            if raw_output.startswith("json"):
                raw_output = raw_output[4:]

        try:
            plan = json.loads(raw_output)
            return plan
        except json.JSONDecodeError:
            # GRACEFUL FAILURE (Phase 4 -- failure handling design):
            # Agar LLM ne invalid JSON diya, hum crash nahi karte -- ek
            # safe default plan return karte hain (sirf retrieval).
            print(f"[WARNING] Planner returned invalid JSON, falling back to simple retrieval. Raw output: {raw_output}")
            return [{"action": "retrieve_context", "params": {"query": user_query}}]


if __name__ == "__main__":
    planner = PlannerAgent()

    test_queries = [
        "Why did operating margin drop in Q3 compared to Q2?",
        "Is the G&A expense in Q3 unusual?",
        "Compare revenue growth from Q1 to Q3 and tell me if anything looks off",
    ]

    for q in test_queries:
        print(f"QUERY: {q}")
        plan = planner.create_plan(q)
        print("PLAN:")
        print(json.dumps(plan, indent=2))
        print("-" * 60)