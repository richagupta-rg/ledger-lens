"""
numeric_tools.py

YEH FILE KYA KARTI HAI:
Financial table chunks se numbers ko RELIABLY extract karti hai (regex se, LLM se
nahi), aur delta/comparison calculations karti hai pure Python math se.

WHY THIS EXISTS (Phase 1 + Phase 4 theory se):
  - LLMs tokenization ki wajah se numbers ke saath consistently accurate nahi
    hote (Phase 1 mein padha -- "1234" kabhi [12,34] kabhi [123,4] token banta hai)
  - Isliye finance jaise high-stakes domain mein, LLM ko RAW numbers generate
    karne ke liye kabhi trust nahi karna chahiye
  - Design pattern: "LLM ko tools do, LLM khud calculation na kare" (Phase 4
    ka tool-calling concept) -- yeh function LLM ke liye ek "calculator tool" hai
"""

import re
from dataclasses import dataclass


@dataclass
class FinancialMetrics:
    """Ek quarter ke saare numeric metrics, structured format mein."""
    quarter: str
    total_revenue: float
    cost_of_revenue: float
    gross_profit: float
    operating_expenses: float
    rnd_expense: float
    sales_marketing_expense: float
    ga_expense: float
    operating_income: float
    operating_margin_pct: float
    net_income: float
    net_margin_pct: float
    cash: float
    total_debt: float


def extract_metrics_from_table(table_text: str, quarter: str) -> FinancialMetrics:
    """
    Table chunk ke raw text se regex se numbers nikalta hai.

    HOW: Har metric ka ek fixed label hai table mein (jaise "Total Revenue"),
    hum us label ke baad wala number regex se dhoondhte hain. Yeh LLM se
    numbers "samjhne" ki koshish karne se zyada RELIABLE hai -- regex
    deterministic hai, LLM probabilistic.
    """

    def extract_value(label: str) -> float:
        # Pattern: label ke baad | phir number (with optional % ya decimal)
        # Example match: "Operating Margin                 | 18.8%" -> 18.8
        pattern = rf"{re.escape(label)}\s*\|\s*([\d.]+)%?"
        match = re.search(pattern, table_text)
        if not match:
            raise ValueError(f"Could not find '{label}' in table for {quarter}")
        return float(match.group(1))

    return FinancialMetrics(
        quarter=quarter,
        total_revenue=extract_value("Total Revenue"),
        cost_of_revenue=extract_value("Cost of Revenue"),
        gross_profit=extract_value("Gross Profit"),
        operating_expenses=extract_value("Operating Expenses"),
        rnd_expense=extract_value("- Research & Development"),
        sales_marketing_expense=extract_value("- Sales & Marketing"),
        ga_expense=extract_value("- General & Administrative"),
        operating_income=extract_value("Operating Income"),
        operating_margin_pct=extract_value("Operating Margin"),
        net_income=extract_value("Net Income"),
        net_margin_pct=extract_value("Net Margin"),
        cash=extract_value("Cash and Equivalents"),
        total_debt=extract_value("Total Debt"),
    )


def compute_qoq_delta(current: FinancialMetrics, previous: FinancialMetrics, field: str) -> dict:
    """
    Quarter-over-Quarter delta calculate karta hai kisi bhi field ke liye.
    Pure Python math -- koi LLM involvement nahi, isliye 100% accurate.

    Returns dict with absolute change aur percent change -- dono useful hain
    analyst ke liye (absolute = magnitude, percent = relative significance).
    """
    curr_val = getattr(current, field)
    prev_val = getattr(previous, field)

    absolute_change = curr_val - prev_val
    percent_change = (absolute_change / prev_val * 100) if prev_val != 0 else float("inf")

    return {
        "field": field,
        "previous_quarter": previous.quarter,
        "current_quarter": current.quarter,
        "previous_value": prev_val,
        "current_value": curr_val,
        "absolute_change": round(absolute_change, 2),
        "percent_change": round(percent_change, 2),
    }


def detect_anomaly(current: FinancialMetrics, historical: list[FinancialMetrics], field: str, std_dev_threshold: float = 2.0) -> dict:
    """
    STATISTICAL anomaly detection -- yeh LLM-based nahi hai, pure statistics hai.

    WHY STATISTICAL FIRST (design decision worth explaining in interview):
    Maine anomaly-detection ko do layers mein socha:
      1. Statistical check (yeh function) -- objective, mathematical, "kya yeh
         number historically unusual hai" -- std deviation se measure karta hai
      2. LLM explanation (baad mein generation_agent.py mein) -- statistical
         flag milne ke BAAD LLM ko bolte hain "iska context/explanation dhoondo"

    Yeh separation isliye zaroori hai kyunki agar hum LLM ko directly "anomaly
    dhoondo" bolte (bina statistical grounding ke), woh subjective/inconsistent
    judgment de sakta hai. Statistics pehle "WHAT is unusual" bata deta hai
    objectively, LLM phir "WHY" explain karta hai.
    """
    historical_values = [getattr(h, field) for h in historical]
    mean = sum(historical_values) / len(historical_values)

    # Standard deviation calculate kar rahe hain (population std dev, simple formula)
    variance = sum((v - mean) ** 2 for v in historical_values) / len(historical_values)
    std_dev = variance ** 0.5

    current_value = getattr(current, field)

    # Agar std_dev bahut chhota hai (jaise sirf 1-2 data points), division
    # by near-zero se bachne ke liye guard
    if std_dev < 0.01:
        z_score = 0
    else:
        z_score = (current_value - mean) / std_dev

    is_anomaly = abs(z_score) > std_dev_threshold

    return {
        "field": field,
        "quarter": current.quarter,
        "current_value": current_value,
        "historical_mean": round(mean, 2),
        "historical_std_dev": round(std_dev, 2),
        "z_score": round(z_score, 2),
        "is_anomaly": is_anomaly,
        "threshold_used": std_dev_threshold,
    }


if __name__ == "__main__":
    # QUICK TEST -- extract karo teeno quarters se, delta aur anomaly check karo
    from chunker import parse_all_documents

    chunks = parse_all_documents("data")
    table_chunks = [c for c in chunks if c.chunk_type == "table"]

    metrics_by_quarter = {}
    for tc in table_chunks:
        m = extract_metrics_from_table(tc.text, tc.quarter)
        metrics_by_quarter[tc.quarter] = m
        print(f"{tc.quarter}: Operating Margin = {m.operating_margin_pct}%, G&A = {m.ga_expense}")

    q2 = metrics_by_quarter["Q2 2024"]
    q3 = metrics_by_quarter["Q3 2024"]
    q1 = metrics_by_quarter["Q1 2024"]

    print("\n--- QoQ Delta: Operating Margin (Q2 -> Q3) ---")
    delta = compute_qoq_delta(q3, q2, "operating_margin_pct")
    print(delta)

    print("\n--- Anomaly Check: G&A Expense in Q3 (vs Q1, Q2 history) ---")
    anomaly = detect_anomaly(q3, [q1, q2], "ga_expense", std_dev_threshold=1.5)
    print(anomaly)