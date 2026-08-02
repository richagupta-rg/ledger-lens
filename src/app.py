"""
app.py

YEH FILE KYA KARTI HAI:
Ek simple web UI banati hai (Streamlit se) taaki poora pipeline demo-able ho --
terminal output ke bajaye, ek clean interface mein query type karo aur answer
+ citations dikhein.

WHY STREAMLIT: Fast to build, koi HTML/CSS/JS nahi likhna padta, Python se
directly UI ban jaati hai -- demo/prototype ke liye ideal, production-grade
frontend ke liye nahi (jo React/etc use karta).

NOTE: @st.cache_resource decorator use kar rahe hain taaki Orchestrator
(jisme embedding model, cross-encoder, sab load hote hain -- SLOW operation)
sirf EK BAAR initialize ho, har naye query pe dobara na banaye. Yeh
Streamlit ka standard pattern hai heavy objects ke liye.
"""

import streamlit as st
from orchestrator import Orchestrator

st.set_page_config(page_title="Ledger Lens", page_icon="📊", layout="wide")

st.title("📊 Ledger Lens")
st.caption("AI-powered financial document analysis — surfaces evidence, doesn't make the final call")


@st.cache_resource
def load_orchestrator():
    """
    Orchestrator ko sirf EK BAAR load karta hai (Streamlit cache) -- warna
    har query pe embedding model + cross-encoder dobara load hote, jo
    bahut slow hota (10-15 second per query instead of instant).
    """
    return Orchestrator()


with st.spinner("Loading pipeline (embedding model, cross-encoder, etc.)..."):
    orchestrator = load_orchestrator()

st.success("Ready! Ask a question about Aravali Tech Ltd's Q1-Q3 2024 financials.")

# Example queries taaki demo dete waqt tumhe type na karna pade -- click karke use ho jaayein
if "query_input" not in st.session_state:
    st.session_state.query_input = ""

st.markdown("**Try an example:**")
example_queries = [
    "Compare operating margin from Q2 to Q3 and tell me if the G&A expense change looks unusual.",
    "What was the total revenue in Q1 2024?",
    "Why did operating expenses increase significantly in Q3 2024?",
]
cols = st.columns(len(example_queries))
for i, col in enumerate(cols):
    if col.button(example_queries[i][:40] + "...", key=f"ex_{i}"):
        # Session state DIRECTLY update kar rahe hain widget create hone
        # se pehle -- isliye naya value turant box mein reflect hoga
        st.session_state.query_input = example_queries[i]

query = st.text_input(
    "Your question:",
    key="query_input",  # <-- yeh key hi asli fix hai
    placeholder="e.g. What was the net income trend across quarters?",
)

if st.button("Analyze", type="primary") and query:
    with st.spinner("Planning → Retrieving → Computing → Generating..."):
        answer = orchestrator.run_query(query)

    st.markdown("### Answer")
    st.write(answer)

    st.caption(
        "⚠️ This is a decision-support tool. Findings are surfaced for analyst "
        "review, not a final judgment."
    )