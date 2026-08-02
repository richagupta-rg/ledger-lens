# Ledger Lens — Design Decisions Log

## Setup
- **Virtual environment use kiya**: Project ke dependencies ko system-wide Python 
  se isolate karne ke liye — dusre projects ke packages se conflict na ho.
- **Packages chosen**:
  - `rank_bm25` — keyword/exact-match retrieval (BM25 algorithm)
  - `sentence-transformers` — text ko embeddings mein convert karne ke liye (semantic search)
  - `scikit-learn` — cosine similarity calculation ke liye
  - `numpy` — vector math ke liye

## Why this project exists (origin story)
Financial documents (earnings reports) bahut lambe hote hain aur important signals 
(anomalies, trends) unstructured text aur tables ke beech buried hote hain. Manual 
cross-referencing time-consuming aur error-prone hai. 

Generic "chat with PDF" isliye reject kiya kyunki:
1. Tables aur narrative text ko same tareeke se treat karna numbers ko corrupt karta hai
2. LLM agar khud calculation kare to hallucination risk high hai financial numbers mein
3. Complex comparative queries (jaise "3 quarters ka trend + anomaly") single-shot RAG 
   se solve nahi hoti — multi-step reasoning chahiye

Design philosophy: System "final decision-maker" nahi, "evidence surfacer" hai — 
anomalies flag karta hai with citation, final judgement human analyst ka hota hai.



## Step 1: Synthetic Data Creation

**What**: 3 quarterly financial reports (Q1, Q2, Q3 2024) for a fictional company 
"Aravali Tech Ltd" — realistic 10-Q structure (Financial Table + MD&A narrative + Risk Factors).

**Why synthetic data instead of real SEC filings**:
- Real filings' PDF parsing adds unrelated complexity (layout extraction, OCR issues)
- With synthetic data, anomalies can be planted deliberately → gives a measurable, 
  known ground truth for testing anomaly detection later
- With real data, I wouldn't know what the "correct" flagged anomaly should be

**Deliberately planted anomalies (Q3 2024)** — this is my eval ground truth:
1. **G&A Expense Spike**: Jumped from ~20 Cr (Q1, Q2) to 65.5 Cr (Q3) — a 3x increase 
   with zero explanation in the narrative text. Classic "unexplained expense spike" 
   red flag pattern.
2. **Narrative-Numeric Mismatch**: Operating margin dropped from 19.1% (Q2) to 9.0% (Q3) — 
   more than halved — but the MD&A text still says "performed in line with expectations" 
   and "consistent with prior quarters." This mismatch between tone and numbers is a 
   real red-flag pattern analysts watch for.

**Interview talking point**: "I used eval-driven development — I planted known anomalies 
first so I could objectively measure whether my anomaly detection actually works, rather 
than relying on subjective judgment of output quality."


## Step 2: Structure-Aware Chunking

**What**: Documents ko dumb fixed-size chunks (jaise "har 500 characters") ki jagah 
structure ke hisaab se chunk kiya — tables ek unit, narrative paragraph-level.

**Why**: Fixed-size chunking financial tables ko beech mein kaat deti — jaise 
"Operating Margin" header ek chunk mein reh jaata aur "18.8%" value agle chunk mein 
chali jaati, jisse retrieval ke time context incomplete milta.

**Design tradeoff I made**: Table-vs-narrative detection ke liye simple heuristic 
(keyword match "HIGHLIGHTS") use kiya kyunki dataset controlled tha. Production system 
mein main regex pattern (pipe-separated `|` values detect karna) ya ek chhota classifier 
use karta, agar document formats inconsistent hote.

**Result**: 22 total chunks — 3 table chunks (1 per quarter, poore intact) + 19 
narrative chunks (paragraph-level, sentence kabhi beech mein nahi kata).

**Interview line**: "Maine structure-aware chunking implement ki kyunki financial 
tables mein rows independently meaningless hote hain — 'Operating Margin: 18.8%' 
sirf tab meaningful hai jab poori table context ke saath ho."

## Step 3: Hybrid Retrieval (BM25 + Dense + RRF Fusion)

**What**: Do retrieval methods banaye — BM25 (sparse/keyword) aur Dense embeddings 
(semantic), phir Reciprocal Rank Fusion (RRF) se combine kiya.

**Why hybrid over single method**: BM25 exact terms (jaise "Operating Margin", 
specific quarter names) achhe se pakadta hai but paraphrased queries miss kar sakta hai. 
Dense semantic meaning pakadta hai but exact numeric/ID matches mein kamzor hota hai. 
Real financial queries dono type ki hoti hain.

**Why RRF over weighted score averaging**: BM25 scores aur cosine-similarity scores 
completely different scales pe hote hain (BM25 unbounded, cosine -1 to 1) — directly 
weighted-average nahi kar sakte bina normalize kiye. RRF rank-position use karta hai, 
jo scale-independent hai — isliye zyada robust aur simple approach hai.

**Model choice**: all-MiniLM-L6-v2 embedding model — chhota (80MB), fast, achha 
speed/quality balance. Production mein bada model (all-mpnet-base-v2) consider karta 
agar latency budget flexible hota.

**Interview line**: "Maine RRF choose kiya weighted averaging ke bajaye kyunki BM25 
aur cosine similarity scores ka scale alag hota hai — RRF sirf rank position use karta 
hai, jo dono retrievers ke beech fair comparison deta hai bina normalization ki 
complexity ke."


Pehle samjho kya banayenge: Hybrid retrieval se humein top-15 candidates milte hain (fast but approximate). Ab ek cross-encoder model use karenge jo query aur har candidate ko saath mein dekhkar precise relevance score deta hai — phir top-5 final nikalenge.

Farak yaad karo bi-encoder (jo abhi use kiya) vs cross-encoder mein: Bi-encoder query aur document ko alag-alag embed karta hai (fast, precompute ho sakta hai). Cross-encoder dono ko ek saath model mein daalta hai (slow, but interaction capture karta hai — zyada accurate). Isiliye funnel: pehle bi-encoder se fast filter, phir cross-encoder se precise rerank sirf chhote set pe.


## Step 4: Cross-Encoder Reranking

**What**: Hybrid retrieval se top-10 candidates liye, cross-encoder model 
(ms-marco-MiniLM-L-6-v2) se dobara score kiya, top-5 final nikale.

**Why two-stage instead of cross-encoder directly on all chunks**: Cross-encoder 
har query-document pair ko FRESH compute karta hai (precompute/cache nahi kar sakte, 
kyunki query aur document ek saath process hote hain). Chhote dataset (22 chunks) mein 
yeh technically possible hota, but maine jaan-boojhkar two-stage funnel design follow 
kiya kyunki real-world mein (lakhon documents) cross-encoder ko sab par chalana 
impossible slow hoga -- yeh production-realistic pattern practice karne ke liye kiya.

**Bi-encoder vs Cross-encoder tradeoff**:
- Bi-encoder (retriever.py mein): query, document ALAG embed hote hain -- fast, 
  scalable, but interaction miss karta hai
- Cross-encoder (yahan): query+document EK SAATH process hote hain -- slow, 
  but bahut precise kyunki model dono ko simultaneously dekh sakta hai

**Interview line**: "Maine funnel design use kiya -- pehle fast bi-encoder se wide 
net daala (top-10), phir slow but precise cross-encoder se narrow kiya (top-5). Yeh 
speed aur accuracy dono ka balance deta hai, jo lakhon-documents scale pe zaroori hota hai."

## Step 5: Numeric Extraction + Statistical Anomaly Detection

**What**: LLM se independent numeric tools banaye -- regex-based table extraction, 
delta calculation, aur z-score based statistical anomaly detection.

**Why LLM ko numbers calculate nahi karne diye**: LLMs tokenization ki wajah se 
consistently accurate nahi hote arithmetic mein. Finance domain mein ek galat number 
ka business-impact real hai, isliye maine explicit design choice ki -- LLM sirf 
explanation/narrative generate karega, saare calculations Python se honge.

**Two-layer anomaly detection design**:
1. Statistical layer (z-score) -- objective, "WHAT is unusual" 
2. LLM explanation layer (next step mein) -- statistical flag milne ke baad, 
   "WHY might this have happened" explain karta hai

Yeh separation isliye zaroori hai: agar LLM ko directly "anomaly dhoondo" bolte 
bina statistical grounding ke, judgment subjective/inconsistent hota. Statistics 
pehle objectively "kya unusual hai" establish karta hai.

**Result on test data**: System ne dono planted anomalies correctly identify kiye:
- Operating margin: -52.88% QoQ change (Q2->Q3)
- G&A expense: z-score = 227 (extreme statistical outlier)

**Interview line**: "Maine numeric calculation ko explicitly LLM se separate rakha 
-- ek dedicated Python tool banaya jo LLM 'call' karta hai jab number chahiye hote 
hain, taaki hallucination risk zero ho us critical path pe."


## Step 6: LLM Generation Agent (Groq + Llama 3.1)

**What**: LLM (Llama 3.1 8B via Groq's free API) ko integrate kiya statistical 
findings + retrieved context ko human-readable, cited explanation mein convert karne ke liye.

**Why Groq**: Free tier, fast inference, no cost barrier for a student project. 
Model choice (8B, "instant" variant): task complex reasoning nahi maangta (explanation 
given already-retrieved context) -- chhota/fast model sufficient hai, latency/cost 
tradeoff conscious decision tha.

**Critical design constraint enforced via system prompt**:
1. LLM never invents/calculates numbers -- numbers always pre-computed by numeric_tools.py
2. Every claim must cite source chunk_id
3. If context doesn't explain the "why," LLM must say so explicitly rather than speculate
4. Output always frames itself as evidence for analyst review, not a final verdict

**Why this matters**: This is the practical implementation of my "evidence-surfacer, 
not decision-maker" design philosophy -- enforced directly in the prompt, not just 
as a marketing claim.

**Temperature**: 0.15 (low) -- factual/analytical output needs consistency, not creativity.

**Interview line**: "I explicitly instructed the model to acknowledge gaps rather than 
fill them with plausible-sounding speculation -- in finance, a confident wrong answer 
is worse than an honest 'I don't have enough information.'"

## Step 7: Planner Agent (Query Decomposition)

**What**: LLM-based planner jo complex user query ko structured JSON plan mein 
todta hai -- fixed action vocabulary use karke (retrieve_context, compute_delta, 
detect_anomaly).

**Why fixed action vocabulary instead of free-form planning**: Agar LLM ko khुली 
choodh dete plan banane ke liye, woh aise action-names "invent" kar sakta tha jo 
orchestrator ke paas implement hi nahi hote -- yeh hallucinated tool call ka classic 
failure mode hai. Fixed vocabulary guarantee karta hai ki jo bhi plan LLM banaye, 
woh executable hoga.

**Failure handling**: Agar LLM invalid JSON return kare (parsing fail ho), system 
crash nahi karta -- ek safe fallback plan (sirf retrieval) use karta hai. Yeh 
production-thinking dikhata hai: agent pipeline mein ek step fail hone se poora 
system nahi girna chahiye.

**Why very low temperature (0.1) for planning specifically**: Plan generation mein 
determinism critical hai -- same query se roughly same plan aana chahiye. Creative 
variation yahan galat hai, generation step (jahan temperature 0.15 use kiya) se bhi 
zyada strict rakha.

**Interview line**: "Maine planner ko ek constrained action-space diya, poori 
freedom nahi -- taaki generated plans hamesha executable hon. Yeh trade-off hai 
flexibility ke against reliability -- finance jaisa domain mein reliability zyada 
important hai."


## Step 8: Orchestrator (Central Coordination Pattern)

**What**: Ek Orchestrator class jo Planner ke JSON plan ko actually execute 
karta hai -- har action (retrieve_context, compute_delta, detect_anomaly) ko 
real function call mein map karta hai, results collect karke Generation Agent 
ko synthesis ke liye deta hai.

**Why three separate agents (Planner, Orchestrator, Generator) instead of one 
monolithic function**: Separation of concerns -- Planner sirf "kya karna hai" 
decide karta hai, Orchestrator "actually execute" karta hai, Generator "explain" 
karta hai. Yeh modular design debugging aasan banata hai (agar galat plan bana, 
Planner dekho; agar execution fail hui, Orchestrator dekho; agar explanation 
galat hai, Generator dekho) aur future mein naye actions add karna easy hai.

**Failure handling at execution layer**: Agar planner ne invalid quarter-name 
generate kar diya (hallucination), Orchestrator crash nahi karta -- structured 
error return karta hai jo upstream logged/handled hota hai. Pipeline ka ek step 
fail hone se poora system down nahi hota.

**Interview line**: "Maine explicitly teen roles alag rakhe -- planning, execution, 
aur explanation -- taaki agar kisi query pe result galat aaye, main pinpoint kar 
sakoon ki teen mein se kaunsa layer fail hua. Yeh debuggability ke liye critical 
design choice thi."


## Milestone: End-to-End Test Result

Query: "Compare operating margin from Q2 to Q3 and tell me if the G&A expense 
change looks unusual."

Planner correctly decomposed this into 4 steps (retrieval + 2 delta computations 
+ anomaly detection) without being explicitly told how many steps to use.

System correctly identified both planted anomalies with accurate numbers 
(222.66% G&A increase, z-score 227.0) AND correctly stated that the retrieved 
narrative context did not explain the cause -- rather than fabricating a plausible-
sounding explanation. This is the confidence-gating design working as intended: 
the system surfaced evidence and explicitly flagged the information gap for 
analyst review, instead of hallucinating a reason.

**This is the single best demo moment in the project** -- it proves the "evidence 
surfacer, not decision maker" design philosophy is implemented in actual system 
behavior, not just documentation.

## Step 9: Evaluation Harness

**What**: 10-question eval set banaya (ground truth ke saath), do metrics measure kiye:
1. Retrieval Precision@3 -- top-3 retrieved chunks mein kitne sahi quarter se hain
2. End-to-end pass rate -- kya final answer mein expected keyword present hai

**Why quarter-based relevance instead of exact chunk_id**: Narrative chunk IDs 
runtime pe generate hote hain (counter-based), unhe pre-determine karna fragile 
hota. Quarter-level relevance zyada robust ground-truth hai jo bina system run 
kiye bhi define kiya ja sakta hai.

**Limitation I'm explicitly acknowledging**: End-to-end eval keyword-matching use 
karta hai groundedness proxy ke roop mein, na ki full LLM-as-judge (jo Phase 3 
mein cover kiya tha). Yeh chhote eval-set ke liye pragmatic tradeoff hai -- 
production system mein main LLM-as-judge use karta nuanced correctness check 
karne ke liye, especially cross-quarter aur "why" questions ke liye jahan 
keyword-match kaafi nahi hota.

**Results**: End-to-end pass rate = 0.8 (8/10 questions). The 2 failures are worth 
investigating -- likely candidates are the cross-quarter comparison question (q3) 
or nuanced "not explained" questions (q6, q10) where keyword-matching is a weak 
proxy for actual correctness.

**Interview line**: "Maine explicitly measurable eval banaya kyunki 'lagta hai 
kaam kar raha hai' interview mein defend nahi hota. Maine yeh bhi acknowledge 
kiya ki mera eval method (keyword-matching) simplistic hai -- production mein 
LLM-as-judge zyada robust hota, but chhoti eval-set ke liye yeh reasonable 
starting point tha."

## Step 10: Streamlit Demo UI

**What**: Simple web interface banaya poore pipeline ko demo-able banane ke liye 
-- text input, example query buttons, aur formatted answer output.

**Why Streamlit over a full frontend framework**: Yeh ek demo/prototype hai, 
production consumer-facing product nahi. Streamlit se Python se directly UI ban 
jaati hai bina HTML/CSS/JS ke -- development speed priority thi yahan, na ki 
frontend customization.

**Why @st.cache_resource for the Orchestrator**: Orchestrator initialize karte 
waqt embedding model + cross-encoder load hote hain, jo slow operation hai. Bina 
caching ke, yeh HAR query pe dobara hota -- cache se sirf pehli baar hota hai, 
uske baad instant.

**Interview line**: "Maine Streamlit choose kiya kyunki mera focus backend 
architecture pe tha -- retrieval, agentic orchestration, eval design. UI sirf 
demo-ability ke liye thi, isliye maine time yahan minimize kiya aur core 
engineering pe zyada invest kiya."

## Known Limitation: Simple Factual Lookups Sometimes Retrieve Narrative Over Table

**Issue**: For simple single-fact queries (e.g., "what was revenue in Q1 2024"), 
retrieval sometimes surfaces narrative chunks (which mention growth % but not the 
exact figure) instead of the table chunk (which has the precise number), because 
narrative text can score higher on semantic similarity despite being less precise.

**Status**: Identified via manual testing; not fully resolved due to time constraints. 
A partial fix (explicit table-chunk guarantee when a specific quarter is mentioned 
in the query) was attempted but needs further debugging.

**Why I'm documenting instead of hiding this**: Being transparent about known 
limitations, with a clear diagnosis of root cause, is more credible than claiming 
a system with zero issues. This is also a good illustration of the difference 
between "retrieval finds semantically relevant text" and "retrieval finds the 
exact fact needed" -- they're not always the same thing.

**Interview line**: "I found that hybrid retrieval doesn't guarantee exact numeric 
precision by default -- narrative text can outrank tables on semantic similarity 
even when the table has the answer. Given more time, I'd add a deterministic 
routing rule: if a query names a specific quarter, always include that quarter's 
table chunk regardless of retrieval rank."