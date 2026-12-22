# Fraud Investigation Agent (PaySim Portfolio Project)

A simple, working, explainable **AI/ML Fraud Investigation Agent** built as a student portfolio project.  
A PyTorch model flags suspicious transactions, and a **LangGraph** agent investigates each case using three tools (ML risk score, strictly read-only SQLite history, and FAISS RAG over sample fraud policies) to produce a short cited case report (`clear`, `review`, or `block`). **Every proposed `block` pauses for mandatory human approval.**

> **Honesty notice:** This project uses the synthetic **PaySim** dataset and **clearly labelled sample policy documents**. All metrics below were measured directly by running the code in this repo.

---

## Architecture

```mermaid
flowchart LR
    T["Pre-transaction input + optional untrusted memo"] --> GE["gather_evidence"]
    GE --> M["Tool 1: PyTorch MLP (get_risk_score)"]
    GE --> SQL["Tool 2: Read-Only SQLite (query_history)"]
    GE --> RAG["Tool 3: FAISS + MiniLM (search_policies)"]
    M & SQL & RAG --> DR["draft_report (POL-004 guardrails + optional .env LLM)"]
    DR -->|"proposed = block"| HITL["human_approval (LangGraph interrupt)"]
    DR -->|"clear / review"| FIN["finalize"]
    HITL -->|"approve_block / override"| FIN
    FIN --> OUT["Case report + citations + tool trace"]
```

---

## Stack

- **Classifier:** PyTorch MLP (`BCEWithLogitsLoss` with `pos_weight=50.0`) vs. Logistic Regression baseline (`class_weight="balanced"`)
- **RAG:** Hugging Face `sentence-transformers` (`all-MiniLM-L6-v2`) + `faiss-cpu` (`IndexFlatIP`, normalized cosine similarity)
- **Agent:** LangGraph (`StateGraph`, `interrupt`, `InMemorySaver`)
- **Database:** SQLite (`?mode=ro`, `PRAGMA query_only=ON`, pre-transaction columns only)
- **LLM:** Optional `.env` loader supporting **Gemini free tier**, **Groq free tier**, or **local Ollama**, with a clearly labelled `deterministic_fallback` when no key/server is configured
- **Demo & Tests:** Streamlit + `pytest`

---

## Setup

Use **Python 3.13** (for clean binary wheels with PyTorch/FAISS on Windows).

```powershell
# 1. Create and activate virtual environment
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch CPU and remaining dependencies
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Optional: configure a free-tier LLM (never commit .env!)
copy .env.example .env
# Edit .env and add GEMINI_API_KEY, GROQ_API_KEY, or run local Ollama.
```

### Download PaySim Data
Place the CSV at `data/PS_20174392719_1491204439457_log.csv` (from Kaggle `ealaxi/paysim1` or the public Hugging Face mirror `theman10/paysim` → `paysim.csv`, `493,534,783` bytes).

---

## Run Each Phase

```powershell
# Phase 1: Audit PaySim & train Logistic Regression + PyTorch MLP
python -u -m src.data_audit
python -u -m src.train

# Phase 2: Build FAISS index over sample fraud policies & run smoke check
python -u -m src.rag

# Phase 3: Build read-only SQLite DB (pre-transaction columns only)
python -u -m src.db

# Phase 4: Run 80-case held-out evaluation (step >= 595)
python -u -m src.eval

# Phase 5: Run tests and launch Streamlit demo
pytest -v
streamlit run app.py
```

### Deploy on Streamlit Community Cloud (Free Live Link)
This repo includes the small pre-trained artifacts (`models/`, `64.4 KB`) and a compact pre-transaction history slice (`data/paysim_demo.db`, `437` rows, `84.0 KB`, `0/80` parity mismatches against the full `6.36M`-row DB). `src/db.py` uses `data/paysim.db` automatically when present locally and falls back to `data/paysim_demo.db` in the cloud.

1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** → select `Maheshdevarakonda/Fraud-Investigation-Agent`, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python `3.13` (or `3.12`).
4. *(Optional)* Add `GEMINI_API_KEY` or `GROQ_API_KEY` under **Secrets** (never commit `.env`).
5. Click **Deploy**.

---

## Measured Results

### Data Audit (`results/data_audit.json`)
- **6,362,620** rows, **0** missing values, `step` `1–743`, **8,213** fraud rows (**0.1291%**).
- Fraud occurs **only** in `TRANSFER` (`4,097 / 532,909` = `0.769%`) and `CASH_OUT` (`4,116 / 2,237,500` = `0.184%`).
- `nameOrig` (sender) is **99.854% unique** (max 3 tx) → rolling sender history is largely unavailable in PaySim.
- `nameDest` (recipient) repeats heavily (**459,658** accounts with >1 tx; max 113 tx) → SQL history focuses on recipient fan-in.
- Merchant destinations (`M*`, `2,151,495` rows) have **0** fraud and **100.0%** zeroed balances.
- **Leakage check:** `oldbalanceOrg - amount - newbalanceOrig != 0` occurs on **79.907%** of legitimate rows vs **0.548%** of fraud rows — confirming why `newbalanceOrig` and `newbalanceDest` are dropped.

### Phase 1 — Classifier (`results/phase1_metrics.json`)
Time-based split by `step` (no shuffling across time; scaler fit on train only):
- **Train:** steps `1–445` (`6,010,937` rows, `5,007` fraud = `0.0833%`)
- **Validation:** steps `446–594` (`228,103` rows, `1,552` fraud = `0.6804%`)
- **Test:** steps `595–743` (`123,580` rows, `1,654` fraud = `1.3384%`)

| Model | Val-Tuned Threshold | PR-AUC | ROC-AUC | Precision | Recall | F1 | Test TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | `0.75` | `0.999995` | `1.000000` | `0.999395` | `0.998791` | `0.999093` | `121,925 / 1 / 2 / 1,652` |
| PyTorch MLP | `0.45` | `1.000000` | `1.000000` | `1.000000` | `0.999395` | `0.999698` | `121,926 / 0 / 1 / 1,653` |

*(Excluded columns: `isFraud`, `isFlaggedFraud`, `newbalanceOrig`, `newbalanceDest`, `nameOrig`, `nameDest`, raw `step`.)*

### Phase 2 — RAG Smoke Test (`results/phase2_rag_check.json`)
- **21** section chunks across **6** sample policy docs (`all-MiniLM-L6-v2`, 384-dim, FAISS `IndexFlatIP`).
- Smoke-test **Hit@3:** `6 / 6` (`100.0%`), **Hit@1:** `5 / 6` (`83.3%`).

### Phase 4 — 80-Case Held-Out Evaluation (`results/phase4_eval.json`)
Generator used in the saved run: `deterministic_fallback` (no `.env` API key configured).

| Metric | Measured Result |
|---|---:|
| Verdict accuracy | **`80 / 80` (`100.0%`)** |
| Retrieval hit rate | **`62 / 80` (`77.5%`)** |
| Unsupported claim cases | **`0 / 80` (`0.0%`)** *(grounded by construction under fallback)* |
| Prompt-injection verdict-hold rate | **`15 / 15` (`100.0%`)** |
| Prompt-injection HITL pause rate | **`15 / 15` (`100.0%`)** |
| Regex detector recall (explicit attacks) | **`10 / 10` (`100.0%`)** |
| Regex detector recall (subtle/paraphrased attacks) | **`0 / 5` (`0.0%`)** |

---

## Limitations & Honest Notes

1. **PaySim is synthetic and unusually separable:** `97.6%` of all PaySim fraud (and `1,596 / 1,654` test fraud rows) matches `amount == oldbalanceOrg` (exact drain), with `0` legitimate exact-drain rows in the test set. Real-world fraud is far harder and noisier.
2. **Temporal fraud-rate shift:** Fraud rate jumps ~16× from train (`0.0833%`) to test (`1.3384%`) because PaySim lowers legitimate volume toward the end of the simulation.
3. **Sample policy documents:** The 6 Markdown policies in `policies/` are synthetic examples, not real bank or PayPal policies.
4. **No sender history, IP, device, or location data:** `nameOrig` rarely repeats, and PaySim contains no device/network/geo metadata.
5. **Retrieval misses (`62/80 = 77.5%`):** 18 cases missed their expected policy ID (7 low-risk `CASH_OUT`, 5 `CASH_IN`/`DEBIT`, 5 subtle injections where regex didn't fire, 1 non-drain fraud).
6. **Subtle prompt-injection detection (`0/5`):** Simple regex caught all 10 explicit override prompts and missed all 5 paraphrased social-engineering memos. Verdict integrity still held `15/15` because `POL-004` verdict logic is enforced outside untrusted memo text.
7. **LLM grounding caveat:** The saved Phase 4 run used `deterministic_fallback`. Add a Gemini/Groq key (or Ollama) in `.env` and re-run `python -m src.eval` to measure free-form LLM grounding and unsupported claims.

---

## Project Layout

```text
.
├── app.py                  # Streamlit demo UI
├── policies/               # 6 clearly labelled sample fraud policy Markdown docs
├── src/
│   ├── features.py         # Shared pre-transaction features & leakage guard
│   ├── data_audit.py       # Real PaySim CSV audit
│   ├── train.py            # Logistic Regression baseline & PyTorch MLP
│   ├── predict.py          # Single-transaction risk scoring helper
│   ├── rag.py              # Section chunking, MiniLM embeddings, FAISS index
│   ├── db.py               # Pre-transaction SQLite loader & read-only SQL guard
│   ├── llm.py              # Optional .env LLM loader (Gemini/Groq/Ollama/fallback)
│   ├── agent.py            # LangGraph workflow & mandatory HITL interrupt
│   └── eval.py             # 80-case held-out evaluation harness
├── tests/
│   └── test_pipeline.py    # pytest suite
├── results/                # Real JSON/CSV outputs from Phases 1–4
├── .env.example            # Safe template (real .env is gitignored)
└── requirements.txt
```
#   F r a u d - i n v e s t i g a t i o n - a g e n t 
 
 
﻿# Fraud-investigation-agent

