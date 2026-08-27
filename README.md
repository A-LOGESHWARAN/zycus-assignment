# Zycus Support AI

> Technical assessment submission — Intelligent support automation powered by Groq LLM.

---

## Setup

### Prerequisites
- Python 3.10+
- A free [Groq API key](https://console.groq.com) (model: `openai/gpt-oss-120b`)
- The `starter-repo` folder must be a **sibling** of this project directory:

```
zycus_assignment/
├── starter-repo/          <- provided data & knowledge-base
│   ├── data/
│   │   ├── tickets.json
│   │   └── accounts.json
│   └── knowledge-base/
└── zycus-support-ai/      <- this repo
```

### Install

```bash
pip install -r requirements.txt
```

### Configure

```bash
cp .env.example .env
# Edit .env and set your GROQ_API_KEY
```

---

## Task 1 . Intelligent Ticket Triage Agent

**File:** `app/triage.py`  
**Endpoint:** `POST /triage`

Accepts a raw support ticket (subject + body) and returns a fully structured triage result without any human labelling.

### How it works

1. **BM25 Retrieval** -- `app/retrieval.py` tokenises the ticket and retrieves the top-3 most relevant knowledge-base chunks using BM25Okapi.
2. **LLM Tool Call** -- The ticket text and KB excerpts are sent to Groq with a forced `submit_triage` tool call, ensuring structured JSON output every time.
3. **Pydantic Validation** -- The result is validated against `TriageOutput` schema before being returned.

### Sample run

```bash
python -m app.triage
```

**Sample output (Ticket: "Error when accessing Authentication in SecureVault"):**

```json
{
  "product_area": "SecureVault - Authentication",
  "issue_category": "Bug",
  "urgency_tier": "P1",
  "reasoning": "The CHECKSUM_MISMATCH error is documented as a data integrity issue indicating a destroyed encryption key. This blocks all users from the Authentication module and requires immediate escalation as a P1 critical bug.",
  "matched_kb_doc": null,
  "recommended_team": "SecureVault Engineering",
  "draft_response": "Thank you for reporting the CHECKSUM_MISMATCH error. We have escalated this as P1 to our SecureVault Engineering team. Please share logs and the SecureVault version and we will respond within the hour."
}
```

### REST API

```bash
curl -X POST http://localhost:8000/triage \
  -H "Content-Type: application/json" \
  -d '{"subject": "CloudSync not syncing", "body": "All files stopped syncing since yesterday."}'
```

---

## Task 2 . TAM Account Health Summariser

**File:** `app/summarizer.py`  
**Endpoint:** `GET /account-brief/{account_id}`

Auto-generates a concise, actionable account brief from structured account data and ticket history.

### How it works

1. **Data fetch** -- Loads the account profile + last 90 days of tickets from the mock dataset.
2. **LLM summarisation** -- Sends all data to Groq with a forced `submit_brief` tool call, producing a 3-section brief.
3. **Quote verification** -- Each risk flag's `quote` is verified to be a literal substring of a ticket body or escalation note (no hallucinated quotes).
4. **Determinism** -- Results are cached by SHA-256 hash of the input + prompt, guaranteeing identical output for the same account state across repeated calls.

### Sample run

```bash
python -m app.summarizer
```

### REST API

```bash
curl http://localhost:8000/account-brief/ACC-3336
```

---

## Running the REST API

```bash
python -m uvicorn app.main:app --port 8000 --reload
```

| Endpoint | Description |
|---|---|
| `GET /` | Redirects to Swagger docs |
| `POST /triage` | Task 1 -- classify a ticket |
| `GET /account-brief/{id}` | Task 2 -- generate account brief |
| `GET /health` | Liveness check |
| `GET /docs` | Interactive Swagger UI |

---

## Running the Streamlit UI (Bonus Task)

A thin UI dashboard is available for non-technical Technical Account Managers (TAMs) to perform ticket triage, generate account briefs, view prompt history, and execute evaluation runs.

```bash
streamlit run app/ui.py
```

### Features:
1. **Ticket Triage**: Paste ticket details, select a prompt version, and see the structured triage cards and drafted response.
2. **Account Health Summarizer**: Pick an account, select a prompt version, and view the executive summary, verbatim quotes, and talking points.
3. **Evaluation Dashboard**: High-level pass rate and quality metrics, filtering, and a button to re-run the evaluation harness.
4. **Prompt Registry**: Compare system prompt versions side-by-side and read the prompts changelog.

---

## Task 3 . Evaluation Harness

**File:** `app/eval.py`  
**Reports:** `eval_report.md` and `eval_report.json`

A systematic evaluation framework that tests both Task 1 and Task 2 outputs using **rule-based checks** (40% weight) and an **LLM-as-judge** (60% weight).

### How it works

1. **14 test cases total** — 7 per task, including 2 adversarial cases each:
   - Adversarial examples include a completely vague ticket ("It stopped working"), a multi-product mixed-signal ticket, an invalid account ID, and an account with no escalation data.
2. **Rule-based scoring** — validates required fields, enum correctness, quote verbatim checks, KB doc retrieval, and determinism.
3. **LLM-as-judge scoring** — a separate Groq call evaluates free-text quality (reasoning clarity, draft response professionalism, summary coverage) against a per-test rubric.
4. **Output** — generates both `eval_report.md` (human-readable table) and `eval_report.json` (machine-readable).

### Sample run

```bash
python -m app.eval
```

### Latest results

| Metric | Task 1 -- Triage | Task 2 -- Account Brief | Overall |
|---|---|---|---|
| Test cases | 7 | 7 | 14 |
| Pass | 7/7 | 7/7 | **14/14** |
| Avg quality score | 0.80 | 0.89 | **0.84** |
| Adversarial cases | 2 | 2 | 4 |

See the full report in [`eval_report.md`](eval_report.md).

---

## Design Note (Task 4)

### Failure Modes

| # | Failure | Detection | Mitigation |
|---|---|---|---|
| 1 | **LLM hallucinated quotes** in account briefs | Post-processing literal substring check | Drop any risk flag whose quote is not verbatim in source text |
| 2 | **Miscategorised urgency** (e.g. labelling a P1 outage as P3) | Eval harness comparing urgency vs. known-correct ground truth | Detailed urgency criteria in system prompt; human review queue for P1 predictions |
| 3 | **Groq API rate limit / outage** | HTTP error codes (429, 5xx) | Exponential backoff with 3 retries; fallback error response to avoid silent failures |

### Latency vs Quality Trade-off

Using **BM25** over a vector store: BM25 retrieval runs in under 1ms (no external service), while semantic embedding search would add 50-200ms per call. The trade-off is that BM25 misses semantic matches (e.g. "cannot log in" won't match "authentication failure" without keyword overlap). If latency were the hard constraint (< 200ms p99), BM25 is the right call. If quality were paramount, a small local embedding model (e.g. `all-MiniLM-L6-v2`) with a FAISS index would improve recall significantly at modest latency cost.

### Data Sensitivity

Ticket and account data may contain PII (names, email addresses, company data). The current design sends data to Groq's external API -- acceptable for a technical assessment with mock data. In production, PII fields would be redacted/tokenised before leaving the system boundary, or a self-hosted LLM would be used for sensitive accounts. The `.env` file (containing API keys) is excluded from source control via `.gitignore`.

### Scaling to 10x Ticket Volume

At 10x current volume (~4,500 tickets/day):
- **What breaks first:** The in-memory BM25 index and JSON file loading at startup. Loading 5MB+ JSON files and rebuilding BM25 on every cold start becomes slow (5-15s).
- **Fix:** Replace file loading with a database (PostgreSQL), and BM25 with a pre-built vector index (ChromaDB or Pinecone) updated incrementally.
- **LLM throughput:** Groq's free tier rate limits would be hit. Fix: use Groq's production tier or batch process non-urgent summaries asynchronously.

---

## Project Structure

```
zycus-support-ai/
├── app/
│   ├── __init__.py
│   ├── data_loader.py     # Loads tickets, accounts, KB from starter-repo
│   ├── main.py            # FastAPI app (Task 1 + Task 2 endpoints)
│   ├── retrieval.py       # BM25 knowledge-base retrieval
│   ├── schemas.py         # Pydantic models
│   ├── summarizer.py      # Task 2 - TAM account brief generation
│   └── triage.py          # Task 1 - Ticket triage agent
├── .env.example           # Environment variable template (no real keys)
├── .gitignore
├── eval_report.md         # Task 3 - Evaluation harness report
├── requirements.txt
└── README.md
```

## Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Your Groq API key from [console.groq.com](https://console.groq.com) |
