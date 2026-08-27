"""Task 1 — Intelligent ticket triage agent.

Architecture:
- BM25 retrieval over the knowledge-base (see retrieval.py).
- Groq LLM with forced tool-call to guarantee structured JSON output.
- Pydantic schema validation on the way out (see schemas.py).
- Exposed as a callable function AND via FastAPI REST endpoint (main.py).
"""
import json
import os

import groq
from dotenv import load_dotenv

from app.retrieval import retrieve
from app.schemas import TriageOutput
from app.prompt_manager import load_prompt

load_dotenv()

# Groq model — use a production-grade reasoning model available on the account.
MODEL = "openai/gpt-oss-120b"

_client = groq.Groq(api_key=os.environ.get("GROQ_API_KEY"))

# ---------------------------------------------------------------------------
# Tool definition (OpenAI-compatible function-calling schema)
# ---------------------------------------------------------------------------
_TRIAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_triage",
        "description": "Submit the structured triage result for this support ticket.",
        "parameters": {
            "type": "object",
            "properties": {
                "product_area": {
                    "type": "string",
                    "description": (
                        "The specific product module or feature involved. "
                        "Be granular (e.g. 'SecureVault – Key Management', "
                        "'DataBridge Pro – Data Ingestion'), not just the product name."
                    ),
                },
                "issue_category": {
                    "type": "string",
                    "enum": [
                        "Bug",
                        "Feature Request",
                        "How-To",
                        "Performance",
                        "Billing",
                        "Integration",
                        "Onboarding",
                        "Data Loss",
                    ],
                    "description": "The best-fit category for this ticket.",
                },
                "urgency_tier": {
                    "type": "string",
                    "enum": ["P1", "P2", "P3", "P4"],
                    "description": (
                        "P1 = critical (outage, data loss, security breach, all users blocked); "
                        "P2 = high (significant degradation, workaround exists but painful); "
                        "P3 = medium (partial impact, reasonable workaround available); "
                        "P4 = low (cosmetic, minor, no business impact)."
                    ),
                },
                "reasoning": {
                    "type": "string",
                    "description": (
                        "1-3 sentences justifying the product_area, issue_category, "
                        "and urgency_tier decisions. Mention any KB doc referenced."
                    ),
                },
                "matched_kb_doc": {
                    "type": ["string", "null"],
                    "description": (
                        "Relative path of the most relevant KB doc (e.g. "
                        "'products/securevault.md'), or null if no retrieved excerpt "
                        "is genuinely relevant. Do NOT force a weak match."
                    ),
                },
                "recommended_team": {
                    "type": "string",
                    "description": (
                        "Internal team that should own this ticket, e.g. "
                        "'SecureVault Engineering', 'Billing Support', "
                        "'DataBridge Pro Engineering', 'Security Team'."
                    ),
                },
                "draft_response": {
                    "type": "string",
                    "description": (
                        "A short, professional first-response message a support agent "
                        "can send as-is. Acknowledge the issue, set clear next-step "
                        "expectations, and reference KB guidance where relevant."
                    ),
                },
            },
            "required": [
                "product_area",
                "issue_category",
                "urgency_tier",
                "reasoning",
                "recommended_team",
                "draft_response",
            ],
        },
    },
}

# Default fallback/legacy prompt
SYSTEM_PROMPT = load_prompt("triage", "1.1.0")


# ---------------------------------------------------------------------------
# Core triage function
# ---------------------------------------------------------------------------
def triage_ticket(subject: str, body: str, prompt_version: str = "1.1.0") -> TriageOutput:
    """Triage a support ticket and return a structured TriageOutput.

    Args:
        subject: The ticket subject line.
        body:    The full ticket body / description.
        prompt_version: The version of the triage system prompt to load.

    Returns:
        A validated TriageOutput Pydantic model.

    Raises:
        groq.GroqError: On API errors (rate limit, auth, etc.).
        ValueError:     If the LLM does not call the tool as instructed.
    """
    query = f"{subject}\n{body}"
    kb_hits = retrieve(query, k=3)

    if kb_hits:
        kb_context = "\n\n".join(
            f"[KB DOC: {h['doc_path']}] {h['heading'] or '(intro)'}\n{h['text']}"
            for h in kb_hits
        )
    else:
        kb_context = "(no KB excerpts retrieved — nothing scored above the relevance threshold)"

    user_msg = f"""\
Ticket subject: {subject}

Ticket body:
{body}

--- Retrieved knowledge-base excerpts (use these to inform your answer) ---
{kb_context}"""

    system_prompt = load_prompt("triage", prompt_version)

    response = _client.chat.completions.create(
        model=MODEL,
        max_tokens=1024,
        temperature=0.1,  # Low temperature → deterministic, consistent triage
        tools=[_TRIAGE_TOOL],
        tool_choice={"type": "function", "function": {"name": "submit_triage"}},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
    )

    message = response.choices[0].message
    if not message.tool_calls:
        raise ValueError(
            "LLM did not call submit_triage as instructed. "
            f"Raw response: {message.content}"
        )

    tool_call = message.tool_calls[0]
    result = json.loads(tool_call.function.arguments)
    return TriageOutput(**result)


# ---------------------------------------------------------------------------
# __main__ — multi-ticket evaluation harness
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import io
    # Force UTF-8 output so LLM Unicode responses print correctly on Windows
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    from app.data_loader import TICKETS

    # -- Select a representative sample of 5 tickets --------------------
    SAMPLE_INDICES = [0, 1, 3, 10, 25]

    print("=" * 70)
    print(f"  Zycus Support AI -- Task 1: Intelligent Ticket Triage Agent")
    print("  Model:", MODEL)
    print("=" * 70)

    correct_urgency = 0
    correct_category = 0
    total = len(SAMPLE_INDICES)

    for idx in SAMPLE_INDICES:
        if idx >= len(TICKETS):
            print(f"\n[SKIP] Index {idx} out of range (only {len(TICKETS)} tickets).\n")
            total -= 1
            continue

        ticket = TICKETS[idx]
        print(f"\n{'-' * 70}")
        print(f"  Ticket #{idx}  |  ID: {ticket['ticket_id']}  |  Company: {ticket['company']}")
        print(f"  Subject : {ticket['subject']}")
        print(f"  Labeled : urgency={ticket['urgency']}  category={ticket['category']}")
        print(f"{'-' * 70}")

        try:
            out = triage_ticket(ticket["subject"], ticket["body"])
        except Exception as exc:
            print(f"  [ERROR] {exc}", file=sys.stderr)
            total -= 1
            continue

        # Compare against labels (note: labels may not always be ground truth)
        pred_urgency_match = out.urgency_tier.value == ticket["urgency"]
        pred_category_match = out.issue_category.value == ticket["category"]
        if pred_urgency_match:
            correct_urgency += 1
        if pred_category_match:
            correct_category += 1

        urgency_marker = "[OK]" if pred_urgency_match else "[DIFF]"
        category_marker = "[OK]" if pred_category_match else "[DIFF]"

        print(f"  Product Area     : {out.product_area}")
        print(f"  Issue Category   : {out.issue_category.value}  [{category_marker} label={ticket['category']}]")
        print(f"  Urgency Tier     : {out.urgency_tier.value}  [{urgency_marker} label={ticket['urgency']}]")
        print(f"  Recommended Team : {out.recommended_team}")
        print(f"  Matched KB Doc   : {out.matched_kb_doc or '(none)'}")
        print(f"\n  Reasoning:")
        for line in out.reasoning.splitlines():
            print(f"    {line}")
        print(f"\n  Draft Response:")
        for line in out.draft_response.splitlines():
            print(f"    {line}")

    print(f"\n{'=' * 70}")
    print(f"  ACCURACY SUMMARY  (vs. dataset labels -- labels may not be ground truth)")
    print(f"  Urgency Tier  : {correct_urgency}/{total} correct  ({100*correct_urgency//total if total else 0}%)")
    print(f"  Issue Category: {correct_category}/{total} correct  ({100*correct_category//total if total else 0}%)")
    print(f"{'=' * 70}\n")
