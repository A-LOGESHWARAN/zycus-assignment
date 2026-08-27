import json
import os

import groq
from dotenv import load_dotenv

from app.retrieval import retrieve
from app.schemas import TriageOutput
from app.prompt_manager import load_prompt

load_dotenv()

MODEL = "openai/gpt-oss-120b"
client = groq.Groq(api_key=os.environ["GROQ_API_KEY"])

# tool schema for forced structured output
TRIAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_triage",
        "description": "Submit the triage result for a support ticket.",
        "parameters": {
            "type": "object",
            "properties": {
                "product_area": {
                    "type": "string",
                    "description": "Specific product module e.g. 'SecureVault – Authentication', not just the product name.",
                },
                "issue_category": {
                    "type": "string",
                    "enum": ["Bug", "Feature Request", "How-To", "Performance", "Billing", "Integration", "Onboarding", "Data Loss"],
                    "description": "Best-fit category for this ticket.",
                },
                "urgency_tier": {
                    "type": "string",
                    "enum": ["P1", "P2", "P3", "P4"],
                    "description": "P1=critical/outage, P2=high impact, P3=partial impact, P4=low/cosmetic.",
                },
                "reasoning": {
                    "type": "string",
                    "description": "1-3 sentences explaining the classification. Reference KB doc if used.",
                },
                "matched_kb_doc": {
                    "type": ["string", "null"],
                    "description": "Path of the most relevant KB doc, or null if nothing is a strong match.",
                },
                "recommended_team": {
                    "type": "string",
                    "description": "Team that should handle this e.g. 'SecureVault Engineering', 'Billing Support'.",
                },
                "draft_response": {
                    "type": "string",
                    "description": "Ready-to-send first response to the customer. Be concise and set expectations.",
                },
            },
            "required": ["product_area", "issue_category", "urgency_tier", "reasoning", "recommended_team", "draft_response"],
        },
    },
}


def triage_ticket(subject: str, body: str, prompt_version: str = "1.1.0") -> TriageOutput:
    docs = retrieve(f"{subject}\n{body}", k=3)

    if docs:
        context = "\n\n".join(
            f"[{d['doc_path']}] {d['heading'] or 'intro'}\n{d['text']}" for d in docs
        )
    else:
        context = "(no relevant KB docs found)"

    prompt = f"Subject: {subject}\n\nBody:\n{body}\n\nKB context:\n{context}"
    sys_prompt = load_prompt("triage", prompt_version)

    resp = client.chat.completions.create(
        model=MODEL,
        max_tokens=1024,
        temperature=0.1,
        tools=[TRIAGE_TOOL],
        tool_choice={"type": "function", "function": {"name": "submit_triage"}},
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ],
    )

    msg = resp.choices[0].message
    if not msg.tool_calls:
        raise ValueError(f"Model didn't call submit_triage. Got: {msg.content}")

    args = json.loads(msg.tool_calls[0].function.arguments)
    return TriageOutput(**args)


if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    from app.data_loader import TICKETS

    indices = [0, 1, 3, 10, 25]
    hit_urgency = hit_category = 0
    total = len(indices)

    print("=" * 60)
    print("Task 1 — Ticket Triage  |  model:", MODEL)
    print("=" * 60)

    for i in indices:
        if i >= len(TICKETS):
            total -= 1
            continue

        t = TICKETS[i]
        print(f"\n--- #{i} | {t['ticket_id']} | {t['company']}")
        print(f"    {t['subject']}")

        try:
            out = triage_ticket(t["subject"], t["body"])
        except Exception as e:
            print(f"  ERROR: {e}", file=sys.stderr)
            total -= 1
            continue

        u_ok = out.urgency_tier.value == t["urgency"]
        c_ok = out.issue_category.value == t["category"]
        if u_ok: hit_urgency += 1
        if c_ok: hit_category += 1

        print(f"  area     : {out.product_area}")
        print(f"  category : {out.issue_category.value}  ({'ok' if c_ok else 'diff'}, label={t['category']})")
        print(f"  urgency  : {out.urgency_tier.value}  ({'ok' if u_ok else 'diff'}, label={t['urgency']})")
        print(f"  team     : {out.recommended_team}")
        print(f"  kb doc   : {out.matched_kb_doc or 'n/a'}")
        print(f"  reason   : {out.reasoning[:120]}...")

    print(f"\n{'=' * 60}")
    print(f"urgency  match: {hit_urgency}/{total}")
    print(f"category match: {hit_category}/{total}")
    print("=" * 60)
