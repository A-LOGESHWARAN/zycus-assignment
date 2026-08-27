"""Task 2 — TAM account health summariser."""
import json
import os
from typing import Union, Optional

import hashlib
from pathlib import Path
import groq
from dotenv import load_dotenv

from app.data_loader import get_account, get_tickets_for_account
from app.schemas import AccountBrief, AccountBriefError, RiskFlag
from app.prompt_manager import load_prompt

load_dotenv()

MODEL = "openai/gpt-oss-120b"

_client = groq.Groq(api_key=os.environ.get("GROQ_API_KEY"))

_BRIEF_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_brief",
        "description": "Submit the structured account health brief.",
        "parameters": {
            "type": "object",
            "properties": {
                "executive_summary": {"type": "string", "description": "3-5 sentence overview of account health"},
                "risks": {
                    "type": "array",
                    "description": "Churn risks or escalation signals, each backed by a direct quote",
                    "items": {
                        "type": "object",
                        "properties": {
                            "description": {"type": "string"},
                            "quote": {"type": "string", "description": "Verbatim quote from a ticket body or escalation note"},
                            "source_ticket_id": {"type": ["string", "null"], "description": "Ticket ID the quote is from, or null if from escalation_notes"},
                        },
                        "required": ["description", "quote"],
                    },
                },
                "talking_points": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Recommended talking points for the TAM's next call",
                },
            },
            "required": ["executive_summary", "risks", "talking_points"],
        }
    }
}

# Default fallback/legacy prompt
SYSTEM_PROMPT = load_prompt("summarizer", "1.1.0")

CACHE_DIR = Path(__file__).parent.parent / ".cache"

def _get_cache(key: str) -> Optional[dict]:
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None

def _set_cache(key: str, data: dict):
    try:
        CACHE_DIR.mkdir(exist_ok=True)
        cache_file = CACHE_DIR / f"{key}.json"
        cache_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass



def get_account_brief(account_id: str, prompt_version: str = "1.1.0") -> Union[AccountBrief, AccountBriefError]:
    account = get_account(account_id)
    if account is None:
        return AccountBriefError(error="Account not found in dataset", account_id=account_id)

    tickets = get_tickets_for_account(account_id, days=90)

    tickets_text = "\n\n".join(
        f"[{t['ticket_id']}] status={t['status']} urgency={t['urgency']} category={t['category']}\n"
        f"Subject: {t['subject']}\nBody: {t['body']}"
        for t in tickets
    ) or "(no tickets in the last 90 days)"

    escalation_notes = account.get("escalation_notes") or []
    escalation_text = "\n".join(f"- {n}" for n in escalation_notes) or "(none)"

    user_msg = f"""Account: {account['company']} ({account_id})
Plan tier: {account['plan_tier']} | ARR: ${account['arr_usd']:,} | Health status: {account['health_status']}
Usage trend: {account['usage_trend']} | Seats: {account['seats_active']}/{account['seats_licensed']} active
Open tickets: {account['open_tickets']} | P1 tickets last 30d: {account['p1_tickets_last_30d']}
Renewal date: {account['renewal_date']} | Last QBR: {account['last_qbr_date']}
Primary contact: {account['primary_contact']['name']}, {account['primary_contact']['title']}
NPS score: {account.get('nps_score')}

Escalation notes:
{escalation_text}

--- Tickets from the last 90 days ({len(tickets)}) ---
{tickets_text}"""

    system_prompt = load_prompt("summarizer", prompt_version)

    # Generate cache key based on inputs and system prompt for determinism
    cache_payload = f"{user_msg}\n{system_prompt}"
    cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()

    cached = _get_cache(cache_key)
    if cached is not None:
        cached["account_id"] = account_id
        return AccountBrief(**cached)

    response = _client.chat.completions.create(
        model=MODEL,
        max_tokens=1536,
        temperature=0.1,
        tools=[_BRIEF_TOOL],
        tool_choice={"type": "function", "function": {"name": "submit_brief"}},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg}
        ],
    )

    tool_call = response.choices[0].message.tool_calls[0]
    result = json.loads(tool_call.function.arguments)

    # Validate every quote is a literal substring of some source text (ticket body,
    # subject, or escalation note). Drop any risk whose quote can't be verified —
    # this guards against the model paraphrasing instead of quoting verbatim.
    source_texts = escalation_notes + [t["body"] for t in tickets] + [t["subject"] for t in tickets]
    verified_risks = []
    for risk in result.get("risks", []):
        quote = risk.get("quote", "")
        if any(quote.strip() and quote.strip() in src for src in source_texts):
            verified_risks.append(risk)
    result["risks"] = verified_risks
    result["account_id"] = account_id

    # Store verified results in cache
    _set_cache(cache_key, result)

    return AccountBrief(**result)


if __name__ == "__main__":
    import sys
    import io
    # Force UTF-8 output so LLM Unicode responses print correctly on Windows
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    from app.data_loader import ACCOUNTS

    acc_id = ACCOUNTS[0]["account_id"]
    brief1 = get_account_brief(acc_id)
    brief2 = get_account_brief(acc_id)
    print(json.dumps(brief1.model_dump(), indent=2))
    print("Deterministic:", brief1.model_dump() == brief2.model_dump())
