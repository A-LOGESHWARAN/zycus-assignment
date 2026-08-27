import json
import os
import hashlib
from pathlib import Path
from typing import Union, Optional

import groq
from dotenv import load_dotenv

from app.data_loader import get_account, get_tickets_for_account
from app.schemas import AccountBrief, AccountBriefError
from app.prompt_manager import load_prompt

load_dotenv()

MODEL = "openai/gpt-oss-120b"
client = groq.Groq(api_key=os.environ["GROQ_API_KEY"])

BRIEF_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_brief",
        "description": "Submit the structured account health brief.",
        "parameters": {
            "type": "object",
            "properties": {
                "executive_summary": {
                    "type": "string",
                    "description": "3-5 sentence overview of the account's current health"
                },
                "risks": {
                    "type": "array",
                    "description": "List of churn risks or escalation signals with verbatim quotes",
                    "items": {
                        "type": "object",
                        "properties": {
                            "description": {"type": "string"},
                            "quote": {"type": "string"},
                            "source_ticket_id": {"type": ["string", "null"]},
                        },
                        "required": ["description", "quote"],
                    },
                },
                "talking_points": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Talking points for the TAM's next call",
                },
            },
            "required": ["executive_summary", "risks", "talking_points"],
        }
    }
}

CACHE_DIR = Path(__file__).parent.parent / ".cache"


def _cache_get(key: str) -> Optional[dict]:
    f = CACHE_DIR / f"{key}.json"
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None


def _cache_set(key: str, data: dict):
    try:
        CACHE_DIR.mkdir(exist_ok=True)
        (CACHE_DIR / f"{key}.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception:
        pass


def get_account_brief(account_id: str, prompt_version: str = "1.1.0") -> Union[AccountBrief, AccountBriefError]:
    account = get_account(account_id)
    if account is None:
        return AccountBriefError(error="Account not found in dataset", account_id=account_id)

    tickets = get_tickets_for_account(account_id, days=90)

    ticket_block = "\n\n".join(
        f"[{t['ticket_id']}] {t['status']} | {t['urgency']} | {t['category']}\n"
        f"Subject: {t['subject']}\n{t['body']}"
        for t in tickets
    ) or "(no tickets in the last 90 days)"

    notes = account.get("escalation_notes") or []
    notes_text = "\n".join(f"- {n}" for n in notes) or "(none)"

    context = (
        f"Account: {account['company']} ({account_id})\n"
        f"Plan: {account['plan_tier']} | ARR: ${account['arr_usd']:,} | Health: {account['health_status']}\n"
        f"Usage: {account['usage_trend']} | Seats: {account['seats_active']}/{account['seats_licensed']}\n"
        f"Open tickets: {account['open_tickets']} | P1s last 30d: {account['p1_tickets_last_30d']}\n"
        f"Renewal: {account['renewal_date']} | Last QBR: {account['last_qbr_date']}\n"
        f"Contact: {account['primary_contact']['name']} ({account['primary_contact']['title']})\n"
        f"NPS: {account.get('nps_score')}\n\n"
        f"Escalation notes:\n{notes_text}\n\n"
        f"Tickets (last 90 days):\n{ticket_block}"
    )

    sys_prompt = load_prompt("summarizer", prompt_version)

    # cache by hash of inputs + prompt so results are deterministic
    cache_key = hashlib.sha256(f"{context}{sys_prompt}".encode()).hexdigest()
    cached = _cache_get(cache_key)
    if cached:
        cached["account_id"] = account_id
        return AccountBrief(**cached)

    resp = client.chat.completions.create(
        model=MODEL,
        max_tokens=1536,
        temperature=0.1,
        tools=[BRIEF_TOOL],
        tool_choice={"type": "function", "function": {"name": "submit_brief"}},
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": context},
        ],
    )

    data = json.loads(resp.choices[0].message.tool_calls[0].function.arguments)

    # verify every quote exists verbatim in source — drop hallucinated ones
    sources = notes + [t["body"] for t in tickets] + [t["subject"] for t in tickets]
    data["risks"] = [
        r for r in data.get("risks", [])
        if r.get("quote", "").strip() and any(r["quote"].strip() in s for s in sources)
    ]
    data["account_id"] = account_id

    _cache_set(cache_key, data)
    return AccountBrief(**data)


if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    from app.data_loader import ACCOUNTS

    acc = ACCOUNTS[0]["account_id"]
    r1 = get_account_brief(acc)
    r2 = get_account_brief(acc)
    print(json.dumps(r1.model_dump(), indent=2))
    print("same result both calls:", r1.model_dump() == r2.model_dump())
