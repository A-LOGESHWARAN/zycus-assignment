"""Loads mock tickets, accounts, and knowledge-base docs into memory."""
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

STARTER_REPO_DIR = Path(__file__).parent.parent.parent / "starter-repo"
DATA_DIR = STARTER_REPO_DIR / "data"
KB_DIR = STARTER_REPO_DIR / "knowledge-base"

with open(DATA_DIR / "tickets.json", encoding="utf-8") as f:
    TICKETS = json.load(f)

with open(DATA_DIR / "accounts.json", encoding="utf-8") as f:
    ACCOUNTS = json.load(f)

_ACCOUNTS_BY_ID = {a["account_id"]: a for a in ACCOUNTS}
_TICKETS_BY_ACCOUNT: dict[str, list] = {}
for t in TICKETS:
    _TICKETS_BY_ACCOUNT.setdefault(t["account_id"], []).append(t)


def get_account(account_id: str) -> Optional[dict]:
    """Returns the account dict, or None if it doesn't exist in the dataset."""
    return _ACCOUNTS_BY_ID.get(account_id)


def get_tickets_for_account(account_id: str, days: int = 90) -> list[dict]:
    """Tickets for an account created within the last `days` days.

    Note: `created_at` timestamps in the mock data are not anchored to "today",
    so we anchor the 90-day window to the most recent ticket timestamp in the
    dataset rather than the real current date. This keeps the filter meaningful
    for synthetic data instead of returning an empty list.
    """
    tickets = _TICKETS_BY_ACCOUNT.get(account_id, [])
    if not tickets:
        return []
    all_dates = [datetime.fromisoformat(t["created_at"].replace("Z", "+00:00")) for t in TICKETS]
    anchor = max(all_dates)
    cutoff = anchor - timedelta(days=days)
    out = []
    for t in tickets:
        created = datetime.fromisoformat(t["created_at"].replace("Z", "+00:00"))
        if created >= cutoff:
            out.append(t)
    return sorted(out, key=lambda t: t["created_at"], reverse=True)


def get_ticket(ticket_id: str) -> Optional[dict]:
    for t in TICKETS:
        if t["ticket_id"] == ticket_id:
            return t
    return None


def _chunk_markdown(text: str, doc_path: str) -> list[dict]:
    """Splits a markdown doc into chunks on ## headers."""
    chunks = []
    parts = re.split(r"(?m)^##\s+(.+)$", text)
    # parts[0] is preamble before first ##, then alternating heading/body
    if parts[0].strip():
        chunks.append({"doc_path": doc_path, "heading": None, "text": parts[0].strip()})
    for i in range(1, len(parts), 2):
        heading = parts[i].strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        chunks.append({"doc_path": doc_path, "heading": heading, "text": f"## {heading}\n{body}"})
    return chunks


def load_kb_chunks() -> list[dict]:
    chunks = []
    for md_file in sorted(KB_DIR.rglob("*.md")):
        rel_path = str(md_file.relative_to(KB_DIR))
        text = md_file.read_text(encoding="utf-8")
        chunks.extend(_chunk_markdown(text, rel_path))
    return chunks


KB_CHUNKS = load_kb_chunks()
