import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

STARTER_REPO = Path(__file__).parent.parent.parent / "starter-repo"
DATA_DIR = STARTER_REPO / "data"
KB_DIR = STARTER_REPO / "knowledge-base"

with open(DATA_DIR / "tickets.json", encoding="utf-8") as f:
    TICKETS: list[dict] = json.load(f)

with open(DATA_DIR / "accounts.json", encoding="utf-8") as f:
    ACCOUNTS: list[dict] = json.load(f)

_by_id = {a["account_id"]: a for a in ACCOUNTS}

_by_account: dict[str, list] = {}
for t in TICKETS:
    _by_account.setdefault(t["account_id"], []).append(t)


def get_account(account_id: str) -> Optional[dict]:
    return _by_id.get(account_id)


def get_tickets_for_account(account_id: str, days: int = 90) -> list[dict]:
    tickets = _by_account.get(account_id, [])
    if not tickets:
        return []

    # anchor the window to the latest ticket in the whole dataset
    # (mock data isn't anchored to today, so we can't use datetime.now())
    all_ts = [datetime.fromisoformat(t["created_at"].replace("Z", "+00:00")) for t in TICKETS]
    cutoff = max(all_ts) - timedelta(days=days)

    recent = [
        t for t in tickets
        if datetime.fromisoformat(t["created_at"].replace("Z", "+00:00")) >= cutoff
    ]
    return sorted(recent, key=lambda t: t["created_at"], reverse=True)


def get_ticket(ticket_id: str) -> Optional[dict]:
    for t in TICKETS:
        if t["ticket_id"] == ticket_id:
            return t
    return None


def _split_md(text: str, doc_path: str) -> list[dict]:
    chunks = []
    parts = re.split(r"(?m)^##\s+(.+)$", text)
    if parts[0].strip():
        chunks.append({"doc_path": doc_path, "heading": None, "text": parts[0].strip()})
    for i in range(1, len(parts), 2):
        heading = parts[i].strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        chunks.append({"doc_path": doc_path, "heading": heading, "text": f"## {heading}\n{body}"})
    return chunks


def load_kb_chunks() -> list[dict]:
    out = []
    for md in sorted(KB_DIR.rglob("*.md")):
        rel = str(md.relative_to(KB_DIR))
        out.extend(_split_md(md.read_text(encoding="utf-8"), rel))
    return out


KB_CHUNKS = load_kb_chunks()
