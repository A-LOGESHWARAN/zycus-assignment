from pathlib import Path

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"

VERSIONS = {
    "triage": ["1.0.0", "1.1.0"],
    "summarizer": ["1.0.0", "1.1.0"],
}

DEFAULT_VERSIONS = {
    "triage": "1.1.0",
    "summarizer": "1.1.0",
}


def list_versions(task: str) -> list[str]:
    return VERSIONS.get(task, [])


def load_prompt(task: str, version: str = None) -> str:
    if task not in VERSIONS:
        raise ValueError(f"Unknown task '{task}'")

    v = version or DEFAULT_VERSIONS[task]

    if v not in VERSIONS[task]:
        raise ValueError(f"Version '{v}' not available for '{task}'")

    path = PROMPTS_DIR / f"{task}_v{v}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing prompt file: {path}")

    return path.read_text(encoding="utf-8")
