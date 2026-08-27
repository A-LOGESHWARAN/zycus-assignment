"""Prompt Manager utility for loading and managing versioned system prompts."""
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"

# Define available versions to allow validation and discovery
VERSIONS = {
    "triage": ["1.0.0", "1.1.0"],
    "summarizer": ["1.0.0", "1.1.0"],
}

DEFAULT_VERSIONS = {
    "triage": "1.1.0",
    "summarizer": "1.1.0",
}

def list_versions(task: str) -> list[str]:
    """Returns list of available versions for a given task."""
    return VERSIONS.get(task, [])

def load_prompt(task: str, version: str = None) -> str:
    """Loads a specific version of a system prompt.
    
    Args:
        task: Either 'triage' or 'summarizer'.
        version: Semantic version string (e.g., '1.0.0'). If None, loads the default latest version.
        
    Returns:
        The loaded system prompt as a string.
        
    Raises:
        ValueError: If the task or version is invalid.
        FileNotFoundError: If the prompt file does not exist.
    """
    if task not in VERSIONS:
        raise ValueError(f"Unknown task: {task}. Must be one of {list(VERSIONS.keys())}")
        
    if not version:
        version = DEFAULT_VERSIONS[task]
        
    if version not in VERSIONS[task]:
        raise ValueError(f"Invalid version '{version}' for task '{task}'. Available: {VERSIONS[task]}")
        
    file_path = PROMPTS_DIR / f"{task}_v{version}.txt"
    if not file_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {file_path}")
        
    return file_path.read_text(encoding="utf-8")
