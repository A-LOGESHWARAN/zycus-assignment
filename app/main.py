"""FastAPI application exposing Task 1 (triage) and Task 2 (account brief).

Endpoints:
  POST /triage              — Classify a single support ticket (Task 1)
  GET  /account-brief/{id}  — Generate an account executive brief (Task 2)
  GET  /health              — Liveness check
"""
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse

from app.schemas import AccountBriefError, TicketInput, TriageOutput
from app.summarizer import get_account_brief
from app.triage import triage_ticket

app = FastAPI(
    title="Zycus Support AI",
    description=(
        "Intelligent support ticket triage (Task 1) and account executive "
        "brief generation (Task 2) powered by Groq LLM."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


# ── Global error handler ──────────────────────────────────────────────────

@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def general_error_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {type(exc).__name__}: {exc}"},
    )


# ── Routes ────────────────────────────────────────────────────────────────

@app.get(
    "/",
    include_in_schema=False,  # hide from /docs
    tags=["Infrastructure"],
)
def root():
    """Redirect browser visitors to the interactive Swagger docs."""
    return RedirectResponse(url="/docs")


@app.post(
    "/triage",
    response_model=TriageOutput,
    summary="Triage a support ticket",
    description=(
        "Accepts a raw support ticket (subject + body) and returns a structured "
        "triage result: product area, issue category, urgency tier (P1–P4), "
        "reasoning, recommended team, matched KB doc, and a draft first response."
    ),
    tags=["Task 1 — Triage"],
)
def triage_endpoint(ticket: TicketInput) -> TriageOutput:
    return triage_ticket(ticket.subject, ticket.body)


@app.get(
    "/account-brief/{account_id}",
    summary="Generate an account executive brief",
    description=(
        "Generates a concise executive brief for the given account ID, "
        "summarising recent ticket activity, risk flags, and talking points."
    ),
    tags=["Task 2 — Account Brief"],
)
def account_brief_endpoint(account_id: str):
    result = get_account_brief(account_id)
    if isinstance(result, AccountBriefError):
        raise HTTPException(status_code=404, detail=result.model_dump())
    return result


@app.get(
    "/health",
    summary="Health check",
    tags=["Infrastructure"],
)
def health():
    return {"status": "ok", "version": app.version}
