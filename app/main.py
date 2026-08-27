from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse

from app.schemas import AccountBriefError, TicketInput, TriageOutput
from app.summarizer import get_account_brief
from app.triage import triage_ticket

app = FastAPI(
    title="Zycus Support AI",
    description="Ticket triage and account brief generation via Groq LLM.",
    version="1.0.0",
)


@app.exception_handler(ValueError)
async def _val_err(request: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def _generic_err(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.post("/triage", response_model=TriageOutput, tags=["Triage"])
def triage_endpoint(ticket: TicketInput):
    return triage_ticket(ticket.subject, ticket.body)


@app.get("/account-brief/{account_id}", tags=["Account Brief"])
def account_brief_endpoint(account_id: str):
    result = get_account_brief(account_id)
    if isinstance(result, AccountBriefError):
        raise HTTPException(status_code=404, detail=result.model_dump())
    return result


@app.get("/health")
def health():
    return {"status": "ok"}
