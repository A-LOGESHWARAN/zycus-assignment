from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class UrgencyTier(str, Enum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class IssueCategory(str, Enum):
    BUG = "Bug"
    FEATURE_REQUEST = "Feature Request"
    HOW_TO = "How-To"
    PERFORMANCE = "Performance"
    BILLING = "Billing"
    INTEGRATION = "Integration"
    ONBOARDING = "Onboarding"
    DATA_LOSS = "Data Loss"


class TicketInput(BaseModel):
    subject: str
    body: str


class TriageOutput(BaseModel):
    product_area: str = Field(description="Product module the ticket relates to, e.g. 'Data Ingestion'")
    issue_category: IssueCategory
    urgency_tier: UrgencyTier
    reasoning: str = Field(description="Brief explanation for the classification decisions")
    matched_kb_doc: Optional[str] = Field(default=None, description="Path of the most relevant KB doc, if any")
    recommended_team: str
    draft_response: str = Field(description="Draft first-response message to send to the customer")


class RiskFlag(BaseModel):
    description: str
    quote: str = Field(description="Direct quote from a ticket body or escalation note supporting this flag")
    source_ticket_id: Optional[str] = Field(default=None, description="Ticket ID the quote came from, if applicable")


class AccountBrief(BaseModel):
    account_id: str
    executive_summary: str
    risks: list[RiskFlag]
    talking_points: list[str]


class AccountBriefError(BaseModel):
    error: str
    account_id: str
