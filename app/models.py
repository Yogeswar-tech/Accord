from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChangeStatus(str, Enum):
    DRAFT = "draft"
    PENDING_SPECIALIST = "pending_specialist"
    PENDING_CLIENT = "pending_client"
    APPROVED = "approved"
    EXECUTED = "executed"
    REJECTED = "rejected"


class RateCard(BaseModel):
    wardrobe_unit_price_inr: int = 24000
    wardrobe_labour_days_per_unit: float = 1.5
    overtime_fee_per_unit_inr: int = 7000


class CrewCalendar(BaseModel):
    daily_carpenters: int = 2
    horizon_days: int = 30
    note: str = "2 carpenters available daily for 30 days"


class JobItem(BaseModel):
    name: str
    quantity: int = 1
    unit: str = "unit"


class Job(BaseModel):
    job_id: str
    business: str = "Sharma Interiors"
    client: str
    scope_summary: str
    items: List[JobItem]
    wardrobe_count: int = 2
    deadline: str
    price_inr: int
    currency: str = "INR"
    rate_card: RateCard = Field(default_factory=RateCard)
    crew_calendar: CrewCalendar = Field(default_factory=CrewCalendar)
    updated_at: str = Field(default_factory=utc_now_iso)


class AgreementClause(BaseModel):
    clause_id: str
    title: str
    text: str
    category: str  # included | excluded | clarify
    keywords: List[str] = Field(default_factory=list)


class Agreement(BaseModel):
    agreement_id: str
    job_id: str
    business: str = "Sharma Interiors"
    client: str = "Priya Mehta"
    clauses: List[AgreementClause]


class ChangeVersion(BaseModel):
    n: int
    items: List[Dict[str, Any]]
    requested_deadline: str
    source_utterance: str
    at: str = Field(default_factory=utc_now_iso)


class EstimateOption(BaseModel):
    option_id: str  # "A" or "B"
    title: str
    deadline: str
    crew_type: str
    extra_cost_inr: int
    new_total_inr: int
    labour_days: float
    needs_specialist_check: bool
    needs_specialist_feasibility: bool = False
    summary: str


class ApprovalRecord(BaseModel):
    stage: str  # specialist | client
    actor: str
    decision: str  # feasible | approved | rejected
    comment: str = ""
    at: str = Field(default_factory=utc_now_iso)


class ChangeRequest(BaseModel):
    cr_id: str
    job_id: str
    status: ChangeStatus = ChangeStatus.DRAFT
    versions: List[ChangeVersion] = Field(default_factory=list)
    options: List[EstimateOption] = Field(default_factory=list)
    selected_option: Optional[EstimateOption] = None
    approvals: List[ApprovalRecord] = Field(default_factory=list)
    idempotency_key: str
    agreement_check: Optional[Dict[str, Any]] = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class AuditEvent(BaseModel):
    event_id: str
    type: str
    actor: str
    before: Optional[Any] = None
    after: Optional[Any] = None
    timestamp: str = Field(default_factory=utc_now_iso)
    cr_id: Optional[str] = None
    job_id: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)


class Metrics(BaseModel):
    first_audio_ms: List[float] = Field(default_factory=list)
    tool_calls: int = 0
    blocked_writes: int = 0


class ReviewActionPayload(BaseModel):
    actor: str = "reviewer"
    comment: str = ""
    reason: Optional[str] = None
    idempotency_key: Optional[str] = None
