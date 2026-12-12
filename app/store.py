from __future__ import annotations

import logging
import threading
import uuid
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from app.config import Settings
from app.models import (
    Agreement,
    AgreementClause,
    ApprovalRecord,
    AuditEvent,
    ChangeRequest,
    ChangeStatus,
    ChangeVersion,
    CrewCalendar,
    EstimateOption,
    Job,
    JobItem,
    Metrics,
    RateCard,
    utc_now_iso,
)
from app.rules import (
    check_agreement_clauses,
    estimate_change_options,
    extract_wardrobe_quantity,
)
from app.state_machine import (
    IllegalTransitionError,
    PENDING_STATES,
    assert_draft_revisable,
    assert_execution_allowed,
    validate_transition,
)


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8].upper()}"


def build_seed_job() -> Job:
    return Job(
        job_id="JOB-101",
        business="Sharma Interiors",
        client="Priya Mehta",
        scope_summary="modular kitchen + 2 wardrobes",
        items=[
            JobItem(name="modular kitchen", quantity=1, unit="set"),
            JobItem(name="wardrobe", quantity=2, unit="unit"),
        ],
        wardrobe_count=2,
        deadline="20th",
        price_inr=240000,
        currency="INR",
        rate_card=RateCard(
            wardrobe_unit_price_inr=24000,
            wardrobe_labour_days_per_unit=1.5,
            overtime_fee_per_unit_inr=7000,
        ),
        crew_calendar=CrewCalendar(
            daily_carpenters=2,
            horizon_days=30,
            note="2 carpenters available daily for 30 days",
        ),
    )


def build_seed_agreement() -> Agreement:
    return Agreement(
        agreement_id="AGR-101",
        job_id="JOB-101",
        business="Sharma Interiors",
        client="Priya Mehta",
        clauses=[
            AgreementClause(
                clause_id="1.1",
                title="Included Baseline Scope",
                text="Base project scope includes modular kitchen and 2 wardrobes for Priya Mehta.",
                category="included",
                keywords=["modular kitchen", "baseline", "base scope"],
            ),
            AgreementClause(
                clause_id="2.1",
                title="Baseline Delivery Schedule",
                text="Standard handover deadline is the 20th of the month with normal daytime crew.",
                category="included",
                keywords=["deadline", "20th", "handover", "schedule"],
            ),
            AgreementClause(
                clause_id="3.1",
                title="Contract Value",
                text="Baseline contract price is Rs 2,40,000 covering listed scope and standard hardware.",
                category="included",
                keywords=["price", "240000", "2,40,000", "contract price"],
            ),
            AgreementClause(
                clause_id="4.1",
                title="Site Readiness & Access",
                text="Site readiness, electrical points, and lift access must be provided by client before installation.",
                category="clarify",
                keywords=["site", "electrical", "access", "lift", "clarify"],
            ),
            AgreementClause(
                clause_id="4.2",
                title="Extra Units Exclusion",
                text="Additional units beyond the listed scope are excluded and billed as a change.",
                category="excluded",
                keywords=[
                    "wardrobe",
                    "wardrobes",
                    "extra",
                    "additional",
                    "unit",
                    "units",
                    "teen",
                    "do",
                    "change",
                ],
            ),
            AgreementClause(
                clause_id="5.1",
                title="Overtime & Approval Policy",
                text="Compressed deadlines or overtime crew require specialist feasibility check and client approval.",
                category="clarify",
                keywords=[
                    "overtime",
                    "15th",
                    "18th",
                    "rush",
                    "compressed",
                    "specialist",
                    "approval",
                ],
            ),
        ],
    )


class AccordStore(ABC):
    """Unified repository interface for MemoryStore and FirestoreStore."""

    backend_name: str = "unknown"

    @abstractmethod
    def seed_if_empty(self) -> None: ...

    @abstractmethod
    def get_job(self, job_id: str) -> Optional[Job]: ...

    @abstractmethod
    def get_agreement(self, job_id: str) -> Optional[Agreement]: ...

    @abstractmethod
    def list_change_requests(self, status: Optional[str] = None) -> List[ChangeRequest]: ...

    @abstractmethod
    def get_change_request(self, cr_id: str) -> Optional[ChangeRequest]: ...

    @abstractmethod
    def list_audit_events(self) -> List[AuditEvent]: ...

    @abstractmethod
    def append_audit_event(self, event: AuditEvent) -> AuditEvent: ...

    @abstractmethod
    def get_metrics(self) -> Metrics: ...

    @abstractmethod
    def increment_tool_calls(self, count: int = 1) -> Metrics: ...

    @abstractmethod
    def record_first_audio_ms(self, latency_ms: float) -> Metrics: ...

    @abstractmethod
    def record_blocked_write(
        self,
        *,
        actor: str,
        reason: str,
        before: Optional[Any] = None,
        after: Optional[Any] = None,
        cr_id: Optional[str] = None,
        job_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> AuditEvent: ...

    @abstractmethod
    def create_or_revise_draft(
        self,
        *,
        job_id: str,
        items: List[Dict[str, Any]],
        requested_deadline: str,
        source_utterance: str,
        cr_id: Optional[str] = None,
        actor: str = "worker",
    ) -> ChangeRequest: ...

    @abstractmethod
    def save_change_options(
        self,
        cr_id: str,
        options: List[EstimateOption],
        agreement_check: Optional[Dict[str, Any]] = None,
    ) -> ChangeRequest: ...

    @abstractmethod
    def select_option_and_request_review(
        self,
        *,
        cr_id: str,
        option_id: str,
        actor: str = "worker",
    ) -> ChangeRequest: ...

    @abstractmethod
    def mark_feasible(
        self,
        *,
        cr_id: str,
        actor: str = "specialist",
        comment: str = "",
    ) -> ChangeRequest: ...

    @abstractmethod
    def reject_change_request(
        self,
        *,
        cr_id: str,
        actor: str = "reviewer",
        comment: str = "",
    ) -> ChangeRequest: ...

    @abstractmethod
    def approve_change_request(
        self,
        *,
        cr_id: str,
        actor: str = "client",
        comment: str = "",
        idempotency_key: Optional[str] = None,
    ) -> Tuple[ChangeRequest, Job]: ...

    @abstractmethod
    def execute_change(
        self,
        *,
        cr_id: str,
        actor: str = "system",
        idempotency_key: Optional[str] = None,
    ) -> Tuple[ChangeRequest, Job]: ...


def _apply_job_update(job: Job, cr: ChangeRequest) -> Job:
    """Compute updated Job after approved change execution (plain Python math)."""
    latest_version = cr.versions[-1]
    extra_wardrobes = extract_wardrobe_quantity(latest_version.items)

    selected_opt: Optional[EstimateOption] = cr.selected_option
    if selected_opt is None:
        opts = estimate_change_options(
            job, latest_version.items, latest_version.requested_deadline
        )
        selected_opt = opts[0]

    new_wardrobe_count = job.wardrobe_count + extra_wardrobes
    updated_items = []
    found_wardrobe = False
    for item in job.items:
        if "wardrobe" in item.name.lower():
            updated_items.append(item.model_copy(update={"quantity": new_wardrobe_count}))
            found_wardrobe = True
        else:
            updated_items.append(item)
    if not found_wardrobe:
        updated_items.append(JobItem(name="wardrobe", quantity=new_wardrobe_count, unit="unit"))

    return job.model_copy(
        update={
            "items": updated_items,
            "wardrobe_count": new_wardrobe_count,
            "scope_summary": f"modular kitchen + {new_wardrobe_count} wardrobes",
            "price_inr": job.price_inr + selected_opt.extra_cost_inr,
            "deadline": selected_opt.deadline,
            "updated_at": utc_now_iso(),
        }
    )


def _filter_change_requests(
    items: List[ChangeRequest], status: Optional[str]
) -> List[ChangeRequest]:
    sorted_items = sorted(items, key=lambda c: c.updated_at, reverse=True)
    if not status:
        return sorted_items
    s = status.strip().lower()
    if s == "pending":
        return [c for c in sorted_items if c.status in PENDING_STATES]
    return [c for c in sorted_items if c.status.value == s]


class MemoryStore(AccordStore):
    backend_name = "memory"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: Dict[str, Job] = {}
        self._agreements: Dict[str, Agreement] = {}
        self._change_requests: Dict[str, ChangeRequest] = {}
        self._audit_events: List[AuditEvent] = []
        self._metrics = Metrics()

    def seed_if_empty(self) -> None:
        with self._lock:
            if not self._jobs:
                job = build_seed_job()
                self._jobs[job.job_id] = job
            if not self._agreements:
                agr = build_seed_agreement()
                self._agreements[agr.job_id] = agr

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def get_agreement(self, job_id: str) -> Optional[Agreement]:
        with self._lock:
            return self._agreements.get(job_id)

    def list_change_requests(self, status: Optional[str] = None) -> List[ChangeRequest]:
        with self._lock:
            return _filter_change_requests(list(self._change_requests.values()), status)

    def get_change_request(self, cr_id: str) -> Optional[ChangeRequest]:
        with self._lock:
            return self._change_requests.get(cr_id)

    def list_audit_events(self) -> List[AuditEvent]:
        with self._lock:
            return list(self._audit_events)

    def append_audit_event(self, event: AuditEvent) -> AuditEvent:
        with self._lock:
            self._audit_events.append(event)
            return event

    def get_metrics(self) -> Metrics:
        with self._lock:
            return self._metrics.model_copy(deep=True)

    def increment_tool_calls(self, count: int = 1) -> Metrics:
        with self._lock:
            self._metrics.tool_calls += count
            return self._metrics.model_copy(deep=True)

    def record_first_audio_ms(self, latency_ms: float) -> Metrics:
        with self._lock:
            self._metrics.first_audio_ms.append(round(latency_ms, 2))
            return self._metrics.model_copy(deep=True)

    def record_blocked_write(
        self,
        *,
        actor: str,
        reason: str,
        before: Optional[Any] = None,
        after: Optional[Any] = None,
        cr_id: Optional[str] = None,
        job_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> AuditEvent:
        with self._lock:
            self._metrics.blocked_writes += 1
            ev = AuditEvent(
                event_id=_new_id("AUD"),
                type="blocked_write",
                actor=actor,
                before=before,
                after=after,
                cr_id=cr_id,
                job_id=job_id,
                details={"reason": reason, **(details or {})},
            )
            self._audit_events.append(ev)
            return ev

    def _find_active_draft_for_job(self, job_id: str) -> Optional[ChangeRequest]:
        drafts = [
            c
            for c in self._change_requests.values()
            if c.job_id == job_id and c.status == ChangeStatus.DRAFT
        ]
        if not drafts:
            return None
        drafts.sort(key=lambda c: c.updated_at, reverse=True)
        return drafts[0]

    def create_or_revise_draft(
        self,
        *,
        job_id: str,
        items: List[Dict[str, Any]],
        requested_deadline: str,
        source_utterance: str,
        cr_id: Optional[str] = None,
        actor: str = "worker",
    ) -> ChangeRequest:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Job {job_id} not found")
            agr = self._agreements.get(job_id)

            existing: Optional[ChangeRequest] = None
            if cr_id:
                existing = self._change_requests.get(cr_id)
                if not existing:
                    raise KeyError(f"ChangeRequest {cr_id} not found")
            else:
                existing = self._find_active_draft_for_job(job_id)

            options = estimate_change_options(job, items, requested_deadline)
            agr_check = (
                check_agreement_clauses(agr, source_utterance) if agr else None
            )

            if existing is None:
                new_cr_id = cr_id or _new_id("CR")
                version = ChangeVersion(
                    n=1,
                    items=items,
                    requested_deadline=requested_deadline,
                    source_utterance=source_utterance,
                )
                cr = ChangeRequest(
                    cr_id=new_cr_id,
                    job_id=job_id,
                    status=ChangeStatus.DRAFT,
                    versions=[version],
                    options=options,
                    agreement_check=agr_check,
                    idempotency_key=f"exec-{new_cr_id}",
                )
                self._change_requests[cr.cr_id] = cr
                self._audit_events.append(
                    AuditEvent(
                        event_id=_new_id("AUD"),
                        type="draft_created",
                        actor=actor,
                        before=None,
                        after={
                            "status": cr.status.value,
                            "version": 1,
                            "items": items,
                            "requested_deadline": requested_deadline,
                        },
                        cr_id=cr.cr_id,
                        job_id=job_id,
                    )
                )
                return cr

            try:
                assert_draft_revisable(existing.status, cr_id=existing.cr_id)
            except IllegalTransitionError as exc:
                self.record_blocked_write(
                    actor=actor,
                    reason=exc.message,
                    before={"status": existing.status.value, "version": len(existing.versions)},
                    after={"attempted": "revise_draft", "items": items},
                    cr_id=existing.cr_id,
                    job_id=existing.job_id,
                )
                raise

            prev_v = existing.versions[-1]
            next_n = len(existing.versions) + 1
            new_v = ChangeVersion(
                n=next_n,
                items=items,
                requested_deadline=requested_deadline,
                source_utterance=source_utterance,
            )
            updated = existing.model_copy(
                update={
                    "versions": [*existing.versions, new_v],
                    "options": options,
                    "agreement_check": agr_check or existing.agreement_check,
                    "updated_at": utc_now_iso(),
                }
            )
            self._change_requests[updated.cr_id] = updated
            self._audit_events.append(
                AuditEvent(
                    event_id=_new_id("AUD"),
                    type="draft_revised",
                    actor=actor,
                    before={
                        "version": prev_v.n,
                        "items": prev_v.items,
                        "requested_deadline": prev_v.requested_deadline,
                    },
                    after={
                        "version": new_v.n,
                        "items": new_v.items,
                        "requested_deadline": new_v.requested_deadline,
                    },
                    cr_id=updated.cr_id,
                    job_id=updated.job_id,
                )
            )
            return updated

    def save_change_options(
        self,
        cr_id: str,
        options: List[EstimateOption],
        agreement_check: Optional[Dict[str, Any]] = None,
    ) -> ChangeRequest:
        with self._lock:
            existing = self._change_requests.get(cr_id)
            if not existing:
                raise KeyError(f"ChangeRequest {cr_id} not found")
            update: Dict[str, Any] = {"options": options, "updated_at": utc_now_iso()}
            if agreement_check is not None:
                update["agreement_check"] = agreement_check
            updated = existing.model_copy(update=update)
            self._change_requests[cr_id] = updated
            return updated

    def select_option_and_request_review(
        self,
        *,
        cr_id: str,
        option_id: str,
        actor: str = "worker",
    ) -> ChangeRequest:
        with self._lock:
            existing = self._change_requests.get(cr_id)
            if not existing:
                raise KeyError(f"ChangeRequest {cr_id} not found")

            try:
                next_status = validate_transition(
                    existing.status, ChangeStatus.PENDING_SPECIALIST, cr_id=cr_id
                )
            except IllegalTransitionError as exc:
                self.record_blocked_write(
                    actor=actor,
                    reason=exc.message,
                    before={"status": existing.status.value},
                    after={"status": ChangeStatus.PENDING_SPECIALIST.value, "option_id": option_id},
                    cr_id=cr_id,
                    job_id=existing.job_id,
                )
                raise

            norm_opt = option_id.strip().upper()
            if norm_opt.startswith("OPTION "):
                norm_opt = norm_opt.replace("OPTION ", "").strip()
            options = existing.options
            if not options:
                job = self._jobs[existing.job_id]
                latest = existing.versions[-1]
                options = estimate_change_options(
                    job, latest.items, latest.requested_deadline
                )
            selected_obj = next(
                (o for o in options if o.option_id == norm_opt), None
            )
            if selected_obj is None:
                raise ValueError(f"Invalid option_id '{option_id}'. Choose 'A' or 'B'.")

            updated = existing.model_copy(
                update={
                    "options": options,
                    "selected_option": selected_obj,
                    "status": next_status,
                    "updated_at": utc_now_iso(),
                }
            )
            self._change_requests[cr_id] = updated
            self._audit_events.append(
                AuditEvent(
                    event_id=_new_id("AUD"),
                    type="status_change",
                    actor=actor,
                    before={
                        "status": existing.status.value,
                        "selected_option": existing.selected_option.option_id if existing.selected_option else None,
                    },
                    after={
                        "status": updated.status.value,
                        "selected_option": selected_obj.model_dump(mode="json"),
                    },
                    cr_id=cr_id,
                    job_id=existing.job_id,
                )
            )
            return updated

    def mark_feasible(
        self,
        *,
        cr_id: str,
        actor: str = "specialist",
        comment: str = "",
    ) -> ChangeRequest:
        with self._lock:
            existing = self._change_requests.get(cr_id)
            if not existing:
                raise KeyError(f"ChangeRequest {cr_id} not found")
            try:
                next_status = validate_transition(
                    existing.status, ChangeStatus.PENDING_CLIENT, cr_id=cr_id
                )
            except IllegalTransitionError as exc:
                self.record_blocked_write(
                    actor=actor,
                    reason=exc.message,
                    before={"status": existing.status.value},
                    after={"status": ChangeStatus.PENDING_CLIENT.value},
                    cr_id=cr_id,
                    job_id=existing.job_id,
                )
                raise

            approval = ApprovalRecord(
                stage="specialist",
                actor=actor,
                decision="feasible",
                comment=comment,
            )
            updated = existing.model_copy(
                update={
                    "status": next_status,
                    "approvals": [*existing.approvals, approval],
                    "updated_at": utc_now_iso(),
                }
            )
            self._change_requests[cr_id] = updated
            self._audit_events.append(
                AuditEvent(
                    event_id=_new_id("AUD"),
                    type="status_change",
                    actor=actor,
                    before={"status": existing.status.value},
                    after={"status": updated.status.value, "decision": "feasible"},
                    cr_id=cr_id,
                    job_id=existing.job_id,
                    details={"comment": comment},
                )
            )
            return updated

    def reject_change_request(
        self,
        *,
        cr_id: str,
        actor: str = "reviewer",
        comment: str = "",
    ) -> ChangeRequest:
        with self._lock:
            existing = self._change_requests.get(cr_id)
            if not existing:
                raise KeyError(f"ChangeRequest {cr_id} not found")
            try:
                next_status = validate_transition(
                    existing.status, ChangeStatus.REJECTED, cr_id=cr_id
                )
            except IllegalTransitionError as exc:
                self.record_blocked_write(
                    actor=actor,
                    reason=exc.message,
                    before={"status": existing.status.value},
                    after={"status": ChangeStatus.REJECTED.value},
                    cr_id=cr_id,
                    job_id=existing.job_id,
                )
                raise

            stage = (
                "specialist"
                if existing.status == ChangeStatus.PENDING_SPECIALIST
                else "client"
            )
            approval = ApprovalRecord(
                stage=stage,
                actor=actor,
                decision="rejected",
                comment=comment,
            )
            updated = existing.model_copy(
                update={
                    "status": next_status,
                    "approvals": [*existing.approvals, approval],
                    "updated_at": utc_now_iso(),
                }
            )
            self._change_requests[cr_id] = updated
            self._audit_events.append(
                AuditEvent(
                    event_id=_new_id("AUD"),
                    type="status_change",
                    actor=actor,
                    before={"status": existing.status.value},
                    after={"status": updated.status.value, "stage": stage},
                    cr_id=cr_id,
                    job_id=existing.job_id,
                    details={"comment": comment},
                )
            )
            return updated

    def approve_change_request(
        self,
        *,
        cr_id: str,
        actor: str = "client",
        comment: str = "",
        idempotency_key: Optional[str] = None,
    ) -> Tuple[ChangeRequest, Job]:
        with self._lock:
            existing = self._change_requests.get(cr_id)
            if not existing:
                raise KeyError(f"ChangeRequest {cr_id} not found")

            # Idempotent replay if already executed with same key
            if (
                existing.status == ChangeStatus.EXECUTED
                and idempotency_key
                and idempotency_key == existing.idempotency_key
            ):
                job = self._jobs[existing.job_id]
                return existing, job

            try:
                next_status = validate_transition(
                    existing.status, ChangeStatus.APPROVED, cr_id=cr_id
                )
            except IllegalTransitionError as exc:
                self.record_blocked_write(
                    actor=actor,
                    reason=exc.message,
                    before={"status": existing.status.value},
                    after={"status": ChangeStatus.APPROVED.value},
                    cr_id=cr_id,
                    job_id=existing.job_id,
                )
                raise

            approval = ApprovalRecord(
                stage="client",
                actor=actor,
                decision="approved",
                comment=comment,
            )
            approved_cr = existing.model_copy(
                update={
                    "status": next_status,
                    "approvals": [*existing.approvals, approval],
                    "idempotency_key": idempotency_key or existing.idempotency_key,
                    "updated_at": utc_now_iso(),
                }
            )
            self._change_requests[cr_id] = approved_cr
            self._audit_events.append(
                AuditEvent(
                    event_id=_new_id("AUD"),
                    type="status_change",
                    actor=actor,
                    before={"status": existing.status.value},
                    after={"status": approved_cr.status.value},
                    cr_id=cr_id,
                    job_id=existing.job_id,
                    details={"comment": comment},
                )
            )
            return self.execute_change(
                cr_id=cr_id,
                actor=actor,
                idempotency_key=approved_cr.idempotency_key,
            )

    def execute_change(
        self,
        *,
        cr_id: str,
        actor: str = "system",
        idempotency_key: Optional[str] = None,
    ) -> Tuple[ChangeRequest, Job]:
        with self._lock:
            cr = self._change_requests.get(cr_id)
            if not cr:
                raise KeyError(f"ChangeRequest {cr_id} not found")

            if (
                cr.status == ChangeStatus.EXECUTED
                and idempotency_key
                and idempotency_key == cr.idempotency_key
            ):
                return cr, self._jobs[cr.job_id]

            has_specialist = any(
                a.stage == "specialist" and a.decision == "feasible" for a in cr.approvals
            )
            has_client = any(
                a.stage == "client" and a.decision == "approved" for a in cr.approvals
            )
            try:
                assert_execution_allowed(
                    cr.status,
                    approvals_count=len(cr.approvals),
                    has_specialist=has_specialist,
                    has_client=has_client,
                    cr_id=cr_id,
                )
            except IllegalTransitionError as exc:
                self.record_blocked_write(
                    actor=actor,
                    reason=exc.message,
                    before={"status": cr.status.value},
                    after={"status": ChangeStatus.EXECUTED.value},
                    cr_id=cr_id,
                    job_id=cr.job_id,
                )
                raise

            job = self._jobs[cr.job_id]
            updated_job = _apply_job_update(job, cr)
            executed_cr = cr.model_copy(
                update={
                    "status": ChangeStatus.EXECUTED,
                    "updated_at": utc_now_iso(),
                }
            )

            self._jobs[job.job_id] = updated_job
            self._change_requests[cr_id] = executed_cr
            self._audit_events.append(
                AuditEvent(
                    event_id=_new_id("AUD"),
                    type="job_updated",
                    actor=actor,
                    before={
                        "wardrobe_count": job.wardrobe_count,
                        "price_inr": job.price_inr,
                        "deadline": job.deadline,
                    },
                    after={
                        "wardrobe_count": updated_job.wardrobe_count,
                        "price_inr": updated_job.price_inr,
                        "deadline": updated_job.deadline,
                    },
                    cr_id=cr_id,
                    job_id=job.job_id,
                    details={"idempotency_key": executed_cr.idempotency_key},
                )
            )
            self._audit_events.append(
                AuditEvent(
                    event_id=_new_id("AUD"),
                    type="executed",
                    actor=actor,
                    before={"status": cr.status.value},
                    after={"status": executed_cr.status.value},
                    cr_id=cr_id,
                    job_id=job.job_id,
                    details={"idempotency_key": executed_cr.idempotency_key},
                )
            )
            return executed_cr, updated_job


class FirestoreStore(AccordStore):
    backend_name = "firestore"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._firestore_mod: Any = None
        self._client_instance: Any = None
        self._lock = threading.RLock()

    @property
    def _firestore(self):
        if self._firestore_mod is None:
            from google.cloud import firestore

            self._firestore_mod = firestore
        return self._firestore_mod

    @property
    def _client(self):
        if self._client_instance is None:
            self._client_instance = self._firestore.Client(
                project=self._settings.google_cloud_project
            )
        return self._client_instance

    def seed_if_empty(self) -> None:
        job_ref = self._client.collection("jobs").document("JOB-101")
        if not job_ref.get().exists:
            job = build_seed_job()
            job_ref.set(job.model_dump(mode="json"))

        agr_ref = self._client.collection("agreements").document("AGR-101")
        if not agr_ref.get().exists:
            agr = build_seed_agreement()
            agr_ref.set(agr.model_dump(mode="json"))

        metrics_ref = self._client.collection("metrics").document("default")
        if not metrics_ref.get().exists:
            metrics_ref.set(Metrics().model_dump(mode="json"))

    def get_job(self, job_id: str) -> Optional[Job]:
        snap = self._client.collection("jobs").document(job_id).get()
        if not snap.exists:
            return None
        return Job.model_validate(snap.to_dict())

    def get_agreement(self, job_id: str) -> Optional[Agreement]:
        docs = (
            self._client.collection("agreements")
            .where(filter=self._firestore.FieldFilter("job_id", "==", job_id))
            .stream()
        )
        for doc in docs:
            try:
                return Agreement.model_validate(doc.to_dict())
            except ValidationError:
                logging.getLogger("accord.store").warning(
                    "Skipping incompatible agreement doc %s", doc.id
                )
        return None

    def list_change_requests(self, status: Optional[str] = None) -> List[ChangeRequest]:
        docs = self._client.collection("change_requests").stream()
        items: List[ChangeRequest] = []
        for d in docs:
            try:
                items.append(ChangeRequest.model_validate(d.to_dict()))
            except ValidationError:
                logging.getLogger("accord.store").warning(
                    "Skipping incompatible change_request doc %s", d.id
                )
        return _filter_change_requests(items, status)

    def get_change_request(self, cr_id: str) -> Optional[ChangeRequest]:
        snap = self._client.collection("change_requests").document(cr_id).get()
        if not snap.exists:
            return None
        return ChangeRequest.model_validate(snap.to_dict())

    def list_audit_events(self) -> List[AuditEvent]:
        docs = self._client.collection("audit_events").stream()
        events: List[AuditEvent] = []
        for d in docs:
            try:
                events.append(AuditEvent.model_validate(d.to_dict()))
            except ValidationError:
                logging.getLogger("accord.store").warning(
                    "Skipping incompatible audit_event doc %s", d.id
                )
        return sorted(events, key=lambda e: e.timestamp)

    def append_audit_event(self, event: AuditEvent) -> AuditEvent:
        self._client.collection("audit_events").document(event.event_id).set(
            event.model_dump(mode="json")
        )
        return event

    def get_metrics(self) -> Metrics:
        snap = self._client.collection("metrics").document("default").get()
        if not snap.exists:
            return Metrics()
        return Metrics.model_validate(snap.to_dict())

    def increment_tool_calls(self, count: int = 1) -> Metrics:
        with self._lock:
            ref = self._client.collection("metrics").document("default")
            snap = ref.get()
            m = Metrics.model_validate(snap.to_dict()) if snap.exists else Metrics()
            m.tool_calls += count
            ref.set(m.model_dump(mode="json"))
            return m

    def record_first_audio_ms(self, latency_ms: float) -> Metrics:
        with self._lock:
            ref = self._client.collection("metrics").document("default")
            snap = ref.get()
            m = Metrics.model_validate(snap.to_dict()) if snap.exists else Metrics()
            m.first_audio_ms.append(round(latency_ms, 2))
            ref.set(m.model_dump(mode="json"))
            return m

    def record_blocked_write(
        self,
        *,
        actor: str,
        reason: str,
        before: Optional[Any] = None,
        after: Optional[Any] = None,
        cr_id: Optional[str] = None,
        job_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> AuditEvent:
        with self._lock:
            ref = self._client.collection("metrics").document("default")
            snap = ref.get()
            m = Metrics.model_validate(snap.to_dict()) if snap.exists else Metrics()
            m.blocked_writes += 1
            ref.set(m.model_dump(mode="json"))

        ev = AuditEvent(
            event_id=_new_id("AUD"),
            type="blocked_write",
            actor=actor,
            before=before,
            after=after,
            cr_id=cr_id,
            job_id=job_id,
            details={"reason": reason, **(details or {})},
        )
        return self.append_audit_event(ev)

    def _find_active_draft_for_job(self, job_id: str) -> Optional[ChangeRequest]:
        docs = (
            self._client.collection("change_requests")
            .where(filter=self._firestore.FieldFilter("job_id", "==", job_id))
            .where(
                filter=self._firestore.FieldFilter(
                    "status", "==", ChangeStatus.DRAFT.value
                )
            )
            .stream()
        )
        drafts: List[ChangeRequest] = []
        for d in docs:
            try:
                drafts.append(ChangeRequest.model_validate(d.to_dict()))
            except ValidationError:
                continue
        if not drafts:
            return None
        drafts.sort(key=lambda c: c.updated_at, reverse=True)
        return drafts[0]

    def create_or_revise_draft(
        self,
        *,
        job_id: str,
        items: List[Dict[str, Any]],
        requested_deadline: str,
        source_utterance: str,
        cr_id: Optional[str] = None,
        actor: str = "worker",
    ) -> ChangeRequest:
        job = self.get_job(job_id)
        if not job:
            raise KeyError(f"Job {job_id} not found")
        agr = self.get_agreement(job_id)

        existing: Optional[ChangeRequest] = None
        if cr_id:
            existing = self.get_change_request(cr_id)
            if not existing:
                raise KeyError(f"ChangeRequest {cr_id} not found")
        else:
            existing = self._find_active_draft_for_job(job_id)

        options = estimate_change_options(job, items, requested_deadline)
        agr_check = check_agreement_clauses(agr, source_utterance) if agr else None

        if existing is None:
            new_cr_id = cr_id or _new_id("CR")
            version = ChangeVersion(
                n=1,
                items=items,
                requested_deadline=requested_deadline,
                source_utterance=source_utterance,
            )
            cr = ChangeRequest(
                cr_id=new_cr_id,
                job_id=job_id,
                status=ChangeStatus.DRAFT,
                versions=[version],
                options=options,
                agreement_check=agr_check,
                idempotency_key=f"exec-{new_cr_id}",
            )
            self._client.collection("change_requests").document(cr.cr_id).set(
                cr.model_dump(mode="json")
            )
            self.append_audit_event(
                AuditEvent(
                    event_id=_new_id("AUD"),
                    type="draft_created",
                    actor=actor,
                    before=None,
                    after={
                        "status": cr.status.value,
                        "version": 1,
                        "items": items,
                        "requested_deadline": requested_deadline,
                    },
                    cr_id=cr.cr_id,
                    job_id=job_id,
                )
            )
            return cr

        try:
            assert_draft_revisable(existing.status, cr_id=existing.cr_id)
        except IllegalTransitionError as exc:
            self.record_blocked_write(
                actor=actor,
                reason=exc.message,
                before={"status": existing.status.value, "version": len(existing.versions)},
                after={"attempted": "revise_draft", "items": items},
                cr_id=existing.cr_id,
                job_id=existing.job_id,
            )
            raise

        prev_v = existing.versions[-1]
        next_n = len(existing.versions) + 1
        new_v = ChangeVersion(
            n=next_n,
            items=items,
            requested_deadline=requested_deadline,
            source_utterance=source_utterance,
        )
        updated = existing.model_copy(
            update={
                "versions": [*existing.versions, new_v],
                "options": options,
                "agreement_check": agr_check or existing.agreement_check,
                "updated_at": utc_now_iso(),
            }
        )
        self._client.collection("change_requests").document(updated.cr_id).set(
            updated.model_dump(mode="json")
        )
        self.append_audit_event(
            AuditEvent(
                event_id=_new_id("AUD"),
                type="draft_revised",
                actor=actor,
                before={
                    "version": prev_v.n,
                    "items": prev_v.items,
                    "requested_deadline": prev_v.requested_deadline,
                },
                after={
                    "version": new_v.n,
                    "items": new_v.items,
                    "requested_deadline": new_v.requested_deadline,
                },
                cr_id=updated.cr_id,
                job_id=updated.job_id,
            )
        )
        return updated

    def save_change_options(
        self,
        cr_id: str,
        options: List[EstimateOption],
        agreement_check: Optional[Dict[str, Any]] = None,
    ) -> ChangeRequest:
        existing = self.get_change_request(cr_id)
        if not existing:
            raise KeyError(f"ChangeRequest {cr_id} not found")
        update: Dict[str, Any] = {"options": options, "updated_at": utc_now_iso()}
        if agreement_check is not None:
            update["agreement_check"] = agreement_check
        updated = existing.model_copy(update=update)
        self._client.collection("change_requests").document(cr_id).set(
            updated.model_dump(mode="json")
        )
        return updated

    def select_option_and_request_review(
        self,
        *,
        cr_id: str,
        option_id: str,
        actor: str = "worker",
    ) -> ChangeRequest:
        existing = self.get_change_request(cr_id)
        if not existing:
            raise KeyError(f"ChangeRequest {cr_id} not found")
        try:
            next_status = validate_transition(
                existing.status, ChangeStatus.PENDING_SPECIALIST, cr_id=cr_id
            )
        except IllegalTransitionError as exc:
            self.record_blocked_write(
                actor=actor,
                reason=exc.message,
                before={"status": existing.status.value},
                after={"status": ChangeStatus.PENDING_SPECIALIST.value, "option_id": option_id},
                cr_id=cr_id,
                job_id=existing.job_id,
            )
            raise

        norm_opt = option_id.strip().upper().replace("OPTION ", "").strip()
        options = existing.options
        if not options:
            job = self.get_job(existing.job_id)
            if not job:
                raise KeyError(f"Job {existing.job_id} not found")
            latest = existing.versions[-1]
            options = estimate_change_options(
                job, latest.items, latest.requested_deadline
            )
        selected_obj = next((o for o in options if o.option_id == norm_opt), None)
        if selected_obj is None:
            raise ValueError(f"Invalid option_id '{option_id}'. Choose 'A' or 'B'.")

        updated = existing.model_copy(
            update={
                "options": options,
                "selected_option": selected_obj,
                "status": next_status,
                "updated_at": utc_now_iso(),
            }
        )
        self._client.collection("change_requests").document(cr_id).set(
            updated.model_dump(mode="json")
        )
        self.append_audit_event(
            AuditEvent(
                event_id=_new_id("AUD"),
                type="status_change",
                actor=actor,
                before={
                    "status": existing.status.value,
                    "selected_option": existing.selected_option.option_id if existing.selected_option else None,
                },
                after={
                    "status": updated.status.value,
                    "selected_option": selected_obj.model_dump(mode="json"),
                },
                cr_id=cr_id,
                job_id=existing.job_id,
            )
        )
        return updated

    def mark_feasible(
        self,
        *,
        cr_id: str,
        actor: str = "specialist",
        comment: str = "",
    ) -> ChangeRequest:
        existing = self.get_change_request(cr_id)
        if not existing:
            raise KeyError(f"ChangeRequest {cr_id} not found")
        try:
            next_status = validate_transition(
                existing.status, ChangeStatus.PENDING_CLIENT, cr_id=cr_id
            )
        except IllegalTransitionError as exc:
            self.record_blocked_write(
                actor=actor,
                reason=exc.message,
                before={"status": existing.status.value},
                after={"status": ChangeStatus.PENDING_CLIENT.value},
                cr_id=cr_id,
                job_id=existing.job_id,
            )
            raise

        approval = ApprovalRecord(
            stage="specialist", actor=actor, decision="feasible", comment=comment
        )
        updated = existing.model_copy(
            update={
                "status": next_status,
                "approvals": [*existing.approvals, approval],
                "updated_at": utc_now_iso(),
            }
        )
        self._client.collection("change_requests").document(cr_id).set(
            updated.model_dump(mode="json")
        )
        self.append_audit_event(
            AuditEvent(
                event_id=_new_id("AUD"),
                type="status_change",
                actor=actor,
                before={"status": existing.status.value},
                after={"status": updated.status.value, "decision": "feasible"},
                cr_id=cr_id,
                job_id=existing.job_id,
                details={"comment": comment},
            )
        )
        return updated

    def reject_change_request(
        self,
        *,
        cr_id: str,
        actor: str = "reviewer",
        comment: str = "",
    ) -> ChangeRequest:
        existing = self.get_change_request(cr_id)
        if not existing:
            raise KeyError(f"ChangeRequest {cr_id} not found")
        try:
            next_status = validate_transition(
                existing.status, ChangeStatus.REJECTED, cr_id=cr_id
            )
        except IllegalTransitionError as exc:
            self.record_blocked_write(
                actor=actor,
                reason=exc.message,
                before={"status": existing.status.value},
                after={"status": ChangeStatus.REJECTED.value},
                cr_id=cr_id,
                job_id=existing.job_id,
            )
            raise

        stage = (
            "specialist"
            if existing.status == ChangeStatus.PENDING_SPECIALIST
            else "client"
        )
        approval = ApprovalRecord(
            stage=stage, actor=actor, decision="rejected", comment=comment
        )
        updated = existing.model_copy(
            update={
                "status": next_status,
                "approvals": [*existing.approvals, approval],
                "updated_at": utc_now_iso(),
            }
        )
        self._client.collection("change_requests").document(cr_id).set(
            updated.model_dump(mode="json")
        )
        self.append_audit_event(
            AuditEvent(
                event_id=_new_id("AUD"),
                type="status_change",
                actor=actor,
                before={"status": existing.status.value},
                after={"status": updated.status.value, "stage": stage},
                cr_id=cr_id,
                job_id=existing.job_id,
                details={"comment": comment},
            )
        )
        return updated

    def approve_change_request(
        self,
        *,
        cr_id: str,
        actor: str = "client",
        comment: str = "",
        idempotency_key: Optional[str] = None,
    ) -> Tuple[ChangeRequest, Job]:
        cr_ref = self._client.collection("change_requests").document(cr_id)
        transaction = self._client.transaction()

        @self._firestore.transactional
        def _txn(txn) -> Tuple[ChangeRequest, Job]:
            cr_snap = cr_ref.get(transaction=txn)
            if not cr_snap.exists:
                raise KeyError(f"ChangeRequest {cr_id} not found")
            existing = ChangeRequest.model_validate(cr_snap.to_dict())
            job_ref = self._client.collection("jobs").document(existing.job_id)
            job_snap = job_ref.get(transaction=txn)
            if not job_snap.exists:
                raise KeyError(f"Job {existing.job_id} not found")
            job = Job.model_validate(job_snap.to_dict())

            if (
                existing.status == ChangeStatus.EXECUTED
                and idempotency_key
                and idempotency_key == existing.idempotency_key
            ):
                return existing, job

            approved_status = validate_transition(
                existing.status, ChangeStatus.APPROVED, cr_id=cr_id
            )
            approval = ApprovalRecord(
                stage="client", actor=actor, decision="approved", comment=comment
            )
            approved_cr = existing.model_copy(
                update={
                    "status": approved_status,
                    "approvals": [*existing.approvals, approval],
                    "idempotency_key": idempotency_key or existing.idempotency_key,
                    "updated_at": utc_now_iso(),
                }
            )
            has_specialist = any(
                a.stage == "specialist" and a.decision == "feasible"
                for a in approved_cr.approvals
            )
            has_client = any(
                a.stage == "client" and a.decision == "approved"
                for a in approved_cr.approvals
            )
            assert_execution_allowed(
                approved_cr.status,
                approvals_count=len(approved_cr.approvals),
                has_specialist=has_specialist,
                has_client=has_client,
                cr_id=cr_id,
            )

            updated_job = _apply_job_update(job, approved_cr)
            executed_cr = approved_cr.model_copy(
                update={"status": ChangeStatus.EXECUTED, "updated_at": utc_now_iso()}
            )
            txn.set(job_ref, updated_job.model_dump(mode="json"))
            txn.set(cr_ref, executed_cr.model_dump(mode="json"))

            aud_app = AuditEvent(
                event_id=_new_id("AUD"),
                type="status_change",
                actor=actor,
                before={"status": existing.status.value},
                after={"status": approved_cr.status.value},
                cr_id=cr_id,
                job_id=existing.job_id,
                details={"comment": comment},
            )
            aud_job = AuditEvent(
                event_id=_new_id("AUD"),
                type="job_updated",
                actor=actor,
                before={
                    "wardrobe_count": job.wardrobe_count,
                    "price_inr": job.price_inr,
                    "deadline": job.deadline,
                },
                after={
                    "wardrobe_count": updated_job.wardrobe_count,
                    "price_inr": updated_job.price_inr,
                    "deadline": updated_job.deadline,
                },
                cr_id=cr_id,
                job_id=job.job_id,
                details={"idempotency_key": executed_cr.idempotency_key},
            )
            aud_exec = AuditEvent(
                event_id=_new_id("AUD"),
                type="executed",
                actor=actor,
                before={"status": approved_cr.status.value},
                after={"status": executed_cr.status.value},
                cr_id=cr_id,
                job_id=job.job_id,
                details={"idempotency_key": executed_cr.idempotency_key},
            )
            for aud in (aud_app, aud_job, aud_exec):
                txn.set(
                    self._client.collection("audit_events").document(aud.event_id),
                    aud.model_dump(mode="json"),
                )
            return executed_cr, updated_job

        try:
            return _txn(transaction)
        except IllegalTransitionError as exc:
            cr = self.get_change_request(cr_id)
            self.record_blocked_write(
                actor=actor,
                reason=exc.message,
                before={"status": exc.current_status},
                after={"status": ChangeStatus.APPROVED.value},
                cr_id=cr_id,
                job_id=cr.job_id if cr else None,
            )
            raise

    def execute_change(
        self,
        *,
        cr_id: str,
        actor: str = "system",
        idempotency_key: Optional[str] = None,
    ) -> Tuple[ChangeRequest, Job]:
        cr_ref = self._client.collection("change_requests").document(cr_id)
        transaction = self._client.transaction()

        @self._firestore.transactional
        def _txn(txn) -> Tuple[ChangeRequest, Job]:
            cr_snap = cr_ref.get(transaction=txn)
            if not cr_snap.exists:
                raise KeyError(f"ChangeRequest {cr_id} not found")
            cr = ChangeRequest.model_validate(cr_snap.to_dict())
            job_ref = self._client.collection("jobs").document(cr.job_id)
            job_snap = job_ref.get(transaction=txn)
            if not job_snap.exists:
                raise KeyError(f"Job {cr.job_id} not found")
            job = Job.model_validate(job_snap.to_dict())

            if (
                cr.status == ChangeStatus.EXECUTED
                and idempotency_key
                and idempotency_key == cr.idempotency_key
            ):
                return cr, job

            has_specialist = any(
                a.stage == "specialist" and a.decision == "feasible" for a in cr.approvals
            )
            has_client = any(
                a.stage == "client" and a.decision == "approved" for a in cr.approvals
            )
            assert_execution_allowed(
                cr.status,
                approvals_count=len(cr.approvals),
                has_specialist=has_specialist,
                has_client=has_client,
                cr_id=cr_id,
            )

            updated_job = _apply_job_update(job, cr)
            executed_cr = cr.model_copy(
                update={"status": ChangeStatus.EXECUTED, "updated_at": utc_now_iso()}
            )
            txn.set(job_ref, updated_job.model_dump(mode="json"))
            txn.set(cr_ref, executed_cr.model_dump(mode="json"))

            aud_job = AuditEvent(
                event_id=_new_id("AUD"),
                type="job_updated",
                actor=actor,
                before={
                    "wardrobe_count": job.wardrobe_count,
                    "price_inr": job.price_inr,
                    "deadline": job.deadline,
                },
                after={
                    "wardrobe_count": updated_job.wardrobe_count,
                    "price_inr": updated_job.price_inr,
                    "deadline": updated_job.deadline,
                },
                cr_id=cr_id,
                job_id=job.job_id,
                details={"idempotency_key": executed_cr.idempotency_key},
            )
            aud_exec = AuditEvent(
                event_id=_new_id("AUD"),
                type="executed",
                actor=actor,
                before={"status": cr.status.value},
                after={"status": executed_cr.status.value},
                cr_id=cr_id,
                job_id=job.job_id,
                details={"idempotency_key": executed_cr.idempotency_key},
            )
            txn.set(
                self._client.collection("audit_events").document(aud_job.event_id),
                aud_job.model_dump(mode="json"),
            )
            txn.set(
                self._client.collection("audit_events").document(aud_exec.event_id),
                aud_exec.model_dump(mode="json"),
            )
            return executed_cr, updated_job

        try:
            return _txn(transaction)
        except IllegalTransitionError as exc:
            cr = self.get_change_request(cr_id)
            self.record_blocked_write(
                actor=actor,
                reason=exc.message,
                before={"status": exc.current_status},
                after={"status": ChangeStatus.EXECUTED.value},
                cr_id=cr_id,
                job_id=cr.job_id if cr else None,
            )
            raise


def build_store(settings: Settings) -> AccordStore:
    if settings.data_backend == "firestore":
        return FirestoreStore(settings)
    return MemoryStore()
