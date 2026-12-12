from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from google.genai import types

from app.models import utc_now_iso
from app.rules import check_agreement_clauses, estimate_change_options
from app.state_machine import IllegalTransitionError
from app.store import AccordStore

logger = logging.getLogger("accord.tools")


def get_tool_declarations() -> List[types.FunctionDeclaration]:
    """Read + Draft/RequestReview tools ONLY. No approval or execution tool exists."""
    return [
        types.FunctionDeclaration(
            name="get_job",
            description="Read job details, current scope, deadline, price, rate card, and crew calendar.",
            behavior=types.Behavior.BLOCKING,
            parameters={
                "type": "object",
                "properties": {
                    "job_id": {"type": "string", "description": "Job ID, e.g. JOB-101"},
                },
                "required": ["job_id"],
            },
        ),
        types.FunctionDeclaration(
            name="check_agreement",
            description="Check the job's agreement clauses against a proposed change description.",
            behavior=types.Behavior.BLOCKING,
            parameters={
                "type": "object",
                "properties": {
                    "job_id": {"type": "string"},
                    "change_description": {"type": "string"},
                },
                "required": ["job_id", "change_description"],
            },
        ),
        types.FunctionDeclaration(
            name="estimate_options",
            description="Deterministically estimate price and deadline options for requested items.",
            behavior=types.Behavior.BLOCKING,
            parameters={
                "type": "object",
                "properties": {
                    "job_id": {"type": "string"},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "quantity": {"type": "integer"},
                            },
                            "required": ["name", "quantity"],
                        },
                    },
                    "requested_deadline": {"type": "string"},
                },
                "required": ["job_id", "items", "requested_deadline"],
            },
        ),
        types.FunctionDeclaration(
            name="create_or_revise_draft",
            description="Create a new draft change request or revise the active draft when the user corrects details.",
            behavior=types.Behavior.BLOCKING,
            parameters={
                "type": "object",
                "properties": {
                    "job_id": {"type": "string"},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "quantity": {"type": "integer"},
                            },
                            "required": ["name", "quantity"],
                        },
                    },
                    "requested_deadline": {"type": "string"},
                    "source_utterance": {"type": "string"},
                },
                "required": ["job_id", "items", "requested_deadline", "source_utterance"],
            },
        ),
        types.FunctionDeclaration(
            name="select_option_and_request_review",
            description="Select Option A or Option B on a draft change request and move it to pending_specialist review.",
            behavior=types.Behavior.BLOCKING,
            parameters={
                "type": "object",
                "properties": {
                    "cr_id": {"type": "string"},
                    "option_id": {"type": "string", "description": "A or B"},
                },
                "required": ["cr_id", "option_id"],
            },
        ),
        types.FunctionDeclaration(
            name="get_change_status",
            description="Read the current status, versions, selected option, and approvals of a change request.",
            behavior=types.Behavior.BLOCKING,
            parameters={
                "type": "object",
                "properties": {
                    "cr_id": {"type": "string"},
                },
                "required": ["cr_id"],
            },
        ),
    ]


class ToolDispatcher:
    """Executes Gemini function calls strictly through deterministic Python store/rules."""

    def __init__(self, store: AccordStore, actor: str = "worker") -> None:
        self.store = store
        self.actor = actor
        self.last_cr_id: Optional[str] = None

    def execute(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        ts = utc_now_iso()
        self.store.increment_tool_calls(1)
        logger.info("timestamp=%s tool_call=%s args=%s", ts, name, args)

        try:
            if name == "get_job":
                job_id = str(args.get("job_id") or "JOB-101")
                job = self.store.get_job(job_id)
                if not job:
                    return {"ok": False, "error": f"Job {job_id} not found."}
                return {"ok": True, "job": job.model_dump(mode="json")}

            if name == "check_agreement":
                job_id = str(args.get("job_id") or "JOB-101")
                desc = str(args.get("change_description") or "")
                agr = self.store.get_agreement(job_id)
                if not agr:
                    return {"ok": False, "error": f"Agreement for {job_id} not found."}
                return {"ok": True, **check_agreement_clauses(agr, desc)}

            if name == "estimate_options":
                job_id = str(args.get("job_id") or "JOB-101")
                items = list(args.get("items") or [])
                requested_deadline = str(args.get("requested_deadline") or "15th")
                job = self.store.get_job(job_id)
                if not job:
                    return {"ok": False, "error": f"Job {job_id} not found."}
                options = estimate_change_options(job, items, requested_deadline)
                return {
                    "ok": True,
                    "job_id": job_id,
                    "options": [o.model_dump(mode="json") for o in options],
                }

            if name == "create_or_revise_draft":
                job_id = str(args.get("job_id") or "JOB-101")
                items = list(args.get("items") or [])
                requested_deadline = str(args.get("requested_deadline") or "15th")
                source_utterance = str(args.get("source_utterance") or "")
                cr = self.store.create_or_revise_draft(
                    job_id=job_id,
                    items=items,
                    requested_deadline=requested_deadline,
                    source_utterance=source_utterance,
                    actor=self.actor,
                )
                self.last_cr_id = cr.cr_id
                return {
                    "ok": True,
                    "cr_id": cr.cr_id,
                    "version": len(cr.versions),
                    "status": cr.status.value,
                    "options": [o.model_dump(mode="json") for o in cr.options],
                    "agreement_check": cr.agreement_check,
                }

            if name == "select_option_and_request_review":
                cr_id = str(args.get("cr_id") or self.last_cr_id or "")
                option_id = str(args.get("option_id") or "")
                cr = self.store.select_option_and_request_review(
                    cr_id=cr_id,
                    option_id=option_id,
                    actor=self.actor,
                )
                self.last_cr_id = cr.cr_id
                return {
                    "ok": True,
                    "cr_id": cr.cr_id,
                    "status": cr.status.value,
                    "selected_option": cr.selected_option.model_dump(mode="json")
                    if cr.selected_option
                    else None,
                }

            if name == "get_change_status":
                cr_id = str(args.get("cr_id") or self.last_cr_id or "")
                cr = self.store.get_change_request(cr_id)
                if not cr:
                    return {"ok": False, "error": f"ChangeRequest {cr_id} not found."}
                return {"ok": True, "change_request": cr.model_dump(mode="json")}

            # Any unknown/disallowed write tool attempt is blocked and audited
            self.store.record_blocked_write(
                actor=self.actor,
                reason=f"Tool '{name}' is not permitted; only read and draft/review-request tools exist.",
                after={"attempted_tool": name, "args": args},
                cr_id=self.last_cr_id,
            )
            return {
                "ok": False,
                "error": f"Tool '{name}' is blocked. Approval and execution require specialist and client review.",
            }
        except (IllegalTransitionError, KeyError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}
