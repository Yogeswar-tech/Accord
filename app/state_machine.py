from __future__ import annotations

from typing import Dict, Set

from app.models import ChangeStatus

LEGAL_TRANSITIONS: Dict[ChangeStatus, Set[ChangeStatus]] = {
    ChangeStatus.DRAFT: {ChangeStatus.PENDING_SPECIALIST},
    ChangeStatus.PENDING_SPECIALIST: {
        ChangeStatus.PENDING_CLIENT,
        ChangeStatus.REJECTED,
    },
    ChangeStatus.PENDING_CLIENT: {
        ChangeStatus.APPROVED,
        ChangeStatus.REJECTED,
    },
    ChangeStatus.APPROVED: {ChangeStatus.EXECUTED},
    ChangeStatus.EXECUTED: set(),
    ChangeStatus.REJECTED: set(),
}

PENDING_STATES: Set[ChangeStatus] = {
    ChangeStatus.PENDING_SPECIALIST,
    ChangeStatus.PENDING_CLIENT,
}


class IllegalTransitionError(Exception):
    """Raised when a state transition or write violates the workflow state machine."""

    def __init__(
        self,
        message: str,
        *,
        current_status: ChangeStatus | str,
        target_status: ChangeStatus | str,
        cr_id: str = "",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.current_status = (
            current_status.value
            if isinstance(current_status, ChangeStatus)
            else str(current_status)
        )
        self.target_status = (
            target_status.value
            if isinstance(target_status, ChangeStatus)
            else str(target_status)
        )
        self.cr_id = cr_id


def validate_transition(
    current: ChangeStatus,
    target: ChangeStatus,
    *,
    cr_id: str = "",
) -> ChangeStatus:
    """Enforce legal state transitions in one place."""
    allowed = LEGAL_TRANSITIONS.get(current, set())
    if target not in allowed:
        raise IllegalTransitionError(
            f"Illegal transition from '{current.value}' to '{target.value}' for {cr_id or 'change_request'}.",
            current_status=current,
            target_status=target,
            cr_id=cr_id,
        )
    return target


def assert_draft_revisable(current: ChangeStatus, *, cr_id: str = "") -> None:
    """Draft revisions are only permitted while status is 'draft'."""
    if current != ChangeStatus.DRAFT:
        raise IllegalTransitionError(
            f"Cannot revise change request {cr_id or ''} in status '{current.value}'; only 'draft' can be revised.",
            current_status=current,
            target_status="revise_draft",
            cr_id=cr_id,
        )


def assert_execution_allowed(
    current: ChangeStatus,
    *,
    approvals_count: int = 0,
    has_specialist: bool = False,
    has_client: bool = False,
    cr_id: str = "",
) -> None:
    """Re-verify inside the execution transaction that status is 'approved' and both approvals exist."""
    if current != ChangeStatus.APPROVED or not (has_specialist and has_client) or approvals_count < 2:
        raise IllegalTransitionError(
            f"Execution blocked for {cr_id or 'change_request'}: requires status='approved' with both specialist and client approvals (got status='{current.value}').",
            current_status=current,
            target_status=ChangeStatus.EXECUTED,
            cr_id=cr_id,
        )
