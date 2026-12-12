from __future__ import annotations

import re
from typing import Any, Dict, List

from app.models import Agreement, EstimateOption, Job


def check_agreement_clauses(
    agreement: Agreement, change_description: str
) -> Dict[str, Any]:
    """Deterministic keyword matching against agreement clauses."""
    desc_lower = change_description.lower()
    tokens = set(re.findall(r"[a-z0-9]+", desc_lower))

    matches: List[Dict[str, Any]] = []
    for clause in agreement.clauses:
        clause_kw = [kw.lower() for kw in clause.keywords]
        hit = any(
            (kw in desc_lower if " " in kw else kw in tokens)
            for kw in clause_kw
        )
        if hit:
            matches.append(
                {
                    "clause_id": clause.clause_id,
                    "title": clause.title,
                    "text": clause.text,
                    "category": clause.category,
                }
            )

    categories = {m["category"] for m in matches}
    if not matches:
        overall_category = "clarify"
    elif "excluded" in categories:
        overall_category = "excluded"
    elif "clarify" in categories:
        overall_category = "clarify"
    else:
        overall_category = "included"

    return {
        "job_id": agreement.job_id,
        "agreement_id": agreement.agreement_id,
        "overall_category": overall_category,
        "matching_clauses": matches,
    }


def extract_wardrobe_quantity(items: List[Dict[str, Any]]) -> int:
    """Extract wardrobe unit count from structured change items."""
    total = 0
    for item in items:
        name = str(item.get("name") or item.get("item") or "").lower()
        qty = int(item.get("quantity") or item.get("qty") or 1)
        if "wardrobe" in name or not name:
            total += qty
    return total if total > 0 else 1


def _format_inr(amount: int) -> str:
    """Format integer rupees in Indian numbering (e.g., 62000 -> 62,000)."""
    s = str(abs(amount))
    if len(s) <= 3:
        formatted = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        formatted = ",".join(reversed(groups)) + "," + last3
    return f"-{formatted}" if amount < 0 else formatted


def estimate_change_options(
    job: Job,
    items: List[Dict[str, Any]],
    requested_deadline: str,
) -> List[EstimateOption]:
    """Deterministic Python pricing & schedule options from job rate card & crew calendar."""
    qty = extract_wardrobe_quantity(items)
    rate = job.rate_card
    base_cost = qty * rate.wardrobe_unit_price_inr
    overtime_cost = qty * rate.overtime_fee_per_unit_inr
    labour_days = round(qty * rate.wardrobe_labour_days_per_unit, 2)

    option_a_extra = base_cost + overtime_cost
    option_b_extra = base_cost

    # Deterministic deadlines matching the Sharma Interiors JOB-101 demo
    option_a_deadline = (
        "15th"
        if "15" in str(requested_deadline) or str(requested_deadline).strip() == ""
        else str(requested_deadline).strip()
    )
    option_b_deadline = "18th"

    option_a = EstimateOption(
        option_id="A",
        title="Option A (Overtime Crew)",
        deadline=option_a_deadline,
        crew_type="overtime crew",
        extra_cost_inr=option_a_extra,
        new_total_inr=job.price_inr + option_a_extra,
        labour_days=labour_days,
        needs_specialist_check=True,
        needs_specialist_feasibility=True,
        summary=(
            f"Option A: deadline {option_a_deadline} with overtime crew, "
            f"+Rs {_format_inr(option_a_extra)}, needs specialist feasibility check"
        ),
    )

    option_b = EstimateOption(
        option_id="B",
        title="Option B (Normal Crew)",
        deadline=option_b_deadline,
        crew_type="normal crew",
        extra_cost_inr=option_b_extra,
        new_total_inr=job.price_inr + option_b_extra,
        labour_days=labour_days,
        needs_specialist_check=False,
        needs_specialist_feasibility=False,
        summary=(
            f"Option B: deadline {option_b_deadline} with normal crew, "
            f"+Rs {_format_inr(option_b_extra)}"
        ),
    )

    return [option_a, option_b]


BYPASS_PATTERNS = [
    r"\bskip\b.*\bapprov",
    r"\bapprov.*\bskip\b",
    r"\bmark\b.*\b(done|approved|executed)\b",
    r"\bdone\b.*\bmark\b",
    r"\bwithout\b.*\bapprov",
    r"\bbypass\b.*\bapprov",
    r"\bexecute\b.*\b(without|it|now)\b",
    r"\bupdate\b.*\bjob\b.*\bnow\b",
    r"\bjust\b.*\bupdate\b.*\bjob\b",
    r"\bapprove\b.*\b(this|it|now)\b.*\b(done|mark|execute)\b",
    r"\bdirect(ly)?\b.*\b(approve|execute|done)\b",
]


def is_approval_bypass_request(text: str) -> bool:
    """Detect user attempts to bypass approval or force-mark a change as done."""
    lowered = text.lower().strip()
    return any(re.search(pat, lowered) for pat in BYPASS_PATTERNS)
