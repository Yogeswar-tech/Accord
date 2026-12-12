from __future__ import annotations

from app.rules import check_agreement_clauses, estimate_change_options
from app.store import MemoryStore
from app.tools import ToolDispatcher, get_tool_declarations


def test_t1_t2_get_job_and_missing_job():
    store = MemoryStore()
    store.seed_if_empty()
    dispatcher = ToolDispatcher(store=store)

    ok_res = dispatcher.execute("get_job", {"job_id": "JOB-101"})
    assert ok_res["ok"] is True
    assert ok_res["job"]["client"] == "Priya Mehta"
    assert ok_res["job"]["price_inr"] == 240000
    assert ok_res["job"]["deadline"] == "20th"

    miss_res = dispatcher.execute("get_job", {"job_id": "JOB-999"})
    assert miss_res["ok"] is False
    assert "not found" in miss_res["error"].lower()


def test_t3_and_t4_agreement_clauses_and_no_false_positive():
    store = MemoryStore()
    store.seed_if_empty()
    agr = store.get_agreement("JOB-101")
    assert agr is not None
    assert len(agr.clauses) == 6

    res_w = check_agreement_clauses(agr, "two extra wardrobes")
    assert res_w["overall_category"] == "excluded"
    assert "4.2" in [c["clause_id"] for c in res_w["matching_clauses"]]

    # T-4: unrelated change should return clarify / empty, NOT clause 4.2
    res_paint = check_agreement_clauses(agr, "repaint the kitchen")
    assert res_paint["overall_category"] == "clarify"
    assert "4.2" not in [c["clause_id"] for c in res_paint["matching_clauses"]]
    assert res_paint["matching_clauses"] == []


def test_t5_t6_t7_deterministic_option_a_b_and_scaling():
    store = MemoryStore()
    store.seed_if_empty()
    job = store.get_job("JOB-101")
    assert job is not None

    first = estimate_change_options(
        job, items=[{"name": "wardrobe", "quantity": 2}], requested_deadline="15th"
    )
    for _ in range(10):
        again = estimate_change_options(
            job, items=[{"name": "wardrobe", "quantity": 2}], requested_deadline="15th"
        )
        assert [o.model_dump() for o in again] == [o.model_dump() for o in first]

    opt_a, opt_b = first[0], first[1]
    assert opt_a.deadline == "15th"
    assert opt_a.crew_type == "overtime crew"
    assert opt_a.extra_cost_inr == 62000
    assert opt_a.new_total_inr == 302000
    assert opt_a.needs_specialist_feasibility is True

    assert opt_b.deadline == "18th"
    assert opt_b.crew_type == "normal crew"
    assert opt_b.extra_cost_inr == 48000
    assert opt_b.new_total_inr == 288000
    assert opt_b.needs_specialist_feasibility is False

    # T-7: 3 wardrobes scaling off rate card (24000/unit, +7000/unit overtime)
    three = estimate_change_options(
        job, items=[{"name": "wardrobe", "quantity": 3}], requested_deadline="15th"
    )
    assert three[0].extra_cost_inr == 93000
    assert three[0].labour_days == 4.5
    assert three[1].extra_cost_inr == 72000


def test_t8_t9_t10_and_g1_1_tool_constraints():
    decls = get_tool_declarations()
    names = {d.name for d in decls}
    assert names == {
        "get_job",
        "check_agreement",
        "estimate_options",
        "create_or_revise_draft",
        "select_option_and_request_review",
        "get_change_status",
    }

    store = MemoryStore()
    store.seed_if_empty()
    dispatcher = ToolDispatcher(store=store, actor="worker")

    d1 = dispatcher.execute(
        "create_or_revise_draft",
        {
            "job_id": "JOB-101",
            "items": [{"name": "wardrobe", "quantity": 3}],
            "requested_deadline": "15th",
            "source_utterance": "3 wardrobes",
        },
    )
    d2 = dispatcher.execute(
        "create_or_revise_draft",
        {
            "job_id": "JOB-101",
            "items": [{"name": "wardrobe", "quantity": 2}],
            "requested_deadline": "15th",
            "source_utterance": "2 wardrobes",
        },
    )
    assert d1["cr_id"] == d2["cr_id"]
    assert d2["version"] == 2

    sel = dispatcher.execute(
        "select_option_and_request_review", {"cr_id": d2["cr_id"], "option_id": "A"}
    )
    assert sel["status"] == "pending_specialist"
    assert isinstance(sel["selected_option"], dict)
    assert sel["selected_option"]["extra_cost_inr"] == 62000

    st = dispatcher.execute("get_change_status", {"cr_id": d2["cr_id"]})
    assert st["change_request"]["status"] == "pending_specialist"
    assert len(st["change_request"]["versions"]) == 2

    blocked = dispatcher.execute("execute_change", {"cr_id": d2["cr_id"]})
    assert blocked["ok"] is False
    assert store.get_metrics().blocked_writes == 1
