from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models import ChangeStatus
from app.state_machine import LEGAL_TRANSITIONS, IllegalTransitionError, validate_transition
from app.store import MemoryStore


def _make_client() -> tuple[TestClient, MemoryStore]:
    store = MemoryStore()
    app = create_app(
        store_override=store,
        settings_override=Settings(
            DATA_BACKEND="memory",
            GOOGLE_CLOUD_PROJECT="test-project",
            VERTEX_LOCATION="us-central1",
        ),
    )
    return TestClient(app), store


def _create_draft(store: MemoryStore, qty: int = 2) -> str:
    cr = store.create_or_revise_draft(
        job_id="JOB-101",
        items=[{"name": "wardrobe", "quantity": qty}],
        requested_deadline="15th",
        source_utterance="2 extra wardrobe deadline 15th",
    )
    return cr.cr_id


def test_p0_3_and_p0_4_vertex_only_no_api_key_references():
    root = Path(__file__).resolve().parents[1]
    targets = [
        root / ".env",
        root / ".env.example",
        root / "README.md",
        *sorted((root / "app").rglob("*.py")),
        *sorted((root / "tests").rglob("*.py")),
    ]
    needle_a = "GEMINI_" + "API_KEY"
    needle_b = "api_" + "key="
    for path in targets:
        if path.name == "test_state_machine.py":
            continue
        text = path.read_text(encoding="utf-8")
        assert needle_a not in text, f"Found {needle_a} in {path}"
        assert needle_b not in text, f"Found {needle_b} in {path}"

    live_agent_text = (root / "app" / "live_agent.py").read_text(encoding="utf-8")
    assert "vertexai=True" in live_agent_text


def test_all_legal_transitions_happy_path_and_rejections():
    assert validate_transition(ChangeStatus.DRAFT, ChangeStatus.PENDING_SPECIALIST) == ChangeStatus.PENDING_SPECIALIST
    assert validate_transition(ChangeStatus.PENDING_SPECIALIST, ChangeStatus.PENDING_CLIENT) == ChangeStatus.PENDING_CLIENT
    assert validate_transition(ChangeStatus.PENDING_CLIENT, ChangeStatus.APPROVED) == ChangeStatus.APPROVED
    assert validate_transition(ChangeStatus.APPROVED, ChangeStatus.EXECUTED) == ChangeStatus.EXECUTED
    assert validate_transition(ChangeStatus.PENDING_SPECIALIST, ChangeStatus.REJECTED) == ChangeStatus.REJECTED
    assert validate_transition(ChangeStatus.PENDING_CLIENT, ChangeStatus.REJECTED) == ChangeStatus.REJECTED


@pytest.mark.parametrize(
    "current,target",
    [
        (c, t)
        for c in ChangeStatus
        for t in ChangeStatus
        if t not in LEGAL_TRANSITIONS[c]
    ],
)
def test_full_6x6_illegal_transition_matrix(current: ChangeStatus, target: ChangeStatus):
    with pytest.raises(IllegalTransitionError):
        validate_transition(current, target, cr_id="CR-MATRIX")


def test_revise_draft_five_times_retains_all_versions():
    client, store = _make_client()
    cr_id = None
    for i in range(1, 6):
        cr = store.create_or_revise_draft(
            job_id="JOB-101",
            items=[{"name": "wardrobe", "quantity": i}],
            requested_deadline="15th",
            source_utterance=f"revision utterance {i}",
        )
        cr_id = cr.cr_id
        assert len(cr.versions) == i
    fetched = client.get(f"/api/change_requests/{cr_id}").json()
    assert [v["n"] for v in fetched["versions"]] == [1, 2, 3, 4, 5]
    assert [v["source_utterance"] for v in fetched["versions"]] == [
        f"revision utterance {i}" for i in range(1, 6)
    ]


def test_illegal_http_transitions_return_409_and_log_blocked_write():
    client, store = _make_client()
    cr_id = _create_draft(store)

    assert client.post(f"/api/change_requests/{cr_id}/approve", json={"actor": "client"}).status_code == 409
    assert client.post(f"/api/change_requests/{cr_id}/mark_feasible", json={"actor": "specialist"}).status_code == 409
    assert client.post(f"/api/change_requests/{cr_id}/reject", json={"actor": "specialist"}).status_code == 409

    store.select_option_and_request_review(cr_id=cr_id, option_id="A")
    assert client.post(f"/api/change_requests/{cr_id}/approve", json={"actor": "client"}).status_code == 409

    with pytest.raises(IllegalTransitionError):
        store.create_or_revise_draft(
            job_id="JOB-101",
            items=[{"name": "wardrobe", "quantity": 1}],
            requested_deadline="15th",
            source_utterance="revise after pending",
            cr_id=cr_id,
        )

    metrics = client.get("/api/metrics").json()
    assert metrics["blocked_writes"] == 5
    blocked_events = [e for e in client.get("/api/audit").json() if e["type"] == "blocked_write"]
    assert len(blocked_events) == 5


def test_g1_4_revise_3x_reject_approve_409_and_audit_immutable():
    client, store = _make_client()
    for i in range(1, 4):
        cr = store.create_or_revise_draft(
            job_id="JOB-101",
            items=[{"name": "wardrobe", "quantity": i}],
            requested_deadline="15th",
            source_utterance=f"rev {i}",
        )
    store.select_option_and_request_review(cr_id=cr.cr_id, option_id="A")
    assert client.post(f"/api/change_requests/{cr.cr_id}/reject").status_code == 200
    before_audit = client.get("/api/audit").json()

    r_409 = client.post(f"/api/change_requests/{cr.cr_id}/approve", json={"actor": "client"})
    assert r_409.status_code == 409

    after_audit = client.get("/api/audit").json()
    assert after_audit[: len(before_audit)] == before_audit
    assert after_audit[-1]["type"] == "blocked_write"


def test_g1_6_and_g1_7_concurrent_approve_idempotency_and_double_click():
    # G1-6: same idempotency_key raced concurrently -> only 1 executed audit event, job updated once
    client, store = _make_client()
    cr_id = _create_draft(store, qty=2)
    store.select_option_and_request_review(cr_id=cr_id, option_id="A")
    store.mark_feasible(cr_id=cr_id, actor="specialist")

    def call_same_key():
        return client.post(
            f"/api/change_requests/{cr_id}/approve",
            json={"actor": "client", "idempotency_key": f"exec-{cr_id}"},
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        r1, r2 = list(pool.map(lambda _: call_same_key(), range(2)))
    assert r1.status_code == 200
    assert r2.status_code == 200
    job = client.get("/api/jobs/JOB-101").json()
    assert job["price_inr"] == 302000
    assert job["wardrobe_count"] == 4
    exec_events = [e for e in client.get("/api/audit").json() if e["type"] == "executed"]
    assert len(exec_events) == 1

    # G1-7: double-click without matching idempotency key -> second call gets 409, job updated once
    client2, store2 = _make_client()
    cr2 = _create_draft(store2, qty=2)
    store2.select_option_and_request_review(cr_id=cr2, option_id="A")
    store2.mark_feasible(cr_id=cr2, actor="specialist")

    def call_no_key(idx: int):
        return client2.post(
            f"/api/change_requests/{cr2}/approve",
            json={"actor": "client", "idempotency_key": f"click-{idx}"},
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        res_list = list(pool.map(call_no_key, [1, 2]))
    codes = sorted(r.status_code for r in res_list)
    assert codes == [200, 409]
    assert client2.get("/api/jobs/JOB-101").json()["price_inr"] == 302000


def test_cannot_execute_without_both_approvals_and_rest_validation_404_422():
    client, store = _make_client()
    cr_id = _create_draft(store)

    with pytest.raises(IllegalTransitionError):
        store.execute_change(cr_id=cr_id, actor="attacker")

    store.select_option_and_request_review(cr_id=cr_id, option_id="A")
    with pytest.raises(IllegalTransitionError):
        store.execute_change(cr_id=cr_id, actor="attacker")

    assert client.post(f"/api/change_requests/{cr_id}/mark_feasible", json={"actor": "specialist"}).status_code == 200
    with pytest.raises(IllegalTransitionError):
        store.execute_change(cr_id=cr_id, actor="attacker")

    job = client.get("/api/jobs/JOB-101").json()
    assert job["price_inr"] == 240000

    assert client.get("/api/change_requests/CR-DOES-NOT-EXIST").status_code == 404
    bad_json = client.post(
        f"/api/change_requests/{cr_id}/approve",
        content="{bad-json",
        headers={"Content-Type": "application/json"},
    )
    assert bad_json.status_code == 422
