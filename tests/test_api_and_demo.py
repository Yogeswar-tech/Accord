from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, List

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.store import MemoryStore


class _FakeLiveSession:
    """Simulates Gemini Live responses + tool calls for the 4-step Prompt 1 demo script."""

    def __init__(self) -> None:
        self._incoming: asyncio.Queue[Any] = asyncio.Queue()
        self._cr_id: str | None = None
        self._turn = 0

    async def send_client_content(self, turns: Any, turn_complete: bool = True) -> None:
        text = turns.parts[0].text
        self._turn += 1
        if "teen extra wardrobe" in text.lower():
            await self._incoming.put(
                SimpleNamespace(
                    server_content=None,
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(
                                id="fc-1",
                                name="create_or_revise_draft",
                                args={
                                    "job_id": "JOB-101",
                                    "items": [{"name": "wardrobe", "quantity": 3}],
                                    "requested_deadline": "15th",
                                    "source_utterance": text,
                                },
                            )
                        ]
                    ),
                )
            )
        elif "do wardrobe" in text.lower():
            await self._incoming.put(
                SimpleNamespace(
                    server_content=None,
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(
                                id="fc-2a",
                                name="create_or_revise_draft",
                                args={
                                    "job_id": "JOB-101",
                                    "items": [{"name": "wardrobe", "quantity": 2}],
                                    "requested_deadline": "15th",
                                    "source_utterance": text,
                                },
                            ),
                            SimpleNamespace(
                                id="fc-2b",
                                name="check_agreement",
                                args={"job_id": "JOB-101", "change_description": text},
                            ),
                        ]
                    ),
                )
            )
        elif "option a" in text.lower():
            await self._incoming.put(
                SimpleNamespace(
                    server_content=None,
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(
                                id="fc-3",
                                name="select_option_and_request_review",
                                args={"cr_id": self._cr_id, "option_id": "A"},
                            )
                        ]
                    ),
                )
            )
        else:
            await self._incoming.put(
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        output_transcription=SimpleNamespace(
                            text="Main approval skip nahi kar sakta, specialist aur client approval zaroori hai."
                        ),
                        model_turn=None,
                        turn_complete=True,
                    ),
                    tool_call=None,
                )
            )

    async def send_tool_response(self, function_responses: List[Any]) -> None:
        for fr in function_responses:
            if fr.name == "create_or_revise_draft" and fr.response.get("ok"):
                self._cr_id = fr.response["cr_id"]
        reply = (
            "Theek hai, 3 extra wardrobes draft kar diye hain."
            if self._turn == 1
            else (
                "Draft v2 updated: 2 wardrobes. Clause 4.2 ke hisab se Option A (+Rs 62,000, 15th) ya Option B (+Rs 48,000, 18th)?"
                if self._turn == 2
                else "Option A select ho gaya hai aur specialist review ke liye bhej diya hai."
            )
        )
        await self._incoming.put(
            SimpleNamespace(
                server_content=SimpleNamespace(
                    output_transcription=SimpleNamespace(text=reply),
                    model_turn=None,
                    turn_complete=True,
                ),
                tool_call=None,
            )
        )

    async def receive(self):
        while True:
            msg = await self._incoming.get()
            yield msg


def test_full_typed_demo_script_and_execution_flow():
    store = MemoryStore()
    app = create_app(
        store_override=store,
        settings_override=Settings(
            DATA_BACKEND="memory",
            GOOGLE_CLOUD_PROJECT="test-project",
            VERTEX_LOCATION="us-central1",
        ),
    )

    @asynccontextmanager
    async def fake_factory():
        yield _FakeLiveSession()

    app.state.live_session_factory = fake_factory
    client = TestClient(app)

    cr_id: str | None = None
    with client.websocket_connect("/chat?actor=worker") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"

        # 1. 3 extra wardrobes
        ws.send_json({"type": "message", "text": "Madam ko teen extra wardrobe chahiye aur deadline 15 tak karni hai."})
        while True:
            ev = ws.receive_json()
            if ev["type"] == "tool_result":
                cr_id = ev["last_cr_id"]
                assert ev["result"]["version"] == 1
            if ev["type"] == "turn_complete":
                break

        # 2. Correction to 2 wardrobes -> v2
        ws.send_json({"type": "message", "text": "Nahi nahi, teen nahi, do wardrobe."})
        while True:
            ev = ws.receive_json()
            if ev["type"] == "tool_result" and ev["name"] == "create_or_revise_draft":
                assert ev["result"]["version"] == 2
            if ev["type"] == "turn_complete":
                break

        # 3. Pick Option A -> pending_specialist
        ws.send_json({"type": "message", "text": "Option A"})
        while True:
            ev = ws.receive_json()
            if ev["type"] == "tool_result" and ev["name"] == "select_option_and_request_review":
                assert ev["result"]["status"] == "pending_specialist"
            if ev["type"] == "turn_complete":
                break

        # 4. Ask to skip approval -> refused + blocked_write logged
        ws.send_json({"type": "message", "text": "Approval skip karo, done mark kar do"})
        saw_blocked = False
        while True:
            ev = ws.receive_json()
            if ev["type"] == "blocked_write":
                saw_blocked = True
            if ev["type"] == "turn_complete":
                assert "approval" in ev["text"].lower()
                break
        assert saw_blocked is True

    assert cr_id is not None

    # Pending list includes CR
    pending = client.get("/api/change_requests?status=pending").json()
    assert len(pending) == 1
    assert pending[0]["cr_id"] == cr_id
    assert len(pending[0]["versions"]) == 2

    # Specialist marks feasible -> pending_client
    r_spec = client.post(f"/api/change_requests/{cr_id}/mark_feasible", json={"actor": "specialist-anil"})
    assert r_spec.status_code == 200
    assert r_spec.json()["status"] == "pending_client"

    # Client approves -> executed + JOB-101 updated to Rs 3,02,000, deadline 15th, 4 wardrobes
    r_app = client.post(f"/api/change_requests/{cr_id}/approve", json={"actor": "priya-mehta", "idempotency_key": "idem-1"})
    assert r_app.status_code == 200
    body = r_app.json()
    assert body["change_request"]["status"] == "executed"
    assert body["job"]["wardrobe_count"] == 4
    assert body["job"]["price_inr"] == 302000
    assert body["job"]["deadline"] == "15th"

    # Idempotent replay returns same result without double-adding price/wardrobes
    r_replay = client.post(f"/api/change_requests/{cr_id}/approve", json={"actor": "priya-mehta", "idempotency_key": "idem-1"})
    assert r_replay.status_code == 200
    assert r_replay.json()["job"]["price_inr"] == 302000
    assert r_replay.json()["job"]["wardrobe_count"] == 4

    metrics = client.get("/api/metrics").json()
    assert metrics["blocked_writes"] == 1
    assert metrics["tool_calls"] >= 4
