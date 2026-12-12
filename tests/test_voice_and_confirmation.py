from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, List

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.store import MemoryStore


class _FakeVoiceSession:
    """Simulates Gemini Live audio + transcription + tool calls + spoken confirmation."""

    def __init__(self) -> None:
        self._incoming: asyncio.Queue[Any] = asyncio.Queue()
        self.injected_confirmations: List[str] = []

    async def send_realtime_input(
        self,
        *,
        audio: Any = None,
        audio_stream_end: bool = False,
        activity_start: Any = None,
    ) -> None:
        if audio_stream_end:
            await self._incoming.put(
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        interrupted=False,
                        input_transcription=SimpleNamespace(
                            text="Madam ko do extra wardrobe chahiye 15th tak."
                        ),
                        output_transcription=SimpleNamespace(
                            text="Theek hai, 2 wardrobes 15th ke liye draft kar diya hai."
                        ),
                        model_turn=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    inline_data=SimpleNamespace(
                                        data=b"\x01\x00" * 160,
                                        mime_type="audio/pcm;rate=24000",
                                    ),
                                    text=None,
                                )
                            ]
                        ),
                        turn_complete=True,
                    ),
                    tool_call=None,
                )
            )
        elif activity_start is not None:
            await self._incoming.put(
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        interrupted=True,
                        input_transcription=None,
                        output_transcription=None,
                        model_turn=None,
                        turn_complete=False,
                    ),
                    tool_call=None,
                )
            )

    async def send_client_content(self, turns: Any, turn_complete: bool = True) -> None:
        text = turns.parts[0].text
        if "get_change_status" in text and "speak this confirmation" in text:
            self.injected_confirmations.append(text)
            await self._incoming.put(
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        interrupted=False,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(
                            text="Approved and updated. JOB-101 now includes 2 extra wardrobes, deadline 15th, new total 3 lakh 2 thousand rupees."
                        ),
                        model_turn=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    inline_data=SimpleNamespace(
                                        data=b"\x02\x00" * 80,
                                        mime_type="audio/pcm;rate=24000",
                                    ),
                                    text=None,
                                )
                            ]
                        ),
                        turn_complete=True,
                    ),
                    tool_call=None,
                )
            )
        else:
            await self._incoming.put(
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        interrupted=False,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(text="Typed turn received."),
                        model_turn=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    inline_data=SimpleNamespace(
                                        data=b"\x03\x00" * 80,
                                        mime_type="audio/pcm;rate=24000",
                                    ),
                                    text=None,
                                )
                            ]
                        ),
                        turn_complete=True,
                    ),
                    tool_call=None,
                )
            )

    async def send_tool_response(self, function_responses: List[Any]) -> None:
        pass

    async def receive(self):
        while True:
            msg = await self._incoming.get()
            yield msg


def test_vertex_settings_configured():
    s = Settings(
        DATA_BACKEND="memory",
        GOOGLE_CLOUD_PROJECT="accord-516916",
        VERTEX_LOCATION="us-central1",
    )
    assert s.use_vertex_ai is True
    assert s.has_gemini_auth is True


def test_static_pages_served():
    store = MemoryStore()
    app = create_app(
        store_override=store,
        settings_override=Settings(
            DATA_BACKEND="memory",
            GOOGLE_CLOUD_PROJECT="accord-516916",
            VERTEX_LOCATION="us-central1",
        ),
    )
    client = TestClient(app)
    r_root = client.get("/", follow_redirects=False)
    assert r_root.status_code in (302, 307)
    assert r_root.headers["location"].endswith("/static/index.html")
    for page in ("index.html", "text.html", "worker.html", "review.html", "dashboard.html"):
        r = client.get(f"/static/{page}")
        assert r.status_code == 200, page


def test_voice_ws_latency_barge_in_and_spoken_confirmation_on_approve():
    store = MemoryStore()
    app = create_app(
        store_override=store,
        settings_override=Settings(
            DATA_BACKEND="memory",
            GOOGLE_CLOUD_PROJECT="accord-516916",
            VERTEX_LOCATION="us-central1",
        ),
    )
    fake_session = _FakeVoiceSession()

    @asynccontextmanager
    async def fake_factory():
        yield fake_session

    app.state.live_session_factory = fake_factory
    client = TestClient(app)

    # Pre-create draft and move to pending_client so approval triggers confirmation into active voice session
    cr = store.create_or_revise_draft(
        job_id="JOB-101",
        items=[{"name": "wardrobe", "quantity": 2}],
        requested_deadline="15th",
        source_utterance="do extra wardrobe 15th tak",
    )
    store.select_option_and_request_review(cr_id=cr.cr_id, option_id="A")
    store.mark_feasible(cr_id=cr.cr_id, actor="specialist-anil")

    with client.websocket_connect("/ws/voice?actor=worker") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"

        # 1. Stream 16kHz PCM audio chunk + audio_end -> measures first_audio_ms
        pcm_b64 = base64.b64encode(b"\x01\x00" * 320).decode("ascii")
        ws.send_json({"type": "audio_chunk", "data_b64": pcm_b64, "mime_type": "audio/pcm;rate=16000"})
        ws.send_json({"type": "audio_end"})

        seen_types = []
        while True:
            ev = ws.receive_json()
            seen_types.append(ev["type"])
            if ev["type"] == "turn_complete":
                break
        assert "input_transcript" in seen_types
        assert "output_transcript" in seen_types
        assert "latency" in seen_types
        assert "audio_out" in seen_types

        # 2. Interrupt barge-in forwards interrupted event
        ws.send_json({"type": "interrupt"})
        ev_int = ws.receive_json()
        assert ev_int["type"] == "interrupted"

        # 3. Type-instead fallback works on same session
        ws.send_json({"type": "text_turn", "text": "status check"})
        while True:
            ev = ws.receive_json()
            if ev["type"] == "turn_complete":
                break

        # 4. Client approves via REST -> backend injects spoken confirmation into active voice session
        r_app = client.post(
            f"/api/change_requests/{cr.cr_id}/approve",
            json={"actor": "priya-mehta", "idempotency_key": f"exec-{cr.cr_id}"},
        )
        assert r_app.status_code == 200
        assert r_app.json()["worker_sessions_notified"] == 1
        assert len(fake_session.injected_confirmations) == 1
        assert (
            "Approved and updated. JOB-101 now includes 2 extra wardrobes, deadline 15th, new total 3 lakh 2 thousand rupees."
            in fake_session.injected_confirmations[0]
        )

        # Drain execution_confirmed event on worker websocket
        saw_exec_confirmed = False
        for _ in range(10):
            ev = ws.receive_json()
            if ev["type"] == "execution_confirmed":
                saw_exec_confirmed = True
                assert "3 lakh 2 thousand rupees" in ev["message"]
            if ev["type"] == "turn_complete":
                break
        assert saw_exec_confirmed is True

    metrics = client.get("/api/metrics").json()
    assert len(metrics["first_audio_ms"]) >= 2
