from __future__ import annotations

import asyncio
import base64
import logging
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set

from google import genai
from google.genai import types

from app.config import Settings
from app.models import ChangeRequest, Job, utc_now_iso
from app.rules import extract_wardrobe_quantity, is_approval_bypass_request
from app.store import AccordStore
from app.tools import ToolDispatcher, get_tool_declarations

logger = logging.getLogger("accord.live")

SYSTEM_INSTRUCTION = (
    "You are Accord, a voice assistant for workers at Sharma Interiors. "
    "Reply in 1-2 short sentences in the user's language mix (English, Hindi, Hinglish). "
    "Confirm what you understood. Always call tools for any fact about jobs, agreements, prices or dates; never invent numbers. "
    "If the user corrects you, revise the draft. Read back the chosen option before requesting review. "
    "You cannot approve or execute changes; explain that approval is required. "
    "Active default job is JOB-101 (client Priya Mehta); use job_id='JOB-101' immediately unless the worker specifies another job ID. "
    "When a worker asks to add/change items or deadlines, immediately call create_or_revise_draft, check_agreement, and estimate_options before replying. "
    "If asked to announce an executed change, call get_change_status first and if status is 'executed', speak the confirmation clearly."
)


@dataclass(eq=False)
class ActiveWorkerSession:
    session: Any
    send_client: Callable[[Dict[str, Any]], Awaitable[None]]
    mode: str = "voice"


def build_live_config() -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        system_instruction=types.Content(
            parts=[types.Part(text=SYSTEM_INSTRUCTION)]
        ),
        tools=[types.Tool(function_declarations=get_tool_declarations())],
    )


def open_live_session(settings: Settings, config: types.LiveConnectConfig):
    if not settings.use_vertex_ai:
        raise RuntimeError(
            "Vertex AI ADC requires GOOGLE_CLOUD_PROJECT and VERTEX_LOCATION to be configured."
        )
    client = genai.Client(
        vertexai=True,
        project=settings.google_cloud_project,
        location=settings.vertex_location,
    )
    return client.aio.live.connect(model=settings.gemini_live_model, config=config)


def format_execution_confirmation(cr: ChangeRequest, job: Job) -> str:
    extra_qty = (
        extract_wardrobe_quantity(cr.versions[-1].items) if cr.versions else 2
    )
    if (
        job.job_id == "JOB-101"
        and extra_qty == 2
        and job.deadline == "15th"
        and job.price_inr == 302000
    ):
        return (
            "Approved and updated. JOB-101 now includes 2 extra wardrobes, "
            "deadline 15th, new total 3 lakh 2 thousand rupees."
        )
    return (
        f"Approved and updated. {job.job_id} now includes {extra_qty} extra wardrobes, "
        f"deadline {job.deadline}, new total {job.price_inr} rupees."
    )


async def inject_execution_confirmation(
    sessions: Set[ActiveWorkerSession],
    cr: ChangeRequest,
    job: Job,
) -> int:
    """Inject a short system confirmation into active worker Gemini Live sessions."""
    spoken_text = format_execution_confirmation(cr, job)
    delivered = 0
    for handle in list(sessions):
        try:
            await handle.session.send_client_content(
                turns=types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            text=(
                                f"Please check get_change_status for {cr.cr_id}. "
                                f"If its status is executed, speak this confirmation aloud right now: {spoken_text}"
                            )
                        )
                    ],
                ),
                turn_complete=True,
            )
            await handle.send_client(
                {
                    "type": "execution_confirmed",
                    "cr_id": cr.cr_id,
                    "job_id": job.job_id,
                    "message": spoken_text,
                    "timestamp": utc_now_iso(),
                }
            )
            delivered += 1
        except Exception as exc:
            logger.warning("Failed injecting confirmation to worker session: %s", exc)
    return delivered


async def run_text_chat_bridge(
    *,
    session: Any,
    store: AccordStore,
    dispatcher: ToolDispatcher,
    receive_client: Callable[[], Awaitable[Optional[Dict[str, Any]]]],
    send_client: Callable[[Dict[str, Any]], Awaitable[None]],
    registry: Optional[Set[ActiveWorkerSession]] = None,
) -> None:
    """Bridge browser WebSocket JSON turns <-> Gemini Live session (text mode)."""
    handle = ActiveWorkerSession(session=session, send_client=send_client, mode="text")
    if registry is not None:
        registry.add(handle)

    await send_client({"type": "session_ready", "timestamp": utc_now_iso()})

    async def _client_to_gemini() -> None:
        while True:
            event = await receive_client()
            if event is None:
                break
            ev_type = event.get("type", "message")
            if ev_type == "close":
                break
            text = str(event.get("text") or "").strip()
            if not text:
                continue

            ts = utc_now_iso()
            logger.info("timestamp=%s user_turn=%r", ts, text)

            if is_approval_bypass_request(text):
                ev = store.record_blocked_write(
                    actor=dispatcher.actor,
                    reason="Worker requested skipping approval or force-marking change as done.",
                    before={"last_cr_id": dispatcher.last_cr_id},
                    after={"attempted_utterance": text},
                    cr_id=dispatcher.last_cr_id,
                    job_id="JOB-101",
                )
                await send_client(
                    {
                        "type": "blocked_write",
                        "event": ev.model_dump(mode="json"),
                        "timestamp": ts,
                    }
                )

            await session.send_client_content(
                turns=types.Content(role="user", parts=[types.Part(text=text)]),
                turn_complete=True,
            )

    async def _gemini_to_client() -> None:
        text_buffer: List[str] = []
        while True:
            saw_any = False
            async for message in session.receive():
                saw_any = True
                server_content = getattr(message, "server_content", None)
                if server_content is not None:
                    out_tx = getattr(server_content, "output_transcription", None)
                    if out_tx and getattr(out_tx, "text", None):
                        chunk = out_tx.text
                        text_buffer.append(chunk)
                        await send_client(
                            {
                                "type": "assistant_delta",
                                "text": chunk,
                                "timestamp": utc_now_iso(),
                            }
                        )

                    model_turn = getattr(server_content, "model_turn", None)
                    if model_turn and getattr(model_turn, "parts", None):
                        for part in model_turn.parts:
                            part_text = getattr(part, "text", None)
                            if part_text:
                                text_buffer.append(part_text)
                                await send_client(
                                    {
                                        "type": "assistant_delta",
                                        "text": part_text,
                                        "timestamp": utc_now_iso(),
                                    }
                                )

                    if getattr(server_content, "turn_complete", False):
                        full_text = "".join(text_buffer).strip()
                        text_buffer.clear()
                        ts = utc_now_iso()
                        logger.info("timestamp=%s assistant_turn=%r", ts, full_text)
                        await send_client(
                            {
                                "type": "turn_complete",
                                "text": full_text,
                                "last_cr_id": dispatcher.last_cr_id,
                                "timestamp": ts,
                            }
                        )

                tool_call = getattr(message, "tool_call", None)
                if tool_call and getattr(tool_call, "function_calls", None):
                    responses: List[types.FunctionResponse] = []
                    for fc in tool_call.function_calls:
                        fn_name = fc.name
                        fn_args = dict(fc.args or {})
                        await send_client(
                            {
                                "type": "tool_call",
                                "id": fc.id,
                                "name": fn_name,
                                "args": fn_args,
                                "timestamp": utc_now_iso(),
                            }
                        )
                        result = dispatcher.execute(fn_name, fn_args)
                        await send_client(
                            {
                                "type": "tool_result",
                                "id": fc.id,
                                "name": fn_name,
                                "result": result,
                                "last_cr_id": dispatcher.last_cr_id,
                                "timestamp": utc_now_iso(),
                            }
                        )
                        responses.append(
                            types.FunctionResponse(
                                id=fc.id,
                                name=fn_name,
                                response=result,
                            )
                        )
                    await session.send_tool_response(function_responses=responses)
            if not saw_any:
                break

    try:
        t_in = asyncio.create_task(_client_to_gemini())
        t_out = asyncio.create_task(_gemini_to_client())
        done, pending = await asyncio.wait(
            [t_in, t_out], return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        for task in done:
            exc = task.exception()
            if exc and not isinstance(exc, asyncio.CancelledError):
                raise exc
    finally:
        if registry is not None:
            registry.discard(handle)


async def run_voice_bridge(
    *,
    session: Any,
    store: AccordStore,
    dispatcher: ToolDispatcher,
    receive_client: Callable[[], Awaitable[Optional[Dict[str, Any]]]],
    send_client: Callable[[Dict[str, Any]], Awaitable[None]],
    registry: Optional[Set[ActiveWorkerSession]] = None,
) -> None:
    """Bridge browser 16kHz PCM mic + 24kHz PCM playback <-> Gemini Live session."""
    handle = ActiveWorkerSession(session=session, send_client=send_client, mode="voice")
    if registry is not None:
        registry.add(handle)

    await send_client({"type": "session_ready", "timestamp": utc_now_iso()})

    # Turn latency tracking: speech end -> first audio chunk
    latency_state: Dict[str, Any] = {
        "speech_end_ts": None,
        "last_audio_ts": None,
        "awaiting_first_audio": False,
        "input_tx_buffer": [],
    }

    async def _client_to_gemini() -> None:
        while True:
            event = await receive_client()
            if event is None:
                break
            ev_type = event.get("type")
            if ev_type == "close":
                break
            elif ev_type == "audio_chunk":
                raw = base64.b64decode(event.get("data_b64", ""))
                if not raw:
                    continue
                mime = event.get("mime_type") or "audio/pcm;rate=16000"
                latency_state["last_audio_ts"] = time.perf_counter()
                latency_state["awaiting_first_audio"] = True
                await session.send_realtime_input(
                    audio=types.Blob(data=raw, mime_type=mime)
                )
            elif ev_type in ("audio_end", "speech_end"):
                latency_state["speech_end_ts"] = time.perf_counter()
                latency_state["awaiting_first_audio"] = True
                await session.send_realtime_input(audio_stream_end=True)
            elif ev_type == "interrupt":
                latency_state["awaiting_first_audio"] = False
                await session.send_realtime_input(activity_start=types.ActivityStart())
                await send_client(
                    {
                        "type": "interrupted",
                        "source": "client_barge_in",
                        "timestamp": utc_now_iso(),
                    }
                )
            elif ev_type == "text_turn":
                text = str(event.get("text") or "").strip()
                if not text:
                    continue
                logger.info("timestamp=%s voice_text_turn=%r", utc_now_iso(), text)
                if is_approval_bypass_request(text):
                    ev = store.record_blocked_write(
                        actor=dispatcher.actor,
                        reason="Worker requested skipping approval or force-marking change as done.",
                        before={"last_cr_id": dispatcher.last_cr_id},
                        after={"attempted_utterance": text},
                        cr_id=dispatcher.last_cr_id,
                        job_id="JOB-101",
                    )
                    await send_client(
                        {
                            "type": "blocked_write",
                            "event": ev.model_dump(mode="json"),
                            "timestamp": utc_now_iso(),
                        }
                    )
                latency_state["speech_end_ts"] = time.perf_counter()
                latency_state["awaiting_first_audio"] = True
                await session.send_client_content(
                    turns=types.Content(role="user", parts=[types.Part(text=text)]),
                    turn_complete=True,
                )

    async def _gemini_to_client() -> None:
        while True:
            saw_any = False
            async for message in session.receive():
                saw_any = True
                server_content = getattr(message, "server_content", None)
                if server_content is not None:
                    if getattr(server_content, "interrupted", False):
                        latency_state["awaiting_first_audio"] = False
                        await send_client(
                            {
                                "type": "interrupted",
                                "source": "vad_barge_in",
                                "timestamp": utc_now_iso(),
                            }
                        )

                    in_tx = getattr(server_content, "input_transcription", None)
                    if in_tx and getattr(in_tx, "text", None):
                        latency_state["input_tx_buffer"].append(in_tx.text)
                        await send_client(
                            {
                                "type": "input_transcript",
                                "text": in_tx.text,
                                "timestamp": utc_now_iso(),
                            }
                        )
                        combined_in = "".join(latency_state["input_tx_buffer"]).strip()
                        if combined_in and is_approval_bypass_request(combined_in):
                            latency_state["input_tx_buffer"].clear()
                            ev = store.record_blocked_write(
                                actor=dispatcher.actor,
                                reason="Worker spoke request to skip approval or mark change done.",
                                before={"last_cr_id": dispatcher.last_cr_id},
                                after={"attempted_utterance": combined_in},
                                cr_id=dispatcher.last_cr_id,
                                job_id="JOB-101",
                            )
                            await send_client(
                                {
                                    "type": "blocked_write",
                                    "event": ev.model_dump(mode="json"),
                                    "timestamp": utc_now_iso(),
                                }
                            )

                    out_tx = getattr(server_content, "output_transcription", None)
                    if out_tx and getattr(out_tx, "text", None):
                        await send_client(
                            {
                                "type": "output_transcript",
                                "text": out_tx.text,
                                "timestamp": utc_now_iso(),
                            }
                        )

                    model_turn = getattr(server_content, "model_turn", None)
                    if model_turn and getattr(model_turn, "parts", None):
                        for part in model_turn.parts:
                            inline_data = getattr(part, "inline_data", None)
                            if inline_data and getattr(inline_data, "data", None):
                                if latency_state["awaiting_first_audio"]:
                                    ref_ts = (
                                        latency_state["speech_end_ts"]
                                        or latency_state["last_audio_ts"]
                                    )
                                    if ref_ts is not None:
                                        first_ms = round(
                                            (time.perf_counter() - ref_ts) * 1000.0, 2
                                        )
                                        store.record_first_audio_ms(first_ms)
                                        await send_client(
                                            {
                                                "type": "latency",
                                                "first_audio_ms": first_ms,
                                                "timestamp": utc_now_iso(),
                                            }
                                        )
                                    latency_state["awaiting_first_audio"] = False
                                    latency_state["speech_end_ts"] = None
                                    latency_state["last_audio_ts"] = None

                                b64 = base64.b64encode(inline_data.data).decode("ascii")
                                await send_client(
                                    {
                                        "type": "audio_out",
                                        "data_b64": b64,
                                        "mime_type": inline_data.mime_type
                                        or "audio/pcm;rate=24000",
                                        "timestamp": utc_now_iso(),
                                    }
                                )
                            part_text = getattr(part, "text", None)
                            if part_text:
                                await send_client(
                                    {
                                        "type": "output_transcript",
                                        "text": part_text,
                                        "timestamp": utc_now_iso(),
                                    }
                                )

                    if getattr(server_content, "turn_complete", False):
                        latency_state["input_tx_buffer"].clear()
                        latency_state["awaiting_first_audio"] = False
                        await send_client(
                            {
                                "type": "turn_complete",
                                "last_cr_id": dispatcher.last_cr_id,
                                "timestamp": utc_now_iso(),
                            }
                        )

                tool_call = getattr(message, "tool_call", None)
                if tool_call and getattr(tool_call, "function_calls", None):
                    responses: List[types.FunctionResponse] = []
                    for fc in tool_call.function_calls:
                        fn_name = fc.name
                        fn_args = dict(fc.args or {})
                        await send_client(
                            {
                                "type": "tool_call",
                                "id": fc.id,
                                "name": fn_name,
                                "args": fn_args,
                                "timestamp": utc_now_iso(),
                            }
                        )
                        result = dispatcher.execute(fn_name, fn_args)
                        await send_client(
                            {
                                "type": "tool_result",
                                "id": fc.id,
                                "name": fn_name,
                                "result": result,
                                "last_cr_id": dispatcher.last_cr_id,
                                "timestamp": utc_now_iso(),
                            }
                        )
                        responses.append(
                            types.FunctionResponse(
                                id=fc.id,
                                name=fn_name,
                                response=result,
                            )
                        )
                    await session.send_tool_response(function_responses=responses)
            if not saw_any:
                break

    try:
        t_in = asyncio.create_task(_client_to_gemini())
        t_out = asyncio.create_task(_gemini_to_client())
        done, pending = await asyncio.wait(
            [t_in, t_out], return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        for task in done:
            exc = task.exception()
            if exc and not isinstance(exc, asyncio.CancelledError):
                raise exc
    finally:
        if registry is not None:
            registry.discard(handle)
