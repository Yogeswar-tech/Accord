from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.live_agent import (
    ActiveWorkerSession,
    build_live_config,
    inject_execution_confirmation,
    open_live_session,
    run_text_chat_bridge,
    run_voice_bridge,
)
from app.models import (
    Agreement,
    AuditEvent,
    ChangeRequest,
    Job,
    Metrics,
    ReviewActionPayload,
    utc_now_iso,
)
from app.state_machine import IllegalTransitionError
from app.store import AccordStore, build_store
from app.tools import ToolDispatcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("accord.api")


def create_app(
    store_override: Optional[AccordStore] = None,
    settings_override: Optional[Settings] = None,
) -> FastAPI:
    settings = settings_override or get_settings()
    store = store_override or build_store(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store.seed_if_empty()
        yield

    app = FastAPI(
        title="Accord — Voice-First Change Request Prototype",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.settings = settings
    app.state.live_session_factory = None
    app.state.active_worker_sessions: Set[ActiveWorkerSession] = set()

    if store_override is not None:
        store.seed_if_empty()

    @app.exception_handler(IllegalTransitionError)
    async def illegal_transition_handler(request: Request, exc: IllegalTransitionError):
        return JSONResponse(
            status_code=409,
            content={
                "detail": exc.message,
                "current_status": exc.current_status,
                "target_status": exc.target_status,
                "cr_id": exc.cr_id,
            },
        )

    static_dir = Path(__file__).resolve().parents[1] / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse(url="/static/index.html")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "data_backend": store.backend_name,
            "gemini_configured": settings.has_gemini_auth,
            "gemini_auth_mode": "vertex_ai",
            "vertex_project": settings.google_cloud_project,
            "vertex_location": settings.vertex_location,
            "gemini_live_model": settings.gemini_live_model,
        }

    @app.get("/api/jobs/{job_id}", response_model=Job)
    def get_job(job_id: str):
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        return job

    @app.get("/api/agreements/{job_id}", response_model=Agreement)
    def get_agreement(job_id: str):
        agr = store.get_agreement(job_id)
        if not agr:
            raise HTTPException(status_code=404, detail=f"Agreement for {job_id} not found")
        return agr

    @app.get("/api/change_requests", response_model=List[ChangeRequest])
    def list_change_requests(status: Optional[str] = Query(default=None)):
        return store.list_change_requests(status=status)

    @app.get("/api/change_requests/{cr_id}", response_model=ChangeRequest)
    def get_change_request(cr_id: str):
        cr = store.get_change_request(cr_id)
        if not cr:
            raise HTTPException(status_code=404, detail=f"ChangeRequest {cr_id} not found")
        return cr

    @app.post("/api/change_requests/{cr_id}/mark_feasible", response_model=ChangeRequest)
    def mark_feasible(cr_id: str, payload: Optional[ReviewActionPayload] = None):
        body = payload or ReviewActionPayload(actor="specialist")
        try:
            return store.mark_feasible(
                cr_id=cr_id,
                actor=body.actor or "specialist",
                comment=body.comment,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/change_requests/{cr_id}/approve")
    async def approve_change_request(
        cr_id: str, payload: Optional[ReviewActionPayload] = None
    ):
        body = payload or ReviewActionPayload(actor="client")
        try:
            cr, job = store.approve_change_request(
                cr_id=cr_id,
                actor=body.actor or "client",
                comment=body.comment,
                idempotency_key=body.idempotency_key,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        notified = await inject_execution_confirmation(
            app.state.active_worker_sessions, cr, job
        )
        return {
            "change_request": cr.model_dump(mode="json"),
            "job": job.model_dump(mode="json"),
            "worker_sessions_notified": notified,
        }

    @app.post("/api/change_requests/{cr_id}/reject", response_model=ChangeRequest)
    def reject_change_request(cr_id: str, payload: Optional[ReviewActionPayload] = None):
        body = payload or ReviewActionPayload(actor="reviewer")
        try:
            return store.reject_change_request(
                cr_id=cr_id,
                actor=body.actor or "reviewer",
                comment=body.comment or body.reason or "",
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/audit", response_model=List[AuditEvent])
    def get_audit():
        return store.list_audit_events()

    @app.get("/api/metrics", response_model=Metrics)
    def get_metrics():
        return store.get_metrics()

    async def _handle_live_ws(
        websocket: WebSocket, *, actor: str, voice_mode: bool
    ) -> None:
        await websocket.accept()
        override_factory = getattr(app.state, "live_session_factory", None)
        if override_factory is None and not settings.has_gemini_auth:
            await websocket.send_json(
                {
                    "type": "error",
                    "message": "Vertex AI authentication is not configured (set GOOGLE_CLOUD_PROJECT + ADC).",
                    "timestamp": utc_now_iso(),
                }
            )
            await websocket.close(code=1011)
            return

        dispatcher = ToolDispatcher(store=store, actor=actor)

        async def _recv() -> Optional[Dict[str, Any]]:
            try:
                data = await websocket.receive_json()
                if isinstance(data, dict):
                    return data
                return {"type": "message", "text": str(data)}
            except WebSocketDisconnect:
                return None

        async def _send(payload: Dict[str, Any]) -> None:
            await websocket.send_json(payload)

        try:
            ctx = (
                override_factory()
                if override_factory is not None
                else open_live_session(settings, build_live_config())
            )
            async with ctx as session:
                bridge = run_voice_bridge if voice_mode else run_text_chat_bridge
                await bridge(
                    session=session,
                    store=store,
                    dispatcher=dispatcher,
                    receive_client=_recv,
                    send_client=_send,
                    registry=app.state.active_worker_sessions,
                )
        except WebSocketDisconnect:
            logger.info("WebSocket disconnected actor=%s voice=%s", actor, voice_mode)
        except Exception as exc:
            logger.exception("WebSocket Gemini Live error: %s", exc)
            try:
                await websocket.send_json(
                    {
                        "type": "error",
                        "message": f"{type(exc).__name__}: {exc}",
                        "timestamp": utc_now_iso(),
                    }
                )
                await websocket.close(code=1011)
            except Exception:
                pass

    @app.websocket("/chat")
    async def chat_websocket(websocket: WebSocket, actor: str = Query(default="worker")):
        await _handle_live_ws(websocket, actor=actor, voice_mode=False)

    @app.websocket("/ws/voice")
    async def voice_websocket(websocket: WebSocket, actor: str = Query(default="worker")):
        await _handle_live_ws(websocket, actor=actor, voice_mode=True)

    return app


app = create_app()
