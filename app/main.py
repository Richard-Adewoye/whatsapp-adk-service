"""FastAPI service: Termii webhook inbound, ADK agent per phone, signed-link handoff.

Routes
------
* ``GET  /health``            — liveness.
* ``POST /webhook/termii``    — Termii inbound webhook (bearer-auth'd).
* ``GET  /api/context?t=...`` — verify a handoff JWT, return history + state.

The webhook flow:
1. Auth the bearer token.
2. Parse the Termii inbound payload.
3. Dedupe by ``message_id``.
4. Get/create the per-phone session.
5. Append the user's message to history.
6. Run the ADK agent turn (which may call ``create_handoff_link``).
7. Append the agent reply to history.
8. Send the reply back over WhatsApp via Termii.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import agent as agent_mod
from .config import Settings, get_settings
from .jwt_util import HandoffTokenError, verify_handoff_token
from .store import SessionStore, TurnRecord
from .termii import TermiiClient, TermiiError

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# --- Pydantic models for the Termii inbound payload ----------------------

class TermiiInbound(BaseModel):
    """The subset of Termii inbound fields we actually use.

    Termii may send extra fields (cost, status, command, channel...); we
    ignore unknowns by default so the schema stays forward-compatible.
    """
    type: Optional[str] = None
    id: Optional[str] = None
    message_id: Optional[str] = Field(default=None, description="Termii message id; used for dedupe")
    receiver: Optional[str] = None
    sender: Optional[str] = Field(default=None, description="Customer phone number (international format)")
    message: Optional[str] = Field(default=None, description="Inbound message text")
    received_at: Optional[str] = None
    channel: Optional[str] = None

    model_config = {"extra": "allow"}


# --- app factory ---------------------------------------------------------

def create_app(
    settings: Optional[Settings] = None,
    *,
    store: Optional[SessionStore] = None,
    termii: Optional[TermiiClient] = None,
    init_adk: bool = True,
) -> FastAPI:
    """Build the FastAPI app with all wiring.

    ``settings``, ``store``, ``termii`` can be injected for tests. In
    production they default to the env-based singletons.
    """
    settings = settings or get_settings()
    store = store or SessionStore(max_history_messages=settings.max_history_messages)
    termii = termii or TermiiClient(settings)

    if init_adk:
        try:
            agent_mod.init_agent(settings, store, termii)
        except Exception:
            logger.exception("agent.init_agent failed; webhook will return 503s until fixed")

    app = FastAPI(
        title="WhatsApp ADK Service",
        version="1.0.0",
        description="Termii WhatsApp inbound → Google ADK agent → Termii reply + signed JWT handoff link.",
    )
    app.state.settings = settings
    app.state.store = store
    app.state.termii = termii

    def _check_webhook_auth(authorization: Optional[str]) -> None:
        if not settings.webhook_auth_enabled:
            return
        if not authorization:
            raise HTTPException(status_code=401, detail="Missing Authorization header")
        parts = authorization.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or parts[1] != settings.webhook_bearer_token:
            raise HTTPException(status_code=401, detail="Invalid bearer token")

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "adk_ready": agent_mod.is_ready(),
            "store": store.stats(),
        }

    @app.post("/webhook/termii")
    async def termii_webhook(
        payload: TermiiInbound,
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        _check_webhook_auth(authorization)

        # 1. Dedupe by message_id (Termii re-delivers).
        msg_id = payload.message_id or payload.id or ""
        if msg_id and store.is_duplicate(msg_id):
            logger.info("duplicate message_id %s ignored", msg_id)
            return JSONResponse({"status": "duplicate", "message_id": msg_id}, status_code=200)

        # 2. Validate the essential fields.
        phone = (payload.sender or "").strip()
        text = (payload.message or "").strip()
        if not phone:
            # No customer to reply to; acknowledge so Termii stops retrying.
            return JSONResponse({"status": "ignored", "reason": "no sender"}, status_code=200)
        if not text:
            return JSONResponse({"status": "ignored", "reason": "empty message"}, status_code=200)

        # Only handle WhatsApp/generic; skip DND etc. but still ack.
        if payload.channel and payload.channel.lower() not in {"whatsapp", "generic", None}:
            logger.info("ignoring non-whatsapp channel %r", payload.channel)
            return JSONResponse({"status": "ignored", "reason": f"channel={payload.channel}"}, status_code=200)

        # 3. Get or create the per-phone session.
        session = store.get_or_create_session(phone)

        # 4. Record the inbound user message in our history.
        store.append_history(session, TurnRecord(
            role="user",
            content=text,
            timestamp=time.time(),
            meta={
                "message_id": msg_id,
                "received_at": payload.received_at,
                "channel": payload.channel,
                "receiver": payload.receiver,
            },
        ))

        # 5. Run the ADK agent.
        agent_reply = ""
        tool_calls: list = []
        adk_error: Optional[str] = None
        if agent_mod.is_ready():
            try:
                agent_reply, tool_calls = await agent_mod.run_agent_turn(session, text)
            except Exception as exc:
                logger.exception("agent turn failed for %s", phone)
                adk_error = str(exc)
                agent_reply = "I'm sorry, I'm having trouble right now. A human will follow up shortly."
        else:
            adk_error = "adk not initialised"
            agent_reply = (
                "Thanks for your message. Our live agent system is warming up — "
                "please send your message again in a moment."
            )

        # 6. Record the agent reply + any tool calls.
        store.append_history(session, TurnRecord(
            role="assistant",
            content=agent_reply,
            timestamp=time.time(),
            tool_name=None,
            meta={"tool_calls": tool_calls, "adk_error": adk_error},
        ))
        for call in tool_calls:
            store.append_history(session, TurnRecord(
                role="tool",
                content="",
                timestamp=time.time(),
                tool_name=call.get("name"),
                tool_args=call.get("args"),
            ))

        # 7. Send the reply over WhatsApp.
        send_result: Any = None
        send_error: Optional[str] = None
        try:
            send_result = await termii.send_whatsapp(phone, agent_reply)
        except TermiiError as exc:
            send_error = str(exc)
            logger.error("Termii send failed for %s: %s", phone, exc)

        return JSONResponse({
            "status": "ok",
            "session_id": session.session_id,
            "phone": session.phone,
            "reply": agent_reply,
            "tool_calls": tool_calls,
            "send": {"ok": send_error is None, "error": send_error, "result": send_result},
            "adk_error": adk_error,
        }, status_code=200)

    @app.get("/api/context")
    async def get_context(t: Optional[str] = Query(default=None, description="Signed handoff JWT")) -> JSONResponse:
        if not t:
            raise HTTPException(status_code=400, detail="Missing token (query param 't').")
        try:
            claims = verify_handoff_token(settings, t)
        except HandoffTokenError as exc:
            raise HTTPException(status_code=401, detail=str(exc))

        phone = claims.get("sub", "")
        session_id = claims.get("sid", "")
        session = store.get_session(phone)
        if session is None or session.session_id != session_id:
            # Token is valid but the session no longer exists (restart / evicted).
            return JSONResponse({
                "status": "ok",
                "phone": phone,
                "session_id": session_id,
                "claims": claims,
                "history": [],
                "state": {},
                "note": "session not found (may have been evicted by a restart)",
            }, status_code=200)

        # Confirm this exact token was minted by us, not just any valid JWT.
        resolved = store.resolve_token(t)
        token_registered = resolved is not None

        return JSONResponse({
            "status": "ok",
            "phone": session.phone,
            "session_id": session.session_id,
            "claims": claims,
            "token_registered": token_registered,
            "history": [turn.to_dict() for turn in session.history],
            "state": dict(session.state),
            "created_at": session.created_at,
            "updated_at": session.updated_at,
        }, status_code=200)

    return app


# Module-level app for `uvicorn app.main:app`.
app = create_app()
