"""FastAPI service: Termii webhook inbound, ADK agent per phone, signed-link handoff.

Routes
------
* ``GET  /health``                      — liveness.
* ``POST /webhook/termii``              — Termii inbound webhook (plain route,
  works ONLY while WEBHOOK_PATH_SECRET is empty; otherwise 404).
* ``POST /webhook/termii/{secret}``     — Termii inbound webhook (path-secret
  route; 401 on mismatch, compared with hmac.compare_digest).
* ``GET  /api/context?t=...``           — verify a handoff JWT, return history
  + state (+ wa_number). Signed-token auth ONLY (no bearer: the web app
  cannot hold a secret).
* ``POST /api/complete``                — web app reports the handoff result;
  verifies the token, then schedules a wrap-up agent turn.

Webhook flow (fixes C2):
1. Auth (path secret on the {secret} route; optional bearer off by default).
2. ``await request.json()`` (no strict pydantic model), log
   "INBOUND RAW: <payload>" at INFO.
3. Ignore non-inbound events: ``type`` present and != "inbound"
   (case-insensitive), or sender == TERMII_DEVICE_ID (delivery reports /
   device_status events) -> 200 {"status":"ignored"}.
4. Extract fields defensively with fallbacks; dedupe by ``message_id``.
5. Validate essential fields.
6. Schedule a FastAPI BackgroundTask ``process_inbound`` and return
   ``{"status": "accepted"}`` immediately (200).

``process_inbound`` (runs after the 200 is sent):
* acquire the per-phone async lock (fix C3),
* get/create session, append user history,
* run the ADK agent turn (which may call ``create_handoff_link`` and stash
  ``pending_cta_url`` in session state),
* append assistant history + tool calls,
* send the reply over WhatsApp FIRST,
* then pop ``pending_cta_url`` and send the CTA message AFTER the reply,
* wrap everything in try/except so a failure never crashes the worker.

``process_completion`` (fix D3): same per-phone lock; one agent turn with a
synthetic "SYSTEM:" message carrying the web-app result; reply sent via
Termii. If Termii rejects the send (e.g. the 24h window expired) it is
logged and the worker continues.

Tokens are never logged in full — only the first 8 chars (fix D4).
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from typing import Any, Dict, Optional

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import agent as agent_mod
from .config import Settings, get_settings, log_startup_warnings
from .jwt_util import HandoffTokenError, token_prefix, verify_handoff_token
from .store import SessionStore, TurnRecord, normalise_phone
from .termii import TermiiClient, TermiiError

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# --- raw payload parsing (fix C2) ----------------------------------------

def _coerce_str(value: Any) -> str:
    """Coerce a value to a stripped string, or '' if None/empty."""
    if value is None:
        return ""
    return str(value).strip()


def parse_inbound_payload(raw: Dict[str, Any]) -> Dict[str, str]:
    """Defensively extract the fields we care about from a Termii payload.

    Accepts field-name fallbacks:
    * message_id  | id
    * sender      | from
    * message     | text | body
    * type, channel, receiver, received_at — as-is (channel may be null).

    All returned values are strings (empty string if missing).
    """
    return {
        "type": _coerce_str(raw.get("type")),
        "message_id": _coerce_str(raw.get("message_id") or raw.get("id")),
        "sender": _coerce_str(raw.get("sender") or raw.get("from")),
        "message": _coerce_str(raw.get("message") or raw.get("text") or raw.get("body")),
        "channel": _coerce_str(raw.get("channel")),
        "receiver": _coerce_str(raw.get("receiver")),
        "received_at": _coerce_str(raw.get("received_at")),
    }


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
    store = store or SessionStore(
        max_history_messages=settings.max_history_messages,
        dedupe_ttl_seconds=settings.dedupe_ttl_seconds,
    )
    termii = termii or TermiiClient(settings)

    log_startup_warnings(settings)

    if init_adk:
        # init_agent is async (ADK session service is async in the pinned
        # version). If no event loop is running (production uvicorn at import
        # time) we run it synchronously; otherwise it initialises lazily.
        try:
            try:
                asyncio.get_running_loop()
                running = True
            except RuntimeError:
                running = False
            if running:
                logger.info("event loop already running; ADK agent will init lazily")
            else:
                asyncio.run(agent_mod.init_agent(settings, store))
        except Exception:
            logger.exception("agent.init_agent failed; agent disabled until fixed")

    app = FastAPI(
        title="WhatsApp ADK Service",
        version="2.0.0",
        description="Termii WhatsApp inbound → Google ADK agent → Termii reply + signed JWT handoff link.",
    )

    # --- CORS (fix C4) ----------------------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    app.state.settings = settings
    app.state.store = store
    app.state.termii = termii

    # --- auth helpers ----------------------------------------------------

    def _check_bearer(authorization: Optional[str]) -> None:
        """Optional bearer check (off by default: empty token = disabled)."""
        if not settings.webhook_bearer_enabled:
            return
        if not authorization:
            raise HTTPException(status_code=401, detail="Missing Authorization header")
        parts = authorization.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise HTTPException(status_code=401, detail="Invalid Authorization scheme")
        if not hmac.compare_digest(parts[1], settings.webhook_bearer_token):
            raise HTTPException(status_code=401, detail="Invalid bearer token")

    def _check_path_secret(provided: Optional[str]) -> None:
        """Path-secret check for /webhook/termii/{secret} (fix C1).

        Only called when WEBHOOK_PATH_SECRET is set (the route checks first).
        Compared with hmac.compare_digest; 401 on mismatch.
        """
        if not settings.webhook_path_secret_enabled:
            # Should not happen (route guards), but be safe.
            raise HTTPException(status_code=404, detail="Not Found")
        if not provided or not hmac.compare_digest(provided, settings.webhook_path_secret):
            raise HTTPException(status_code=401, detail="Invalid webhook path secret")

    def _is_own_sender(sender: str) -> bool:
        """True if the inbound sender is our own WhatsApp device id (fix C2).

        Delivery reports are posted with sender = the device id, and
        device_status events carry the device id too; both must be ignored
        so the agent never runs for them. Compares the raw value and the
        digits-only normalisation, because device ids may be alphanumeric.
        """
        if not sender:
            return False
        own_raw = settings.termii_device_id or ""
        if own_raw and sender == own_raw:
            return True
        own_digits = normalise_phone(own_raw)
        if own_digits and normalise_phone(sender) == own_digits:
            return True
        return False

    # --- token resolution shared by /api/context and /api/complete --------

    def _verify_and_resolve(token: Optional[str]):
        """Verify a handoff token and resolve it against the store.

        Returns ``(claims, phone, session_id)``. Raises HTTPException:
        * 400 — token missing,
        * 401 — invalid/expired signature, or not registered in the store.
        """
        if not token:
            raise HTTPException(status_code=400, detail="Missing token (query/body param 't').")
        try:
            claims = verify_handoff_token(settings, token)
        except HandoffTokenError as exc:
            logger.info("token verify failed (token %s…): %s", token_prefix(token), exc)
            raise HTTPException(status_code=401, detail=str(exc))
        resolved = store.resolve_token(token)
        if resolved is None:
            logger.info("token %s… not registered in store -> 401", token_prefix(token))
            raise HTTPException(status_code=401, detail="Token is not registered or has been evicted.")
        phone, session_id, _claims = resolved
        return claims, phone, session_id

    # --- background workers (fixes C3, D3) -------------------------------

    async def process_inbound(
        parsed: Dict[str, str],
        raw: Dict[str, Any],
    ) -> None:
        """Process one inbound message after the webhook has returned 200.

        Wrapped in try/except so a failure never crashes the worker.
        """
        phone = parsed["sender"]
        text = parsed["message"]
        msg_id = parsed["message_id"]
        try:
            # Per-phone lock: two quick messages from the same user are
            # processed sequentially (fix C3).
            lock = store.get_phone_lock(phone)
            async with lock:
                session = store.get_or_create_session(phone)

                # Append the user's message to our history.
                store.append_history(session, TurnRecord(
                    role="user",
                    content=text,
                    timestamp=time.time(),
                    meta={
                        "message_id": msg_id,
                        "received_at": parsed.get("received_at"),
                        "channel": parsed.get("channel"),
                        "receiver": parsed.get("receiver"),
                    },
                ))

                # Run the ADK agent.
                agent_reply = ""
                tool_calls: list = []
                adk_error: Optional[str] = None
                if agent_mod.is_ready():
                    try:
                        agent_reply, tool_calls = await agent_mod.run_agent_turn(session, text)
                    except Exception as exc:
                        logger.exception("agent turn failed for %s", phone)
                        adk_error = str(exc)
                        agent_reply = "Sorry, I hit a snag right now — please try again in a moment."
                else:
                    adk_error = "adk not initialised"
                    agent_reply = (
                        "Thanks for your message — I'm warming up, please send "
                        "it again in a moment."
                    )

                # Record the agent reply + any tool calls.
                store.append_history(session, TurnRecord(
                    role="assistant",
                    content=agent_reply,
                    timestamp=time.time(),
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

                # Send the reply over WhatsApp FIRST.
                try:
                    await termii.send_whatsapp(phone, agent_reply)
                except TermiiError as exc:
                    logger.error("Termii reply send failed for %s: %s", phone, exc)

                # THEN pop and send the pending CTA, if the agent minted one
                # (reply first, then the link — fixes B3/C3).
                pending_url = store.pop_pending_cta(session)
                if pending_url:
                    try:
                        await termii.send_whatsapp_cta(
                            phone, agent_mod.CTA_BODY_TEXT, pending_url
                        )
                    except TermiiError as exc:
                        logger.error("Termii CTA send failed for %s: %s", phone, exc)
        except Exception:
            logger.exception("process_inbound failed for phone=%s msg_id=%s", phone, msg_id)

    async def process_completion(
        phone: str,
        session: Optional[Any],
        token: str,
        result: Dict[str, Any],
    ) -> None:
        """Run the post-web-app agent turn and send the wrap-up (fix D3).

        The synthetic message tells the agent the user just finished the web
        app step, with the result JSON. If Termii rejects the send (e.g. the
        24h free-form window expired) it is logged and the worker continues.
        """
        try:
            lock = store.get_phone_lock(phone)
            async with lock:
                if session is None:
                    return
                result_json = json.dumps(result, ensure_ascii=False, default=str)
                synthetic = (
                    f"SYSTEM: the user just finished the web app step. "
                    f"Result: {result_json}. "
                    f"Send a short wrap-up message and the next step."
                )

                agent_reply = ""
                if agent_mod.is_ready():
                    try:
                        agent_reply, _tool_calls = await agent_mod.run_agent_turn(session, synthetic)
                    except Exception:
                        logger.exception("completion agent turn failed for %s", phone)
                        agent_reply = ""
                else:
                    logger.warning("completion skipped: ADK agent not ready")
                    return

                if not agent_reply:
                    return
                store.append_history(session, TurnRecord(
                    role="assistant",
                    content=agent_reply,
                    timestamp=time.time(),
                    meta={"source": "process_completion"},
                ))
                try:
                    await termii.send_whatsapp(phone, agent_reply)
                except TermiiError as exc:
                    # E.g. the 24h free-form window expired — log, continue.
                    logger.error(
                        "Termii wrap-up send failed for %s (token %s…): %s",
                        phone, token_prefix(token), exc,
                    )
        except Exception:
            logger.exception(
                "process_completion failed for phone=%s (token %s…)",
                phone, token_prefix(token),
            )

    async def _handle_inbound(
        request: Request,
        authorization: Optional[str],
        path_secret: Optional[str],
        background_tasks: BackgroundTasks,
    ) -> JSONResponse:
        """Shared handler for both webhook routes (fix C2).

        ``path_secret is None`` means the plain route (bearer checked only if
        configured). ``path_secret is not None`` means the {secret} route:
        the path secret is the auth, so the bearer check is skipped.
        """
        # 1. Auth.
        if path_secret is None:
            _check_bearer(authorization)
        else:
            _check_path_secret(path_secret)

        # 2. Parse raw JSON defensively (no strict pydantic model).
        try:
            raw = await request.json()
        except Exception:
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        logger.info("INBOUND RAW: %s", raw)

        parsed = parse_inbound_payload(raw)
        msg_type = parsed["type"].lower()
        msg_id = parsed["message_id"]
        sender = parsed["sender"]
        text = parsed["message"]

        # 3. Ignore non-inbound events: a `type` that is not "inbound"
        #    (delivery reports, device_status, …) or a sender that is our
        #    own device id. Never run the agent for those.
        if msg_type and msg_type != "inbound":
            logger.info("ignoring non-inbound event type=%r", parsed["type"])
            return JSONResponse(
                {"status": "ignored", "reason": f"type={parsed['type']}"},
                status_code=200,
            )
        if _is_own_sender(sender):
            logger.info("ignoring event from our own device id (delivery report / echo)")
            return JSONResponse(
                {"status": "ignored", "reason": "own device"},
                status_code=200,
            )

        # 4. Dedupe by message_id (Termii re-delivers).
        if msg_id and store.is_duplicate(msg_id):
            logger.info("duplicate message_id %s ignored", msg_id)
            return JSONResponse({"status": "duplicate", "message_id": msg_id}, status_code=200)

        # 5. Validate essential fields.
        if not sender:
            return JSONResponse({"status": "ignored", "reason": "no sender"}, status_code=200)
        if not text:
            return JSONResponse({"status": "ignored", "reason": "empty message"}, status_code=200)

        # 6. Schedule the background task and return immediately (fix C2).
        background_tasks.add_task(process_inbound, parsed, raw)
        return JSONResponse({"status": "accepted", "message_id": msg_id or None}, status_code=200)

    # --- routes ----------------------------------------------------------

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "adk_ready": agent_mod.is_ready(),
            "store": store.stats(),
        }

    @app.post("/webhook/termii")
    async def termii_webhook_plain(
        request: Request,
        background_tasks: BackgroundTasks,
        authorization: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        # Fix C1: the plain route only works while WEBHOOK_PATH_SECRET is
        # empty; once a path secret is configured, this route 404s so only
        # the secret URL is live.
        if settings.webhook_path_secret_enabled:
            raise HTTPException(status_code=404, detail="Not Found")
        return await _handle_inbound(request, authorization, None, background_tasks)

    @app.post("/webhook/termii/{secret}")
    async def termii_webhook_secret(
        request: Request,
        secret: str,
        background_tasks: BackgroundTasks,
        authorization: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        # Only meaningful when WEBHOOK_PATH_SECRET is set; otherwise 404.
        if not settings.webhook_path_secret_enabled:
            raise HTTPException(status_code=404, detail="Not Found")
        return await _handle_inbound(request, authorization, secret, background_tasks)

    @app.get("/api/context")
    async def get_context(
        t: Optional[str] = Query(default=None, description="Signed handoff JWT"),
    ) -> JSONResponse:
        """Return history + state for the web app (fix D1).

        Protected ONLY by the signed token — no bearer header: the web app
        cannot hold a secret. 401 if invalid/expired/unregistered. Valid +
        registered but evicted session -> 200 with empty history.
        """
        claims, phone, session_id = _verify_and_resolve(t)

        session = store.get_session(phone)
        if session is None or session.session_id != session_id:
            # Token is valid and registered, but the session was evicted by a
            # restart. Return 200 with empty history (fix D1).
            logger.info("api/context token %s… valid but session evicted", token_prefix(t))
            return JSONResponse({
                "status": "ok",
                "phone": phone,
                "session_id": session_id,
                "claims": claims,
                "history": [],
                "state": {},
                "wa_number": settings.wa_number_digits,
                "note": "session not found (may have been evicted by a restart)",
            }, status_code=200)

        return JSONResponse({
            "status": "ok",
            "phone": session.phone,
            "session_id": session.session_id,
            "claims": claims,
            "history": [turn.to_dict() for turn in session.history],
            "state": dict(session.state),
            "wa_number": settings.wa_number_digits,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
        }, status_code=200)

    @app.post("/api/complete")
    async def complete_handoff(
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> JSONResponse:
        """Receive the web app's handoff result (fix D2).

        Body: ``{"t": <token>, "result": {...}}``. The token must verify AND
        be registered (401 otherwise). Idempotent per token jti: a second
        call for the same jti returns {"status":"already_completed"} and
        sends nothing. If the session is gone: 200 {"note": ...}, no send.
        """
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        token = _coerce_str(body.get("t"))
        result = body.get("result")
        if not isinstance(result, dict):
            result = {"result": result}

        # Verify + resolve (401 on bad/expired/unregistered token).
        claims, phone, session_id = _verify_and_resolve(token)

        session = store.get_session(phone)
        if session is None or session.session_id != session_id:
            logger.info(
                "api/complete token %s… valid but session missing; nothing sent",
                token_prefix(token),
            )
            return JSONResponse({"status": "ok", "note": "session not found"}, status_code=200)

        # Idempotency: one completion per token jti.
        jti = str(claims.get("jti", ""))
        completed_key = f"completed_{jti}"
        with store._lock:  # guarded swap, same lock the store uses
            already = session.state.get(completed_key)
            if not already:
                completed_at = time.time()
                session.state[completed_key] = completed_at
                session.state["last_completion_result"] = result
                session.state["completed_at"] = completed_at
                session.updated_at = completed_at
        if already:
            logger.info("api/complete token %s… already completed", token_prefix(token))
            return JSONResponse({"status": "already_completed"}, status_code=200)

        # Store the result + a system history record.
        store.append_history(session, TurnRecord(
            role="system",
            content=f"user completed the web app step: {json.dumps(result, ensure_ascii=False, default=str)}",
            timestamp=time.time(),
            meta={"jti": jti, "source": "/api/complete"},
        ))

        # Schedule the wrap-up turn and return immediately.
        background_tasks.add_task(process_completion, phone, session, token, result)
        return JSONResponse({"status": "accepted"}, status_code=200)

    return app


# Module-level app for `uvicorn app.main:app`.
app = create_app()
