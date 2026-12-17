"""Smoke tests — no google-adk required, no network (Termii and agent mocked).

Covers (fix F4):
* JWT round-trip + tamper detection.
* Store dedupe + TTL eviction.
* Webhook returns {"status":"accepted"} immediately (background work runs
  after the response).
* Delivery-report and device_status payloads are ignored; sender ==
  device_id is ignored.
* An inbound payload with channel=null is accepted.
* Wrong path secret -> 401; plain route 404s when a path secret is set.
* /api/context: 401 for bad or unregistered tokens, works with NO bearer
  header, includes wa_number.
* /api/complete: accepted once then already_completed; session-missing
  returns {"note": ...}.
* CORS preflight for POST succeeds.
* send_whatsapp posts to /api/whatsapp/freeform with phone_number,
  content, device_id, api_key.
* A 200 response with code != "ok" raises TermiiError.
* send_whatsapp_cta sets preview_url true and includes the URL.
* The CTA is sent AFTER the reply (order check on the fake client).
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
import types

# Ensure the package under test is importable when run from the repo root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _set_env() -> None:
    os.environ["TERMII_API_KEY"] = "tl_test_key"
    os.environ["TERMII_BASE_URL"] = "https://api.termii.com"
    os.environ["TERMII_DEVICE_ID"] = "device_123"
    os.environ["JWT_SECRET"] = "test_secret_change_me_at_least_32_bytes_long"
    os.environ["OPENROUTER_API_KEY"] = "sk-or-test"
    os.environ["WEBHOOK_BEARER_TOKEN"] = ""  # off by default (C1)
    os.environ["WEBHOOK_PATH_SECRET"] = "path-secret-xyz"
    os.environ["HANDOFF_BASE_URL"] = "https://app.example.com/handoff"
    os.environ["CORS_ORIGINS"] = "https://app.example.com,https://localhost:3000"
    os.environ["WHATSAPP_BUSINESS_NUMBER"] = "+234 800 111 2233"
    os.environ["JWT_TTL_SECONDS"] = "3600"


def _stub_agent_module(store, calls_log):
    """Replace app.agent with a stub so tests run without google-adk.

    The stub's run_agent_turn simulates the agent calling
    create_handoff_link: it mints a real JWT, registers it, and stashes
    pending_cta_url on the session state, exactly like the real tool. It
    also records every call so ordering can be asserted.
    """
    stub = types.ModuleType("app.agent")

    CTA_BODY_TEXT = "Tap the link below to continue in the app. It expires in an hour, so open it soon."

    async def run_agent_turn(session, user_message):
        calls_log.append({"type": "agent_turn", "message": user_message, "at": time.time()})
        if "SYSTEM:" in user_message:
            # Completion turn: just a wrap-up, no new link.
            return "All done — we'll follow up here if you need anything else.", []
        from app.jwt_util import build_handoff_url, create_handoff_token
        from app.config import get_settings
        s = get_settings()
        token = create_handoff_token(s, session.phone, session.session_id, extra_claims={"reason": "test"})
        url = build_handoff_url(s, token)
        store.register_token(token, session.phone, session.session_id, {"reason": "test", "url": url})
        store.set_pending_cta(session, url, "test")
        return "Got it — tap the link below to continue.", [{"name": "create_handoff_link", "args": {"reason": "test"}}]

    def is_ready():
        return True

    async def init_agent(*args, **kwargs):
        return None

    stub.run_agent_turn = run_agent_turn
    stub.is_ready = is_ready
    stub.init_agent = init_agent
    stub.CTA_BODY_TEXT = CTA_BODY_TEXT
    # Patch the reference inside app.main's import.
    import app.main as main_mod
    main_mod.agent_mod = stub  # type: ignore[assignment]
    return stub


# ---------------------------------------------------------------------------
# Fake httpx client for Termii
# ---------------------------------------------------------------------------

class _FakeResp:
    def __init__(self, status_code=200, data=None):
        self.status_code = status_code
        self._data = data if data is not None else {"code": "ok", "message_id": "sig_out_1"}

    def json(self):
        if self._data is None:
            raise ValueError("not json")
        return self._data


class _FakeClient:
    """Records posts; returns a canned ok response by default."""

    def __init__(self, responses=None):
        self.calls = []          # list of (url, json_body)
        self.responses = responses or []

    async def post(self, url, json=None):
        self.calls.append((url, dict(json)))
        if self.responses:
            return self.responses.pop(0)
        return _FakeResp()

    async def aclose(self):
        pass


def _make_app(extra_responses=None):
    """Build an app with a stubbed agent and a fake Termii client."""
    _set_env()
    from app.config import get_settings, reset_settings_cache
    from app.store import SessionStore
    from app.termii import TermiiClient
    from app.main import create_app
    reset_settings_cache()
    s = get_settings()
    store = SessionStore(max_history_messages=10, dedupe_ttl_seconds=s.dedupe_ttl_seconds)
    fake = _FakeClient(extra_responses)
    termii = TermiiClient(s, client=fake)
    agent_calls = []
    _stub_agent_module(store, agent_calls)
    app = create_app(s, store=store, termii=termii, init_adk=False)
    return app, store, fake, s, agent_calls


# ---------------------------------------------------------------------------
# JWT
# ---------------------------------------------------------------------------

def test_jwt_round_trip():
    _set_env()
    from app.config import get_settings, reset_settings_cache
    from app.jwt_util import (
        HandoffTokenError,
        build_handoff_url,
        create_handoff_token,
        token_prefix,
        verify_handoff_token,
    )
    reset_settings_cache()
    s = get_settings()
    tok = create_handoff_token(s, "2347069549231", "sess_abc", extra_claims={"reason": "ready for plan"})
    claims = verify_handoff_token(s, tok)
    assert claims["sub"] == "2347069549231"
    assert claims["sid"] == "sess_abc"
    assert claims["reason"] == "ready for plan"
    assert "exp" in claims and "jti" in claims
    # D4: default TTL is 3600s.
    assert claims["exp"] - claims["iat"] == 3600
    assert build_handoff_url(s, tok).startswith("https://app.example.com/handoff?t=")
    assert token_prefix(tok) == tok[:8]

    try:
        verify_handoff_token(s, tok[:-3] + "aaa")
        assert False, "tampered token should fail"
    except HandoffTokenError:
        pass


# ---------------------------------------------------------------------------
# Store: dedupe + TTL eviction
# ---------------------------------------------------------------------------

def test_store_dedupe_and_locks():
    from app.store import SessionStore, TurnRecord
    store = SessionStore(max_history_messages=5, dedupe_ttl_seconds=86400)

    assert store.is_duplicate("m1") is False
    assert store.is_duplicate("m1") is True
    assert store.is_duplicate("m2") is False

    sess = store.get_or_create_session("2347069549231")
    assert sess.phone == "2347069549231"
    assert store.get_or_create_session("+2347069549231").session_id == sess.session_id

    store.append_history(sess, TurnRecord(role="user", content="hi", timestamp=1.0))
    store.append_history(sess, TurnRecord(role="assistant", content="hello", timestamp=2.0))
    assert len(sess.history) == 2

    store.register_token("tok1", "2347069549231", sess.session_id, {"reason": "x"})
    resolved = store.resolve_token("tok1")
    assert resolved is not None
    phone, sid, claims = resolved
    assert phone == "2347069549231"
    assert claims["reason"] == "x"
    assert store.resolve_token("nope") is None

    store.set_pending_cta(sess, "https://x/handoff?t=abc", "r")
    assert sess.state.get("pending_cta_url") == "https://x/handoff?t=abc"
    assert store.pop_pending_cta(sess) == "https://x/handoff?t=abc"
    assert store.pop_pending_cta(sess) is None

    lock = store.get_phone_lock("2347069549231")
    assert lock is store.get_phone_lock("+2347069549231")


def test_dedupe_ttl_evicts_old_entries():
    """E1: entries older than the TTL are dropped (lazily, every call)."""
    from app.store import SessionStore
    store = SessionStore(dedupe_ttl_seconds=60)
    store.is_duplicate("old")
    # Manually age the entry past the TTL.
    store._seen_message_ids["old"] = time.time() - 120  # 2 min ago
    # A new call triggers lazy eviction on EVERY call (no throttle).
    assert store.is_duplicate("new") is False
    assert "old" not in store._seen_message_ids, "old entry should have been evicted"
    # After eviction, the same id is no longer a duplicate.
    assert store.is_duplicate("old") is False


# ---------------------------------------------------------------------------
# Termii client
# ---------------------------------------------------------------------------

def test_send_whatsapp_posts_freeform():
    """send_whatsapp posts to /api/whatsapp/freeform with the right fields."""
    _set_env()
    from app.config import get_settings, reset_settings_cache
    from app.termii import TermiiClient
    reset_settings_cache()
    s = get_settings()
    fake = _FakeClient()
    client = TermiiClient(s, client=fake)

    asyncio.run(client.send_whatsapp("2347069549231", "hello there"))
    assert len(fake.calls) == 1
    url, body = fake.calls[0]
    assert url == "https://api.termii.com/api/whatsapp/freeform"
    assert body["phone_number"] == "2347069549231"
    assert body["content"] == "hello there"
    assert body["device_id"] == "device_123"
    assert body["api_key"] == "tl_test_key"
    assert body["preview_url"] is False


def test_send_whatsapp_error_paths():
    """Network error, HTTP >= 400, and 200-with-code!=ok all raise TermiiError."""
    _set_env()
    from app.config import get_settings, reset_settings_cache
    from app.termii import TermiiClient, TermiiError
    reset_settings_cache()
    s = get_settings()

    # 200 but code != "ok" -> TermiiError.
    fake = _FakeClient(responses=[_FakeResp(200, {"code": "failed", "message": "rejected"})])
    client = TermiiClient(s, client=fake)
    try:
        asyncio.run(client.send_whatsapp("2347069549231", "hi"))
        assert False, "code != ok should raise"
    except TermiiError as exc:
        assert exc.payload == {"code": "failed", "message": "rejected"}

    # HTTP 400 -> TermiiError with status_code.
    fake = _FakeClient(responses=[_FakeResp(400, {"code": "bad_request"})])
    client = TermiiClient(s, client=fake)
    try:
        asyncio.run(client.send_whatsapp("2347069549231", "hi"))
        assert False, "HTTP 400 should raise"
    except TermiiError as exc:
        assert exc.status_code == 400

    # Empty TERMII_DEVICE_ID -> TermiiError before any request.
    import os
    old = os.environ.get("TERMII_DEVICE_ID")
    os.environ["TERMII_DEVICE_ID"] = ""
    reset_settings_cache()
    s2 = get_settings()
    fake = _FakeClient()
    client = TermiiClient(s2, client=fake)
    try:
        asyncio.run(client.send_whatsapp("2347069549231", "hi"))
        assert False, "empty device id should raise"
    except TermiiError:
        pass
    finally:
        os.environ["TERMII_DEVICE_ID"] = old or "device_123"
        reset_settings_cache()


def test_send_whatsapp_cta_preview_url_and_url():
    """send_whatsapp_cta sets preview_url=true and includes the URL."""
    _set_env()
    from app.config import get_settings, reset_settings_cache
    from app.termii import TermiiClient
    reset_settings_cache()
    s = get_settings()
    fake = _FakeClient()
    client = TermiiClient(s, client=fake)

    asyncio.run(client.send_whatsapp_cta("2347069549231", "Continue in the app", "https://app.example.com/handoff?t=xyz"))
    assert len(fake.calls) == 1
    url, body = fake.calls[0]
    assert url == "https://api.termii.com/api/whatsapp/freeform"
    assert body["preview_url"] is True
    assert "https://app.example.com/handoff?t=xyz" in body["content"]
    assert "Continue in the app" in body["content"]
    assert body["content"].endswith("https://app.example.com/handoff?t=xyz")


# ---------------------------------------------------------------------------
# Webhook
# ---------------------------------------------------------------------------

def test_webhook_returns_accepted_immediately():
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    client = TestClient(app)

    payload = {
        "type": "inbound",
        "message_id": "m1",
        "sender": "2347069549231",
        "message": "I want to see my plan",
        "channel": "whatsapp",
    }
    # No bearer header needed (bearer check is off by default).
    r = client.post(f"/webhook/termii/{s.webhook_path_secret}", json=payload)
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "accepted"

    # The background task ran before the response returned (TestClient
    # behaviour): reply first, THEN the CTA link.
    assert len(fake.calls) == 2, f"expected 2 sends, got {len(fake.calls)}"
    _url1, first = fake.calls[0]
    _url2, second = fake.calls[1]
    assert first["content"].startswith("Got it — tap the link")
    assert "handoff?t=" in second["content"]
    assert second["preview_url"] is True
    assert "expires" in second["content"].lower()


def test_cta_sent_after_reply():
    """The CTA is sent AFTER the reply (B3/C3 ordering)."""
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    client = TestClient(app)
    r = client.post(f"/webhook/termii/{s.webhook_path_secret}", json={
        "type": "inbound",
        "message_id": "order1",
        "sender": "2347069549231",
        "message": "plan please",
    })
    assert r.status_code == 200
    assert len(fake.calls) == 2
    first_content = fake.calls[0][1]["content"]
    second_content = fake.calls[1][1]["content"]
    # First send is the agent reply (no link), second is the CTA (has link).
    assert "handoff?t=" not in first_content
    assert "handoff?t=" in second_content
    assert fake.calls[0][1]["preview_url"] is False
    assert fake.calls[1][1]["preview_url"] is True


def test_delivery_report_and_device_status_ignored():
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    client = TestClient(app)

    # Delivery report: sender == device id.
    r = client.post(f"/webhook/termii/{s.webhook_path_secret}", json={
        "type": "inbound",
        "message_id": "dr1",
        "sender": "device_123",
        "message": "delivered",
        "status": "delivered",
    })
    assert r.status_code == 200
    assert r.json()["status"] == "ignored"
    assert fake.calls == []

    # device_status event.
    r = client.post(f"/webhook/termii/{s.webhook_path_secret}", json={
        "type": "device_status",
        "device_id": "device_123",
        "status": "online",
    })
    assert r.status_code == 200
    assert r.json()["status"] == "ignored"
    assert fake.calls == []

    # No agent turn ran for either.
    assert agent_calls == []


def test_inbound_with_null_channel_accepted():
    """channel may be null; never required."""
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    client = TestClient(app)
    r = client.post(f"/webhook/termii/{s.webhook_path_secret}", json={
        "type": "inbound",
        "message_id": "nullch1",
        "receiver": "device_123",
        "sender": "2347069549231",
        "message": "hi",
        "received_at": "2026-12-17T08:00:00Z",
        "cost": "0.0",
        "command": None,
        "status": "delivered",
        "channel": None,
    })
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "accepted"
    assert len(fake.calls) == 2  # reply + CTA


def test_webhook_dedupe():
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    client = TestClient(app)
    payload = {
        "type": "inbound",
        "message_id": "dup1",
        "sender": "2347069549231",
        "message": "hi",
    }
    r1 = client.post(f"/webhook/termii/{s.webhook_path_secret}", json=payload)
    assert r1.status_code == 200
    assert r1.json()["status"] == "accepted"
    sent_after_first = len(fake.calls)
    r2 = client.post(f"/webhook/termii/{s.webhook_path_secret}", json=payload)
    assert r2.status_code == 200
    assert r2.json()["status"] == "duplicate"
    assert len(fake.calls) == sent_after_first


def test_webhook_field_name_fallbacks():
    """message_id|id, sender|from, message|text|body (C2)."""
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    client = TestClient(app)
    r = client.post(f"/webhook/termii/{s.webhook_path_secret}", json={
        "type": "inbound",
        "id": "fb1",              # message_id fallback
        "from": "2347069549231",  # sender fallback
        "text": "hello there",    # message fallback
    })
    assert r.status_code == 200
    assert r.json()["status"] == "accepted"
    assert fake.calls[0][1]["content"].startswith("Got it — tap the link")


def test_wrong_path_secret_401_and_plain_route_404():
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    client = TestClient(app)
    payload = {
        "type": "inbound",
        "message_id": "ps1",
        "sender": "2347069549231",
        "message": "hi",
    }
    # Wrong secret -> 401.
    r = client.post("/webhook/termii/wrong", json=payload)
    assert r.status_code == 401
    # Plain route 404s while the path secret is set (C1).
    r = client.post("/webhook/termii", json=payload)
    assert r.status_code == 404
    assert fake.calls == []

    # With NO path secret configured, the plain route works and the {secret}
    # route 404s.
    import os
    old = os.environ.get("WEBHOOK_PATH_SECRET")
    os.environ["WEBHOOK_PATH_SECRET"] = ""
    try:
        from app.config import reset_settings_cache
        reset_settings_cache()
        from app.main import create_app
        from app.store import SessionStore
        from app.termii import TermiiClient
        s2 = get_settings_fresh()
        store2 = SessionStore()
        fake2 = _FakeClient()
        _stub_agent_module(store2, [])
        app2 = create_app(s2, store=store2, termii=TermiiClient(s2, client=fake2), init_adk=False)
        c2 = TestClient(app2)
        r = c2.post("/webhook/termii", json=dict(payload, message_id="noplain1"))
        assert r.status_code == 200, r.text
        assert r.json()["status"] == "accepted"
        r = c2.post("/webhook/termii/anything", json=payload)
        assert r.status_code == 404
    finally:
        os.environ["WEBHOOK_PATH_SECRET"] = old or "path-secret-xyz"
        reset_settings_cache_fresh()


def get_settings_fresh():
    from app.config import get_settings, reset_settings_cache
    reset_settings_cache()
    return get_settings()


def reset_settings_cache_fresh():
    from app.config import reset_settings_cache
    reset_settings_cache()


# ---------------------------------------------------------------------------
# /api/context
# ---------------------------------------------------------------------------

def test_api_context_bad_or_unregistered_token_401_no_bearer():
    """No bearer header at all — token auth only (D1)."""
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    client = TestClient(app)
    # Missing token -> 400.
    r = client.get("/api/context")
    assert r.status_code == 400
    # Bogus token -> 401.
    r = client.get("/api/context", params={"t": "not.a.jwt"})
    assert r.status_code == 401
    # Valid signature but NOT registered -> 401.
    from app.jwt_util import create_handoff_token
    tok = create_handoff_token(s, "2347069549231", "sess_abc", extra_claims={"reason": "x"})
    r = client.get("/api/context", params={"t": tok})
    assert r.status_code == 401, r.text


def test_api_context_registered_token_returns_history_and_wa_number():
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    client = TestClient(app)
    # Send a message first so there's history + a real registered token.
    client.post(f"/webhook/termii/{s.webhook_path_secret}", json={
        "type": "inbound",
        "message_id": "ctx1",
        "sender": "2347069549231",
        "message": "I want my plan",
    })
    sess = store.get_session("2347069549231")
    assert sess is not None
    assert sess.handoff_tokens, "agent should have registered a token"
    tok = sess.handoff_tokens[-1]
    r = client.get("/api/context", params={"t": tok})  # no bearer header
    assert r.status_code == 200, r.text
    ctx = r.json()
    assert ctx["phone"] == "2347069549231"
    assert ctx["wa_number"] == "2348001112233"  # digits only
    roles = [h["role"] for h in ctx["history"]]
    assert "user" in roles and "assistant" in roles


def test_api_context_evicted_session_returns_200_empty():
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    client = TestClient(app)
    from app.jwt_util import create_handoff_token
    tok = create_handoff_token(s, "9999999999", "sess_ghost", extra_claims={"reason": "x"})
    store.register_token(tok, "9999999999", "sess_ghost", {"reason": "x"})
    r = client.get("/api/context", params={"t": tok})
    assert r.status_code == 200
    assert r.json()["history"] == []


# ---------------------------------------------------------------------------
# /api/complete
# ---------------------------------------------------------------------------

def test_api_complete_accepted_once_then_already_completed():
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    client = TestClient(app)
    # Create a session + a registered token via a webhook message.
    client.post(f"/webhook/termii/{s.webhook_path_secret}", json={
        "type": "inbound",
        "message_id": "comp1",
        "sender": "2347069549231",
        "message": "plan please",
    })
    sess = store.get_session("2347069549231")
    tok = sess.handoff_tokens[-1]

    sends_before = len(fake.calls)
    # First completion -> accepted; wrap-up runs in the background.
    r = client.post("/api/complete", json={"t": tok, "result": {"plan": "starter", "paid": True}})
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "accepted"
    assert len(fake.calls) == sends_before + 1  # exactly one wrap-up send
    assert "SYSTEM:" in agent_calls[-1]["message"]
    assert '"plan": "starter"' in agent_calls[-1]["message"] or "starter" in agent_calls[-1]["message"]

    # Second completion with the SAME token -> already_completed, no new send.
    r = client.post("/api/complete", json={"t": tok, "result": {"plan": "starter"}})
    assert r.status_code == 200
    assert r.json()["status"] == "already_completed"
    assert len(fake.calls) == sends_before + 1


def test_api_complete_bad_token_401_and_missing_session_note():
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    client = TestClient(app)
    # Bad token -> 401.
    r = client.post("/api/complete", json={"t": "not.a.jwt", "result": {}})
    assert r.status_code == 401
    # Valid + registered token but session evicted -> 200 note, nothing sent.
    from app.jwt_util import create_handoff_token
    tok = create_handoff_token(s, "9999999999", "sess_ghost", extra_claims={"reason": "x"})
    store.register_token(tok, "9999999999", "sess_ghost", {"reason": "x"})
    r = client.post("/api/complete", json={"t": tok, "result": {"ok": True}})
    assert r.status_code == 200, r.text
    assert "session not found" in r.json().get("note", "")
    assert fake.calls == []


# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------

def test_cors_preflight_post():
    """CORS preflight for POST succeeds (C4)."""
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    client = TestClient(app)
    r = client.options("/api/complete", headers={
        "Origin": "https://app.example.com",
        "Access-Control-Request-Method": "POST",
    })
    assert r.status_code == 200, r.text
    assert "access-control-allow-origin" in {k.lower() for k in r.headers.keys()}
    methods = r.headers.get("access-control-allow-methods", "").upper()
    assert "POST" in methods and "GET" in methods and "OPTIONS" in methods


def test_health():
    from fastapi.testclient import TestClient
    app, store, fake, s, agent_calls = _make_app()
    r = TestClient(app).get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
