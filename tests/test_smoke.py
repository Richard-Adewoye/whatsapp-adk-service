"""Smoke tests — no google-adk required.

Covers: config loading, JWT round-trip, store dedupe/history/tokens, the
Termii client with a mocked httpx transport, webhook dedupe + dispatch with
a stubbed agent, and /api/context happy + error paths.
"""
from __future__ import annotations

import asyncio
import sys
import types

# Ensure the package under test is importable when run from the repo root.
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _stub_agent_module(monkeypatch=None):
    """Replace app.agent with a stub so tests run without google-adk."""
    import app.agent as agent_mod

    stub = types.ModuleType("app.agent")

    calls = {"last_session": None, "last_message": None}

    async def run_agent_turn(session, user_message):
        calls["last_session"] = session
        calls["last_message"] = user_message
        # Simulate the agent deciding to escalate.
        reply = f"Got it: {user_message[:40]}. A human will follow up."
        tool_calls = [{"name": "create_handoff_link", "args": {"reason": "test"}}]
        return reply, tool_calls

    def is_ready():
        return True

    def init_agent(*args, **kwargs):
        return None

    stub.run_agent_turn = run_agent_turn
    stub.is_ready = is_ready
    stub.init_agent = init_agent
    stub.calls = calls
    # Patch the reference inside app.main's import. main.py does
    # `from . import agent as agent_mod`, so the handler resolves `agent_mod`.
    import app.main as main_mod
    main_mod.agent_mod = stub  # type: ignore[assignment]
    return stub


def _set_env():
    os.environ["TERMII_API_KEY"] = "tl_test_key"
    os.environ["JWT_SECRET"] = "test_secret_change_me"
    os.environ["OPENROUTER_API_KEY"] = "sk-or-test"
    os.environ["WEBHOOK_BEARER_TOKEN"] = "secret-bearer"
    os.environ["HANDOFF_BASE_URL"] = "https://app.example.com/handoff"
    os.environ["TERMII_SENDER_ID"] = "NORK"


def test_config_loads():
    _set_env()
    from app.config import get_settings, reset_settings_cache
    reset_settings_cache()
    s = get_settings()
    assert s.termii_api_key == "tl_test_key"
    assert s.jwt_secret == "test_secret_change_me"
    assert s.openrouter_model == "openai/gpt-4o"
    assert s.jwt_ttl_seconds == 900
    assert s.webhook_auth_enabled is True


def test_jwt_round_trip():
    _set_env()
    from app.config import get_settings, reset_settings_cache
    from app.jwt_util import create_handoff_token, verify_handoff_token, build_handoff_url, HandoffTokenError
    reset_settings_cache()
    s = get_settings()
    tok = create_handoff_token(s, "2347069549231", "sess_abc", extra_claims={"reason": "billing"})
    claims = verify_handoff_token(s, tok)
    assert claims["sub"] == "2347069549231"
    assert claims["sid"] == "sess_abc"
    assert claims["reason"] == "billing"
    assert "exp" in claims and "jti" in claims
    url = build_handoff_url(s, tok)
    assert url.startswith("https://app.example.com/handoff?t=")

    # Tampered token must fail.
    try:
        verify_handoff_token(s, tok[:-3] + "aaa")
        assert False, "tampered token should fail"
    except HandoffTokenError:
        pass


def test_store_dedupe_and_history_and_tokens():
    from app.store import SessionStore, TurnRecord
    store = SessionStore(max_history_messages=5)

    assert store.is_duplicate("m1") is False
    assert store.is_duplicate("m1") is True  # second time is a dup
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
    assert sid == sess.session_id
    assert claims["reason"] == "x"
    assert "tok1" in sess.handoff_tokens

    assert store.resolve_token("nope") is None
    stats = store.stats()
    assert stats["sessions"] == 1 and stats["tokens"] == 1 and stats["seen_message_ids"] == 2


def test_termii_client_sends_expected_body(monkeypatch):
    _set_env()
    from app.config import get_settings, reset_settings_cache
    from app.termii import TermiiClient
    reset_settings_cache()
    s = get_settings()

    captured = {}

    class FakeResp:
        status_code = 200
        def json(self):
            return {"code": "ok", "message_id": "xyz"}

    class FakeClient:
        async def post(self, url, json=None):
            captured["url"] = url
            captured["json"] = json
            return FakeResp()
        async def aclose(self):
            pass

    client = TermiiClient(s, client=FakeClient())
    asyncio.run(client.send_whatsapp("2347069549231", "hello"))
    assert captured["url"] == "https://api.termii.com/api/sms/send"
    body = captured["json"]
    assert body["to"] == "2347069549231"
    assert body["from"] == "NORK"
    assert body["sms"] == "hello"
    assert body["channel"] == "whatsapp"
    assert body["type"] == "plain"
    assert body["api_key"] == "tl_test_key"


def test_webhook_dedupe_and_dispatch_and_context():
    _set_env()
    from app.config import get_settings, reset_settings_cache
    from app.store import SessionStore, TurnRecord
    from app.termii import TermiiClient
    from app.main import create_app
    reset_settings_cache()
    s = get_settings()
    store = SessionStore(max_history_messages=10)

    sent = {}

    class FakeResp:
        status_code = 200
        def json(self):
            return {"code": "ok", "message_id": "out_xyz"}

    class FakeClient:
        async def post(self, url, json=None):
            sent.setdefault("calls", []).append(json)
            return FakeResp()
        async def aclose(self):
            pass

    termii = TermiiClient(s, client=FakeClient())
    stub = _stub_agent_module()
    app = create_app(s, store=store, termii=termii, init_adk=False)
    # Re-point after create_app bound the real module.
    app.dependency_overrides = {}

    from fastapi.testclient import TestClient
    client = TestClient(app)

    # Missing auth -> 401
    r = client.post("/webhook/termii", json={"message_id": "m1", "sender": "2347069549231", "message": "hi"})
    assert r.status_code == 401

    headers = {"Authorization": "Bearer secret-bearer"}
    payload = {
        "type": "inbound",
        "id": "8248611476370959318",
        "message_id": "m1",
        "receiver": "12022214836",
        "sender": "2347069549231",
        "message": "I was double-charged on order #1234",
        "received_at": "2020-12-16T10:51:03.000000Z",
        "channel": "whatsapp",
    }
    r = client.post("/webhook/termii", json=payload, headers=headers)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok"
    assert body["phone"] == "2347069549231"
    assert body["reply"].startswith("Got it:")
    assert body["tool_calls"][0]["name"] == "create_handoff_link"
    # Termii was called to send the reply.
    assert sent["calls"] and sent["calls"][0]["sms"].startswith("Got it:")

    # Duplicate message_id -> duplicate, no new agent run / send.
    before = len(sent["calls"])
    r = client.post("/webhook/termii", json=payload, headers=headers)
    assert r.status_code == 200
    assert r.json()["status"] == "duplicate"
    assert len(sent["calls"]) == before  # nothing sent again

    # /api/context without token -> 400
    r = client.get("/api/context")
    assert r.status_code == 400

    # /api/context with bogus token -> 401
    r = client.get("/api/context", params={"t": "not.a.jwt"})
    assert r.status_code == 401

    # Mint a real token via the store path the agent would use.
    from app.jwt_util import create_handoff_token, build_handoff_url
    sess = store.get_or_create_session("2347069549231")
    tok = create_handoff_token(s, sess.phone, sess.session_id, extra_claims={"reason": "billing dispute"})
    store.register_token(tok, sess.phone, sess.session_id, {"reason": "billing dispute", "url": build_handoff_url(s, tok)})

    r = client.get("/api/context", params={"t": tok})
    assert r.status_code == 200, r.text
    ctx = r.json()
    assert ctx["phone"] == "2347069549231"
    assert ctx["session_id"] == sess.session_id
    assert ctx["token_registered"] is True
    roles = [h["role"] for h in ctx["history"]]
    assert "user" in roles and "assistant" in roles
    assert ctx["claims"]["reason"] == "billing dispute"


def test_health():
    _set_env()
    from app.config import get_settings, reset_settings_cache
    from app.store import SessionStore
    from app.termii import TermiiClient
    from app.main import create_app
    reset_settings_cache()
    s = get_settings()
    store = SessionStore()
    termii = TermiiClient(s)
    app = create_app(s, store=store, termii=termii, init_adk=False)
    from fastapi.testclient import TestClient
    r = TestClient(app).get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


if __name__ == "__main__":
    # Allow `python tests/test_smoke.py` without pytest.
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
