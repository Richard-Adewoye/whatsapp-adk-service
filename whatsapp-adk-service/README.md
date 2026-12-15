# WhatsApp ADK Service

FastAPI service that:

1. Receives **inbound WhatsApp webhooks from Termii** (payload per
   https://developers.termii.com/incoming).
2. **Dedupes by `message_id`** (Termii re-delivers).
3. Runs a **Google ADK agent per phone-number session**, wired to
   **OpenRouter** (`openai/gpt-4o`) via the LiteLLM wrapper.
4. **Replies via Termii** (`POST /api/sms/send`, `channel=whatsapp`).
5. When the agent calls the **`create_handoff_link`** tool, mints a
   **signed HS256 JWT**, registers it, and sends the customer a WhatsApp
   **CTA message** containing the link to your web app.
6. Exposes **`GET /api/context?t=<token>`** that verifies the token and
   returns the conversation history + session state for that phone.

## Architecture

```
Termii WhatsApp ──POST /webhook/termii──▶ FastAPI
                                          │
                                          ├─ dedupe by message_id
                                          ├─ get/create SessionStore[phone]
                                          ├─ append user msg to history
                                          ├─ run ADK agent (LiteLlm → OpenRouter)
                                          │     └─ may call create_handoff_link:
                                          │           ├─ mint JWT (sub=phone, sid=session)
                                          │           ├─ register token in store
                                          │           ├─ Termii.send_whatsapp(phone, CTA+link)
                                          │           └─ return url to agent
                                          ├─ append agent reply to history
                                          └─ Termii.send_whatsapp(phone, reply)

Web app ──GET /api/context?t=<token>──▶ verify JWT → SessionStore[phone] → history + state
```

## Project layout

```
whatsapp-adk-service/
├── app/
│   ├── __init__.py
│   ├── config.py     # env-based Settings (singleton)
│   ├── jwt_util.py   # HS256 create/verify handoff tokens, build URL
│   ├── store.py      # in-memory dedupe + per-phone sessions + token index
│   ├── termii.py     # async Termii WhatsApp send client
│   ├── agent.py      # ADK Agent + LiteLlm(OpenRouter) + create_handoff_link tool
│   └── main.py       # FastAPI: /health, /webhook/termii, /api/context
├── tests/
│   └── test_smoke.py # syntax, JWT, store, webhook, /api/context
├── requirements.txt
├── .env.example
├── .gitignore
├── run.sh
└── README.md
```

## Setup

```bash
cd whatsapp-adk-service
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env: set TERMII_API_KEY, JWT_SECRET, OPENROUTER_API_KEY,
#            WEBHOOK_BEARER_TOKEN, HANDOFF_BASE_URL, TERMII_SENDER_ID
./run.sh                      # uvicorn on :8000
# or: uvicorn app.main:app --reload
```

### Required env vars

| Var | Why |
|-----|-----|
| `TERMII_API_KEY` | Send WhatsApp replies + CTA links. |
| `JWT_SECRET`     | Sign handoff JWTs. `openssl rand -hex 32`. |
| `OPENROUTER_API_KEY` | LiteLLM → OpenRouter. |
| `WEBHOOK_BEARER_TOKEN` | Auth the inbound webhook. |
| `HANDOFF_BASE_URL` | Where the CTA link points (your web app). |
| `TERMII_SENDER_ID` | WhatsApp sender ID / device name (3-11 chars). |

Everything else has sensible defaults (see `.env.example`).

## Endpoints

### `GET /health`
```json
{"status":"ok","adk_ready":true,"store":{"sessions":0,"seen_message_ids":0,"tokens":0}}
```

### `POST /webhook/termii`
Auth: `Authorization: Bearer <WEBHOOK_BEARER_TOKEN>`.

Body (Termii inbound — extra fields ignored):
```json
{
  "type": "inbound",
  "id": "8248611476370959318",
  "message_id": "3905204342778053556",
  "receiver": "12022214836",
  "sender": "2347069549231",
  "message": "I was double-charged on order #1234",
  "received_at": "2020-12-16T10:51:03.000000Z",
  "channel": "whatsapp"
}
```
Response (200):
```json
{
  "status": "ok",
  "session_id": "sess_…",
  "phone": "2347069549231",
  "reply": "Sorry about that. I've sent you a secure link to continue with a human agent.",
  "tool_calls": [{"name": "create_handoff_link", "args": {"reason": "billing dispute order #1234"}}],
  "send": {"ok": true, "error": null, "result": {"code": "ok", "message_id": "…"}},
  "adk_error": null
}
```
Duplicate `message_id` → `{"status":"duplicate","message_id":"…"}` (200, no agent run).

### `GET /api/context?t=<token>`
Verifies the JWT, resolves it to a session, returns history + state:
```json
{
  "status": "ok",
  "phone": "2347069549231",
  "session_id": "sess_…",
  "claims": {"sub": "2347069549231", "sid": "sess_…", "exp": 1734267653, "reason": "…"},
  "token_registered": true,
  "history": [
    {"role": "user",      "content": "I was double-charged…", "timestamp": 1734266753, "tool_name": null, "tool_args": null, "tool_result": null, "meta": {"message_id": "…", "channel": "whatsapp"}},
    {"role": "assistant", "content": "Sorry about that…",     "timestamp": 1734266760, "tool_name": null, "tool_args": null, "tool_result": null, "meta": {"tool_calls": [{"name": "create_handoff_link", "args": {"reason": "…"}}], "adk_error": null}},
    {"role": "tool",      "content": "",                       "timestamp": 1734266760, "tool_name": "create_handoff_link", "tool_args": {"reason": "…"}}
  ],
  "state": {"last_handoff_url": "https://app.example.com/handoff?t=…", "handoff_reason": "…"},
  "created_at": 1734266753,
  "updated_at": 1734266760
}
```
Invalid/expired token → `401`. Valid token but session evicted → `200` with `history: []`.

## The `create_handoff_link` tool

Defined in `app/agent.py`. The ADK agent calls it when a human handoff is
warranted. It:

1. Reads `phone_number` + `session_id` from the ADK `tool_context.state`
   (seeded from the per-phone session).
2. Mints an HS256 JWT (`sub=phone`, `sid=session`, 15-min `exp`, `jti`).
3. Registers the token in `SessionStore` so `/api/context` can resolve it.
4. Sends the WhatsApp CTA message with the signed link via Termii.
5. Writes `last_handoff_url`/`handoff_reason` into both ADK state and the
   store session.
6. Returns `{status, url, token, sent_to, send_result}` to the agent.

## Testing

```bash
pip install pytest pytest-asyncio httpx
pytest -q
```
The smoke test does NOT require `google-adk` to be installed: it exercises
config, JWT round-trip, store dedupe/history/tokens, the Termii client with
a mocked httpx transport, and the `/api/context` flow with a stubbed agent.

## Notes & extensions

- **Storage** is in-memory (per the chosen design). To survive restarts,
  swap `SessionStore` for a Redis/Postgres-backed implementation with the
  same interface.
- **ADK is imported lazily** so the service boots and `/api/context` keeps
  working even if `google-adk` isn't installed; the webhook returns a
  graceful "warming up" reply until the agent is ready.
- **OpenRouter** is selected by setting `OPENROUTER_MODEL` (default
  `openai/gpt-4o`). LiteLLM reads the key from `OPENROUTER_API_KEY`.
- The `reason` arg on `create_handoff_link` is embedded in the JWT claims so
  the receiving web app can pre-fill the handoff context.
