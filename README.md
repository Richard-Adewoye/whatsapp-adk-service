# WhatsApp ADK Service

FastAPI service that:

1. Receives **inbound WhatsApp webhooks from Termii** at
   `POST /webhook/termii/<secret>` (or plain `/webhook/termii` when no path
   secret is configured). Raw JSON, parsed defensively — field-name
   fallbacks for `message_id|id`, `sender|from`, `message|text|body`;
   `channel` may be `null` and is never required.
2. **Returns `200 {"status":"accepted"}` immediately** and does the work in
   a FastAPI `BackgroundTask` so Termii never times out.
3. **Dedupes by `message_id`** (Termii re-delivers) with lazy 24h TTL
   eviction on every check.
4. **Ignores non-inbound events** — delivery reports (sender = device id)
   and `{"type": "device_status"}` events never run the agent.
5. Runs a **Google ADK agent per phone-number session** (pinned
   `google-adk==1.10.0`), wired to **OpenRouter**
   (default `google/gemini-2.5-flash`) via the LiteLLM wrapper. A
   **per-phone async lock** serialises two quick messages from the same
   user.
6. **Replies via Termii** — `POST {TERMII_BASE_URL}/api/whatsapp/freeform`
   (WhatsApp Free Form API, replies inside the 24h window).
7. When the agent calls the **`create_handoff_link`** tool, it mints a
   **signed HS256 JWT** (default TTL 1h), registers it, and stashes a
   **pending CTA URL**. The tool itself never sends anything. The webhook
   sends the **reply first, then the CTA message** with the signed link —
   so the user sees the reply, then the link.
8. Exposes **`GET /api/context?t=<token>`** (CORS-enabled, signed-token
   auth only — no bearer header, the web app cannot hold a secret) that
   verifies the JWT, requires it to be registered in the store (else 401),
   and returns the conversation history, session state and `wa_number`.
9. Exposes **`POST /api/complete`** — the web app posts
   `{"t": token, "result": {...}}` after the user finishes the handoff
   screen. Idempotent per token; schedules one wrap-up agent turn whose
   reply is sent back over WhatsApp.

## Architecture

```
Termii WhatsApp ──POST /webhook/termii/<secret>──▶ FastAPI
                                                   │
                                                   ├─ auth: hmac.compare_digest(path secret, WEBHOOK_PATH_SECRET)
                                                   │        (plain route 404s while a secret is set;
                                                   │         optional bearer OFF by default)
                                                   ├─ await request.json() → log "INBOUND RAW: <payload>"
                                                   ├─ ignore type != "inbound" (case-insens.) or sender == DEVICE_ID
                                                   ├─ dedupe by message_id (24h TTL, evicted every check)
                                                   ├─ validate sender + text
                                                   └─ schedule BackgroundTask → return 200 {"status":"accepted"}

[BackgroundTask: process_inbound]
   ├─ acquire per-phone asyncio.Lock   (sequential per user)
   ├─ get/create SessionStore[phone]
   ├─ append user msg to history
   ├─ run ADK agent (LiteLlm → OpenRouter, google-adk==1.10.0)
   │     └─ may call create_handoff_link(reason):
   │           ├─ phone ← tool_context user_id, sid ← tool_context.session.id
   │           ├─ mint JWT (sub=phone, sid=session, exp=3600s, jti)
   │           ├─ register token in store
   │           ├─ store pending_cta_url in session state (tool sends NOTHING)
   │           └─ return {"status":"ok"} to the agent
   ├─ append agent reply + tool calls to history
   ├─ Termii.send_whatsapp(phone, reply)            ← reply FIRST
   │      POST /api/whatsapp/freeform {device_id, phone_number, content, preview_url, api_key}
   └─ Termii.send_whatsapp_cta(phone, body, url)    ← then the CTA link
          (plain text + preview_url=true: Termii has NO URL button type)

Web app ──GET /api/context?t=<token>──▶ verify JWT + require token registered
                                        → SessionStore[phone] → history + state + wa_number
Web app ──POST /api/complete {t, result}──▶ verify + registered + idempotent per jti
                                        → store result/completed_at + system history record
                                        → BackgroundTask: process_completion
                                              ├─ per-phone lock
                                              ├─ agent turn on "SYSTEM: … Result: <json> …"
                                              └─ send wrap-up via Termii (24h-window errors logged, not fatal)
```

## Project layout (all Python under `app/`)

```
whatsapp-adk-service/
├── app/
│   ├── __init__.py
│   ├── config.py     # env-based Settings (singleton) + startup warnings
│   ├── jwt_util.py   # HS256 create/verify handoff tokens, build URL, token_prefix
│   ├── store.py      # in-memory dedupe (TTL eviction every call) + per-phone sessions + token index + locks
│   ├── termii.py     # async Termii WhatsApp Free Form client + send_whatsapp_cta helper
│   ├── agent.py      # ADK Agent + LiteLlm(OpenRouter) + create_handoff_link tool
│   └── main.py       # FastAPI: /health, webhooks, /api/context, /api/complete
├── tests/
│   └── test_smoke.py # JWT, dedupe+TTL, webhook, ignores, path secret, context, complete, CORS, Termii client
├── requirements.txt  # google-adk==1.10.0 (pinned), plain uvicorn, no gunicorn
├── .python-version   # 3.12.3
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
# edit .env: set TERMII_API_KEY, TERMII_BASE_URL, TERMII_DEVICE_ID,
#            JWT_SECRET, OPENROUTER_API_KEY, HANDOFF_BASE_URL,
#            WEBHOOK_PATH_SECRET, WHATSAPP_BUSINESS_NUMBER, CORS_ORIGINS
./run.sh                      # uvicorn on :8000
# or: uvicorn app.main:app --reload
```

### Environment variables

| Var | Required | Why |
|-----|----------|-----|
| `TERMII_API_KEY` | yes | Auth for Termii sends. Startup warns if empty. |
| `TERMII_BASE_URL` | yes | Per-account Termii base URL (e.g. `https://api.termii.com`). **No default** — startup warns if empty. |
| `TERMII_DEVICE_ID` | yes | WhatsApp device id from the Termii dashboard; free-form sends are addressed to a device. Startup warns if empty. |
| `OPENROUTER_API_KEY` | yes (for agent) | LiteLLM → OpenRouter. Startup warns if empty. |
| `OPENROUTER_MODEL` | optional | Default `google/gemini-2.5-flash`. |
| `JWT_SECRET` | yes (for handoff) | Sign handoff JWTs. `openssl rand -hex 32`. Startup warns if empty. |
| `JWT_TTL_SECONDS` | optional | Handoff link lifetime. Default `3600` (1 hour). |
| `HANDOFF_BASE_URL` | yes (for handoff) | Where the CTA link points (your web app handoff screen). |
| `CORS_ORIGINS` | optional | Comma-separated allowed origins for `/api/context` + `/api/complete`. Default `*`. |
| `WEBHOOK_PATH_SECRET` | recommended | Path secret in the webhook URL: `/webhook/termii/<secret>`. `openssl rand -hex 32`. While empty the plain route works; once set, the plain route 404s. |
| `WHATSAPP_BUSINESS_NUMBER` | optional | Public WhatsApp business number, returned as `wa_number` (digits only) by `/api/context`. |
| `WEBHOOK_BEARER_TOKEN` | optional | Bearer auth for the webhook header — OFF by default (Termii does not send custom headers). |

Everything else has sensible defaults (see `.env.example`).

## Endpoints

### `GET /health`
```json
{"status":"ok","adk_ready":true,"store":{"sessions":0,"seen_message_ids":0,"tokens":0,"phone_locks":0}}
```

### Webhook

* `POST /webhook/termii/{secret}` — primary route. The `{secret}` path
  segment is compared with `WEBHOOK_PATH_SECRET` via
  `hmac.compare_digest`; mismatch → `401`. Register the URL in Termii as
  `https://<your-domain>/webhook/termii/<your-secret>`.
* `POST /webhook/termii` — plain route, **works only while
  `WEBHOOK_PATH_SECRET` is empty**; once a secret is set this route returns
  `404` so only the secret URL is live.
* `Authorization: Bearer <token>` is checked **only** if
  `WEBHOOK_BEARER_TOKEN` is set (off by default — Termii webhooks do not
  send custom headers).

Body — raw JSON, parsed defensively. Accepted field names:
```json
{
  "type": "inbound",
  "message_id": "3905204342778053556",   // or "id"
  "sender": "2347069549231",             // or "from" — the customer's number
  "message": "I want to see my plan",    // or "text" or "body"
  "channel": null                        // may be null — never required
}
```
The same webhook also delivers delivery reports (sender = device id) and
`{"type": "device_status", ...}` events — both are ignored
(`200 {"status":"ignored"}`) and never run the agent. The full raw payload
is logged at INFO with the prefix `INBOUND RAW:`.

Responses (200, always fast):
- `{"status":"accepted","message_id":"…"}` — queued for background processing.
- `{"status":"ignored","reason":"type=delivery_report"}` / `"own device"` / `"no sender"` / `"empty message"`.
- `{"status":"duplicate","message_id":"…"}` — already seen (24h TTL).

### `GET /api/context?t=<token>` (CORS-enabled)

Protected **only** by the signed token — no bearer header required (the
web app cannot hold a secret). Verifies the JWT signature + claims, **then
requires the token to be registered in the store** (a valid signature alone
is NOT enough — 401 if not registered). On success:
```json
{
  "status": "ok",
  "phone": "2347069549231",
  "session_id": "sess_…",
  "claims": {"sub": "2347069549231", "sid": "sess_…", "exp": 1734267653, "jti": "…", "reason": "…"},
  "history": [
    {"role": "user", "content": "I want to see my plan", "timestamp": 1734266753, "tool_name": null, "tool_args": null, "tool_result": null, "meta": {"message_id": "…", "channel": null}},
    {"role": "assistant", "content": "Got it — tap the link below to continue.", "timestamp": 1734266760, "tool_name": null, "tool_args": null, "tool_result": null, "meta": {"tool_calls": [{"name": "create_handoff_link", "args": {"reason": "…"}}], "adk_error": null}},
    {"role": "tool", "content": "", "timestamp": 1734266760, "tool_name": "create_handoff_link", "tool_args": {"reason": "…"}, "tool_result": null, "meta": {}}
  ],
  "state": {"last_handoff_url": "https://app.example.com/handoff?t=…", "handoff_reason": "…"},
  "wa_number": "2348000000000",
  "created_at": 1734266753,
  "updated_at": 1734266760
}
```
- Missing `t` → `400`. Bad/expired/invalid signature, or
  valid-but-unregistered token → `401`.
- Valid + registered, but session evicted by a restart → `200` with
  `history: []`.

Tokens are never logged in full — only the first 8 chars.

### `POST /api/complete`

Body: `{"t": "<token>", "result": {...}}` (JSON). Auth: the token must
verify AND be registered (else `401`). Behaviour:
- Token valid, session missing → `200 {"status":"ok","note":"session not found"}`,
  nothing sent.
- This token's `jti` already completed → `200 {"status":"already_completed"}`,
  nothing sent (idempotent).
- Otherwise: stores `result` + `completed_at` in the session state, appends
  a `role:"system"` history record, schedules a background agent turn on
  `SYSTEM: the user just finished the web app step. Result: <json>. Send a
  short wrap-up message and the next step.` and returns
  `200 {"status":"accepted"}`. The wrap-up reply is sent over WhatsApp; if
  Termii rejects it (e.g. the 24h window expired) the error is logged and
  the worker continues.

## The `create_handoff_link` tool

Defined in `app/agent.py`. The ADK agent calls it when the user is ready to
continue in the web app. It:

1. Reads the phone from the ToolContext user id (we pass the phone as the
   ADK `user_id`) and the session id from `session.id` — verified against
   the pinned `google-adk==1.10.0` source, where `ToolContext` reaches both
   via `_invocation_context`.
2. Mints an HS256 JWT (`sub=phone`, `sid=session`, `exp` = `JWT_TTL_SECONDS`
   default 3600s, `jti`).
3. Registers the token in `SessionStore` so `/api/context` and
   `/api/complete` can resolve it.
4. Stores `pending_cta_url` in the session state. It does **NOT** send the
   CTA itself.
5. Returns `{"status": "ok"}` to the agent — the URL never leaks into the
   model's reply.

The webhook's background worker pops `pending_cta_url` **after** sending
the agent's text reply, so the user sees the reply first, then the link.
The system prompt tells the agent to call the tool at most once per
conversation (unless the user asks for a new link) and to tell the user to
tap the link that follows.

## Deploying on Render

Create a **Web Service** with:

- **Runtime:** Python (`.python-version` pins 3.12.3)
- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- **Health check path:** `/health`

Set the environment variables (see the table above). Then point Termii's
WhatsApp webhook at:

```
https://<your-render-domain>/webhook/termii/<WEBHOOK_PATH_SECRET>
```

Note: the store is in-memory — a Render deploy/restart evicts sessions and
registered tokens (users who were mid-handoff will get 401s from
`/api/context`). Swap `SessionStore` for Redis/Postgres to survive
restarts.

## Testing

```bash
pip install pytest httpx
python -m pytest tests/ -q
```
The 20 smoke tests do NOT require `google-adk` and make no network calls:
the agent module is stubbed and Termii is a fake httpx client. They cover
JWT round-trip (+ 3600s default TTL), dedupe + TTL eviction, the webhook
200-immediate contract, delivery-report / device_status / own-device
ignores, `channel: null` acceptance, path-secret 401 + plain-route 404,
`/api/context` 401 paths (with no bearer header) and `wa_number`,
`/api/complete` accepted → already_completed + session-missing note, CORS
preflight for POST, the Termii freeform payload shape, the `code != "ok"`
rejection, `send_whatsapp_cta` preview_url/URL inclusion, and CTA-after-reply
ordering.

## Notes & extensions

- **Termii send API**: WhatsApp Free Form
  (`POST /api/whatsapp/freeform`, body `{device_id, phone_number, content,
  preview_url, api_key}`, success `{"code":"ok","message_id":"sig_…"}`).
  Termii has **no URL/CTA button type** (interactive messages support only
  reply buttons and lists), so links go out as plain text with
  `preview_url: true`. No undocumented field names are used.
- **Storage** is in-memory. To survive restarts, swap `SessionStore` for a
  Redis/Postgres-backed implementation with the same interface.
- **ADK is imported lazily** so the service boots and `/api/context` keeps
  working even if `google-adk` isn't installed; the webhook returns a
  graceful "warming up" reply until the agent is ready.
- **Product placeholders**: `SYSTEM_PROMPT` in `app/agent.py` still carries
  bracketed `[PRODUCT NAME — one-line description]` / `[qualify the user,
  …]` / `[see their personalised plan / complete the next step]`
  placeholders — replace them with your real product copy before going live.
