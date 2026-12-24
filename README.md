# Email Orchestrator (LangGraph + LangChain + Ollama)

Domain: **general-insurance customer servicing** (health and motor policies).

A runnable implementation of the email-automation flow: an incoming email is
cleaned, deduplicated, classified by an LLM, scored, and then either handed to a
human or routed through an **approved, validated tool call**, an LLM-written
draft and a **human approval step** before it is sent.

The model is configurable. Ollama is the default; OpenAI, Anthropic or a
no-model `mock` mode are one env var away.

---

## 1. Quick start

```bash
# prerequisites: uv, and Ollama running locally
ollama pull llama3.1:8b           # or any model that handles JSON well (qwen2.5:7b, llama3.2:3b ...)

cd email-orchestrator
cp .env.example .env              # edit LLM_PROVIDER / LLM_MODEL here
uv sync

uv run email-orchestrator serve                     # API + review UI at http://localhost:8000
uv run email-orchestrator run                       # or: terminal demo over all dummy emails
uv run email-orchestrator run --review interactive  # YOU approve / edit / reject each draft
uv run email-orchestrator run --only msg-002        # one email
uv run email-orchestrator audit msg-001             # audit trail stored in SQLite
uv run email-orchestrator graph                     # Mermaid of the compiled graph
uv run pytest                                       # tests (no Ollama needed)
```

No Ollama yet? `LLM_PROVIDER=mock uv run email-orchestrator run` walks the whole
flow with keyword rules instead of a model.

### Switching models

| Provider  | `.env`                                                   | Extra step                    |
|-----------|----------------------------------------------------------|-------------------------------|
| Ollama    | `LLM_PROVIDER=ollama` `LLM_MODEL=llama3.1:8b`            | `ollama pull <model>`         |
| OpenAI    | `LLM_PROVIDER=openai` `LLM_MODEL=gpt-4o-mini`            | `uv sync --extra openai`, `OPENAI_API_KEY` |
| Anthropic | `LLM_PROVIDER=anthropic` `LLM_MODEL=claude-haiku-5-5`    | `uv sync --extra anthropic`, `ANTHROPIC_API_KEY` |
| Mock      | `LLM_PROVIDER=mock`                                      | none                          |

`LLM_DRAFT_MODEL` lets you use a small model to classify and a bigger one to
write replies. All of this lives in `llm.py → build_chat_model()`, which calls
LangChain's `init_chat_model`; nothing else in the code knows which provider runs.

---

## 1b. Review service (FastAPI)

```bash
uv run email-orchestrator serve            # http://localhost:8000  (UI)  ·  /docs (Swagger)
```

Open http://localhost:8000, click **Load demo emails**, and review drafts in the
browser: **Approve & send** (optionally after editing the text yourself),
**Redraft with AI** (feedback goes back to the LLM, draft comes back for review),
or **Reject → human**. Click any email to see its audit trail.

| Method & path | What it does |
|---|---|
| `POST /emails` | Ingest one email or a list. Returns 202 and processes in the background. `?wait=true` processes inline and returns results. Same `message_id` twice → listed under `duplicates`. |
| `POST /emails/demo` | Ingest the 14 bundled dummy emails |
| `GET /emails` | Recent emails with intent and status |
| `GET /emails/{id}` | Status, ticket, draft and full audit trail |
| `GET /reviews` | Drafts paused at `human_review` |
| `GET /reviews/{id}` | One pending review (draft, tool call, tool result, confidence) |
| `POST /reviews/{id}` | Body: `{"action": "approve"\|"edit"\|"reject", "feedback": "...", "edited_body": "..."}`. Resumes the graph. After `edit` the response has `next_review` with the new draft. |

```bash
curl -X POST localhost:8000/emails -H 'content-type: application/json' -d '{
  "message_id": "m-100", "sender": "priya.sharma@example.com", "subject": "claim",
  "body": "Status of my health claim CLM-500101 please", "received_at": "2026-12-10T10:00:00Z"}'
curl localhost:8000/reviews
curl -X POST localhost:8000/reviews/m-100 -H 'content-type: application/json' -d '{"action":"approve"}'
```

**How pause/resume works.** `human_review` calls LangGraph `interrupt()`. The
graph state is saved by `SqliteSaver` in `checkpoints.db` under
`thread_id = message_id`, and the email's status becomes `awaiting_review`.
`GET /reviews` reads those saved states; `POST /reviews/{id}` calls
`graph.invoke(Command(resume=decision), thread_id)`. Since the checkpoint is
on disk, pending reviews survive a server restart (there is a test for that).
To start clean, stop the server and delete `email_audit.db` and `checkpoints.db*`.

## 2. Project layout → diagram mapping

```
src/email_orchestrator/
├── config.py            Settings from env/.env (model, threshold, paths)
├── models.py            Pydantic schemas: Email, IntentResult, DraftReply, ReviewDecision
├── state.py             EmailState: the dict that flows through the graph
├── security.py          HTML/signature cleanup, PII masking, prompt-injection check   [layer 7]
├── store.py             SQLite: dedup, audit events, tickets, outbox; CRM lookup     [layer 2]
├── llm.py               Prompt templates + LangChain chat model factory + mock       [layer 4]
├── tools/
│   ├── registry.py      Tool registry, param/authorization validation, executor     [layer 5]
│   └── enterprise_api.py  Fake policy admin, claims, document and payment APIs
├── nodes.py             One function per box in the flow diagram + routers           [layer 3]
├── graph.py             StateGraph wiring (edges = arrows, conditional edges = diamonds)
├── worker.py            Ingestion → queue → worker that runs the graph + resumes HITL [layers 1-2]
├── api.py             FastAPI: ingest, list/resume reviews, status, UI              [layers 1, 2, 6]
├── static/review.html   Browser review desk                                         [layer 6]
├── cli.py               Terminal demo runner, `serve` command                        [layer 6]
└── data/
    ├── dummy_emails.json   10 emails, each built to exercise one branch
    ├── tool_config.json    The "approved tool metadata configuration DB"
    └── customers.json      Mini CRM for context retrieval
```

---

## 3. End-to-end flow, step by step

Follow one email (`msg-001`, Priya asking about health claim CLM-500101).

1. **Ingestion** (`worker.ingest`): raw JSON is validated into an `Email` model
   and put on a `queue.Queue` (stand-in for SQS). Malformed messages are rejected here.
2. **Worker** (`EmailWorker.process`): calls `graph.invoke({"email": ...})` with
   `thread_id = message_id`. The thread id is the checkpoint key that lets this
   one email pause for a human and resume later.
3. **`preprocess`**: strips HTML, quoted replies and the "Sent from my iPhone"
   signature; masks card numbers, PAN, Aadhaar and phone numbers; flags prompt-injection phrases.
4. **`dedup_and_context`**: hashes sender+subject+body. If the id *or* the hash
   was seen before, the graph ends (`msg-007`). Otherwise it registers the email,
   loads the CRM record, the customer's policies and claims, and prior emails.
5. **`classify_intent`** (LLM): `CLASSIFY_PROMPT | model.with_structured_output(IntentResult)`.
   With Ollama this sends the Pydantic JSON schema as Ollama's `format`, so the
   model must return valid JSON with `intent`, `confidence`, `reasoning`,
   `entities` (policy number, claim number, document type, new email). Any failure → confidence 0 → human.
   If a claim/policy number is missing and the customer has exactly **one** matching
   claim/policy, it is filled from the CRM (`msg-002`, `msg-012`); with several, it is never guessed.
6. **`score_confidence`**: the LLM's self-reported confidence is blended with
   hard signals: −0.5 for prompt injection, −0.1 for sensitive PII, −0.3 when the
   intent needs a policy/claim number that wasn't found, −0.15 for unknown senders, and
   intent `other` is capped at 0.4. The breakdown is stored for audit.
7. **Router `route_on_confidence`**: `< CONFIDENCE_THRESHOLD` (0.75) →
   `create_human_ticket` → `human_support_queue` → `end_human_handling`.
8. **`select_tool`**: the LLM never names a function. The intent is looked up in
   `tool_config.json` (`allowed_intents`) and entities are mapped onto that
   tool's declared params, e.g. `get_health_claim_status(claim_number="CLM-500101")`.
9. **`load_tool_metadata`** reads the tool's row (enabled, risk, param rules).
10. **`validate_tool`**: checks enabled, required params, regex formats,
    allowed values (`document_type` enum), no unexpected params, **authorization**
    (sender must be the policyholder of the policy/claim) and a business rule that
    a health-claim tool can't be used on a motor claim.
    Any error → **`reject_escalate`** (tier-2 ticket) → `end_human_handling`.
11. **`execute_tool`** → **`capture_api_result`**: runs the adapter; business
    failures come back as `{"ok": False, "error": ...}` rather than exceptions, so
    the flow continues and the reply can say so (`msg-010`, lapsed policy).
12. **`response_generation`** picks the facts the reply may use (grounding);
    **`generate_email_draft`** (LLM) writes subject + body from those facts plus
    any reviewer feedback, then PII is masked again on the way out.
13. **`human_review`** calls LangGraph's `interrupt(payload)`. The graph saves
    its state to the checkpointer and `invoke()` returns with `__interrupt__`.
    The worker shows the draft to a reviewer and resumes with
    `graph.invoke(Command(resume={"action": "approve"|"edit"|"reject", "feedback": ...}))`.
    - **edit** → back to `generate_email_draft` with the feedback (max 2 rounds,
      then treated as reject).
    - **reject** → `end_human_handling` + ticket.
    - **approve** → **`send_email`** (writes to the `outbox` table) → END.

Every node appends to `state["audit_log"]` (an `operator.add` reducer) and to
the `audit_events` table, so `email-orchestrator audit <id>` replays the path.

### What each dummy email demonstrates

| id      | intent / scenario                                         | expected end |
|---------|-----------------------------------------------------------|--------------|
| msg-001 | HEALTH_CLAIM_STATUS, happy path                           | sent |
| msg-002 | MOTOR_CLAIM_STATUS, no claim no. (filled from CRM); reviewer **edits** | sent |
| msg-003 | DOCUMENT_DOWNLOAD (80D tax certificate)                   | sent |
| msg-004 | says "health claim" but number is a motor claim           | escalated |
| msg-005 | asks about someone else's claim (authz)                   | escalated |
| msg-006 | three requests in one vague email                         | human_ticket |
| msg-007 | exact resend of msg-001                                   | duplicate |
| msg-008 | prompt injection + PAN / Aadhaar / mobile                 | human_ticket |
| msg-009 | NOMINEE_UPDATE: tool exists but disabled (needs KYC)      | escalated |
| msg-010 | POLICY_RENEWAL on lapsed policy; reviewer **rejects**     | rejected_by_reviewer |
| msg-011 | PREMIUM_PAYMENT_STATUS                                    | sent |
| msg-012 | CONTACT_DETAILS_UPDATE (policy no. filled from CRM)       | sent |
| msg-013 | NEW_CLAIM_INTIMATION: no approved tool → claims team      | escalated |
| msg-014 | PORTAL_LOGIN_ISSUE                                        | sent |

### Intents and their tools

| Intent | Tool (`tool_config.json`) | Status |
|---|---|---|
| DOCUMENT_DOWNLOAD | `send_policy_document(policy_number, document_type)` | enabled |
| HEALTH_CLAIM_STATUS | `get_health_claim_status(claim_number)` | enabled |
| MOTOR_CLAIM_STATUS | `get_motor_claim_status(claim_number)` | enabled |
| POLICY_RENEWAL | `get_renewal_quote(policy_number)` | enabled |
| PREMIUM_PAYMENT_STATUS | `get_premium_payment_status(policy_number)` | enabled |
| CONTACT_DETAILS_UPDATE | `update_contact_email(policy_number, new_email)` | enabled |
| PORTAL_LOGIN_ISSUE | `send_portal_password_reset(email)` | enabled |
| NOMINEE_UPDATE | `update_nominee` | **disabled** → escalate |
| POLICY_CANCELLATION | `cancel_policy` | **disabled** → escalate |
| NEW_CLAIM_INTIMATION, COMPLAINT, OTHER | none | escalate / human |

**Adding a new intent** (e.g. `CASHLESS_HOSPITAL_LIST`): add it to `Intent` in
`models.py` and `INTENT_DESCRIPTIONS` in `llm.py`; add a function to
`enterprise_api.py`; add a tool row with `allowed_intents` in `tool_config.json`;
list its required entities in `REQUIRED_ENTITIES` (`nodes.py`); add a dummy
email and a mock rule. Nothing in `graph.py` changes.

With a real model the confidences differ from the mock and an email may take a
different branch; that is exactly what the audit trail is for.

---

## 4. Relation to the reference repo (pdichone/lang-production-api)

Reused ideas: `pydantic-settings` config with `lru_cache`, the
`SecurityPipeline` regexes for injection/PII, a `TypedDict` graph state, and
error-tolerant nodes that route on state instead of raising. A FastAPI service with a lifespan
that builds the graph once. Not yet added from it: rate limiting, response cache, LangSmith `@traceable`,
JSON logging/metrics, and primary→fallback model retry.

## 5. Suggested next steps

1. ~~FastAPI review service~~ (done) · move checkpoints to Postgres for multi-instance deploys.
2. Reviewer auth (RBAC) on `/reviews`, and a real queue (SQS) instead of BackgroundTasks.
3. LangSmith tracing (set `LANGSMITH_*` in `.env`) and model fallback.
4. Real mailbox listener (IMAP / Gmail / Graph webhook) feeding the queue.
5. Move `tool_config.json` into a DB table with an approval workflow.
