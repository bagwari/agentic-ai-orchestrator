# End-to-end walkthrough: one email, every step

This follows **msg-001** (Priya asks about health claim CLM-500101) from the
HTTP request to the sent reply. The audit lines quoted below are real output
from running the service (mock model; with Ollama only the LLM text and
confidence values change).

```
POST /emails ─► api.ingest_emails ─► BackgroundTasks ─► graph.invoke(thread_id=msg-001)
   preprocess → dedup_and_context → classify_intent(LLM) → score_confidence ─high─►
   select_tool → load_tool_metadata → validate_tool ─valid─► execute_tool →
   capture_api_result → response_generation → generate_email_draft(LLM) →
   human_review ── interrupt() ── state saved in checkpoints.db ── STOP
GET /reviews  ─► reads the saved state
POST /reviews/msg-001 {"action":"approve"} ─► graph.invoke(Command(resume=...))
   human_review (re-runs, interrupt() now returns the decision) ─approve─► send_email ─► END
```

---

## 0. Startup: `api.py → lifespan()`

* Opens `checkpoints.db` and wraps it in LangGraph's `SqliteSaver`.
* `graph.py → build_graph(saver)` adds 17 nodes and their edges, then
  `compile(checkpointer=saver)`. The compiled graph is built once and kept on
  `app.state.graph`.
* Nothing touches the LLM yet. `llm.py → get_llm_service()` is lazy and cached;
  on first use it reads `.env` (`config.py → Settings`) and builds the chat model
  with `init_chat_model(LLM_MODEL, model_provider=LLM_PROVIDER)`. That is the only
  place where "Ollama vs OpenAI vs Anthropic" is decided.

## 1. Ingestion: `POST /emails` → `api.ingest_emails()`

```json
{"message_id": "msg-001", "sender": "priya.sharma@example.com",
 "subject": "Status of my health claim",
 "body": "Hello,\nMy father was hospitalised ... claim CLM-500101. ...\n--\nSent from my iPhone",
 "received_at": "2026-12-10T09:00:00Z"}
```

1. FastAPI validates the body against `models.Email` (Pydantic). A missing field → 422.
2. Transport-level dedup: if `msg-001` already exists in the `emails` table, it is
   returned under `duplicates` and the graph is never called.
3. The id goes into `app.state.in_flight` and `_run_new_email` is scheduled with
   `BackgroundTasks`. The client immediately gets `202 {"accepted": ["msg-001"]}`.
   (With `?wait=true` it runs inline instead.)
4. `_run_new_email` calls
   `graph.invoke({"email": email.model_dump()}, {"configurable": {"thread_id": "msg-001"}})`.
   **`thread_id` is the key of everything that follows**: the checkpointer stores
   this email's state under it, and the review endpoints find it by it.

## 2. The state object: `state.py → EmailState`

A `TypedDict` that every node reads from and writes to. A node returns only the
keys it changed; LangGraph merges them. `audit_log` has an `operator.add`
reducer, so each node *appends* an entry instead of replacing the list. After
every node, the checkpointer saves a snapshot of this dict.

Start: `{"email": {...}}`

## 3. The nodes (all in `nodes.py`)

Each node also calls `_audit()`, which writes to `audit_events` in
`email_audit.db` (`store.py → AuditStore`) and appends to `state["audit_log"]`.

### 3.1 `preprocess`
`security.clean_email_body` strips HTML, `>` quoted replies and the
"-- Sent from my iPhone" signature. `security.detect_injection` checks for
"ignore previous instructions"-style text. `security.mask_pii` replaces card,
PAN, Aadhaar and phone numbers **before** anything reaches the LLM.

```
preprocess  {"flags": [], "chars": 155}
```
State +: `clean_body`, `security_flags: []`, `revision: 0`

### 3.2 `dedup_and_context`
Content hash of sender + subject + clean body (`store.content_hash`). If the id
or hash is known → `status="duplicate"` and the router `route_after_dedup`
sends the graph to END (that is what happens to msg-007). Otherwise:
`register_email` (row status `processing`), `lookup_customer` (CRM JSON),
`enterprise_api.policies_for/claims_for` (policy admin + claims systems), and
prior emails from the same sender.

```
dedup_and_context  {"duplicate": false, "customer": "C-001", "prior_emails": 0}
```
State +: `customer = {name: "Priya Sharma", policies: [HLT-100234], claims: [CLM-500101 health under_review]}`, `history: []`

### 3.3 `classify_intent` (LLM call #1)
Builds a context line from the customer record and calls
`llm.LangChainLLMService.classify()`:

```python
CLASSIFY_PROMPT | chat_model.with_structured_output(IntentResult)
```

`CLASSIFY_PROMPT` lists the 12 insurance intents (`INTENT_DESCRIPTIONS`) and the
entity formats. `with_structured_output(IntentResult)` sends the Pydantic JSON
schema to the model (for Ollama it becomes the request's `format` field), so
the reply is parsed straight into:

```json
{"intent": "HEALTH_CLAIM_STATUS", "confidence": 0.92,
 "reasoning": "...", "entities": {"claim_number": "CLM-500101"}}
```

If the model errors or returns invalid JSON, the node gets
`intent="OTHER", confidence=0` → it will go to a human. Then
`_enrich_from_context` fills a missing claim/policy number **only** if the
customer has exactly one candidate (here nothing needed filling).

```
classify_intent  {"intent": "HEALTH_CLAIM_STATUS", "llm_confidence": 0.92,
                  "entities": {"claim_number": "CLM-500101"}, "filled_from_crm": []}
```

### 3.4 `score_confidence` → router `route_on_confidence`
Starts from the LLM's confidence and applies deterministic penalties:
−0.5 prompt injection, −0.1 sensitive PII, −0.3 if a required entity
(`REQUIRED_ENTITIES`) is missing, −0.15 unknown sender, cap at 0.4 for `OTHER`.

```
score_confidence  {"final": 0.92, "breakdown": {"llm_confidence": 0.92}}
```
0.92 ≥ `CONFIDENCE_THRESHOLD` (0.75) → **high** → `select_tool`.
(Below it: `create_human_ticket` → `human_support_queue` → `end_human_handling`.)

### 3.5 `select_tool`
`tools/registry.select_tool_for_intent("HEALTH_CLAIM_STATUS")` scans
`data/tool_config.json` for a tool whose `allowed_intents` contains it, then
`build_params` copies only the parameters that tool declares from the entities.
**The LLM never chooses a function name.**

```
select_tool  {"tool_call": {"tool_name": "get_health_claim_status",
              "params": {"claim_number": "CLM-500101"}}}
```

### 3.6 `load_tool_metadata`
Reads the tool's row from the config "DB": enabled, risk, param rules,
`requires_ownership`, `claim_type: "health"`.
```
load_tool_metadata  {"found": true, "risk": "low", "enabled": true}
```

### 3.7 `validate_tool` → router `route_on_validation`
`registry.validate()` checks, in order: tool in registry and enabled, required
params present, regex `^CLM-\d{6}$`, enums, no unexpected params, sender is a
registered customer, **sender owns the claim** (`enterprise_api.resource_owner`:
CLM-500101 → policy HLT-100234 → C-001 = Priya ✔), and the claim type matches
the tool (health ✔).

```
validate_tool  {"errors": []}
```
Empty → **valid** → `execute_tool`. Any error → `reject_escalate` (tier-2 ticket).
That is the path for msg-004 (motor claim asked as health) and msg-005 (not the
policyholder).

### 3.8 `execute_tool` → `capture_api_result`
`registry.execute` calls `enterprise_api.get_health_claim_status("CLM-500101")`
(a fake of the claims system; replace the body with an HTTP call later).
Business failures come back as `{"ok": false, "error": ...}`, never as
exceptions, so the flow continues and the reply can explain the failure.

```
capture_api_result  {"result": {"ok": true, "claim_number": "CLM-500101", "status": "under_review",
   "mode": "reimbursement", "amount_claimed": 82000, "last_update": "2026-12-08",
   "next_step": "Discharge summary received; medical team review in 3 working days"}}
```

### 3.9 `response_generation`
Decides *what* the reply may say: drops empty fields so the drafter only sees
real facts (grounding).
```
response_generation  {"facts": ["ok","claim_number","status","mode","amount_claimed","last_update","next_step"]}
```

### 3.10 `generate_email_draft` (LLM call #2)
`LangChainLLMService.draft()` = `DRAFT_PROMPT | draft_model.with_structured_output(DraftReply)`.
The prompt says: only use facts from the tool result, amounts in Rs, quote the
claim number, sign as Acme General Insurance. Inputs: customer first name,
intent, tool result JSON, the cleaned email, and reviewer feedback (empty on
the first pass). Output `{subject, body}` is PII-masked again on the way out.
```
generate_email_draft  {"revision": 0, "pii_masked": []}
```
State +: `draft = {"subject": "Re: Status of my health claim", "body": "Dear Priya, ..."}`

### 3.11 `human_review`: the pause
```python
get_store().set_status("msg-001", "awaiting_review", "HEALTH_CLAIM_STATUS")
decision = interrupt({...message_id, to, intent, confidence, tool_call, tool_result, draft, revision})
```
`interrupt()` stops the run. LangGraph has already saved the state after
`generate_email_draft` in `checkpoints.db`, and records that `human_review` is
the next node with that payload. `graph.invoke` returns; the background task
ends. Nothing is running now; the email just sits in SQLite, so a restart
does not lose it.

```python
graph.get_state({"configurable": {"thread_id": "msg-001"}}).next  ==  ("human_review",)
```

## 4. Review: `GET /reviews` → `api.list_reviews()`

Finds ids with status `awaiting_review` in `email_audit.db`, and for each calls
`graph.get_state(thread_id).interrupts[0].value`, which is the payload passed
to `interrupt()`. The UI (`static/review.html`) renders it as a card: intent,
confidence, tool call, tool result, editable draft body, and the three buttons.

## 5. Resume: `POST /reviews/msg-001` → `api.submit_review()`

Body (validated as `models.ReviewDecision`):
```json
{"action": "approve"}                       // send as is
{"action": "approve", "edited_body": "..."} // send my edited text
{"action": "edit", "feedback": "mention the 3-day review"}  // AI redraft
{"action": "reject", "feedback": "call the customer"}
```

1. Takes a per-email lock (two reviewers clicking at once → 409).
2. Checks there really is a pending interrupt (else 404).
3. `graph.invoke(Command(resume=decision), {"configurable": {"thread_id": "msg-001"}})`.
   LangGraph loads the checkpoint and **re-runs `human_review` from the top**;
   this time `interrupt()` returns the decision instead of pausing.
4. `human_review` validates it, caps redraft rounds (`MAX_DRAFT_REVISIONS=2`,
   then it counts as reject), applies `edited_body` if given, and stores `review`.
   ```
   human_review  {"action": "approve", "feedback": "", "hand_edited": false}
   ```
5. Router `route_on_review`:
   * `approve` → `send_email`
   * `edit` → back to `generate_email_draft` (feedback goes into the prompt,
     `revision` becomes 1) → `human_review` pauses again → the response's
     `next_review` contains the new draft.
   * `reject` → `end_human_handling` (creates a tier-1 ticket).

## 6. `send_email` → END

`store.send_email` writes to the `outbox` table (stand-in for SMTP / SES /
Graph API) and `store.finalize` sets the row to `sent`.
```
send_email  {"to": "priya.sharma@example.com"}
```
The response to the POST is `{"status": "sent", "next_review": null, ...}`, and
`GET /emails/msg-001` now returns the full audit trail of the 13 steps above.

---

## Where the data lives

| Store | File | Written by | Holds |
|---|---|---|---|
| Graph checkpoints | `checkpoints.db` | LangGraph `SqliteSaver`, after every node | full `EmailState` per thread_id; pending interrupts |
| Emails | `email_audit.db` → `emails` | `dedup_and_context`, `human_review`, terminal nodes | dedup hash, status, intent |
| Audit | `email_audit.db` → `audit_events` | `_audit()` in every node | one row per node with its details |
| Tickets | `email_audit.db` → `tickets` | `create_human_ticket`, `reject_escalate`, `end_human_handling` | human/escalation queue items |
| Outbox | `email_audit.db` → `outbox` | `send_email` | the replies that were "sent" |

## How the other branches differ

| Email | Leaves the happy path at | Because |
|---|---|---|
| msg-006 mixed requests | `score_confidence` → low | several intents → model confidence 0.55 |
| msg-008 injection + PAN/Aadhaar | `score_confidence` → low | −0.5 injection, −0.1 PII → 0.32 |
| msg-004 / msg-005 | `validate_tool` → invalid | claim type mismatch / not policyholder |
| msg-009 nominee | `validate_tool` → invalid | tool disabled in config |
| msg-013 new claim | `validate_tool` → invalid | no tool for that intent |
| msg-007 resend | `dedup_and_context` → END | same content hash as msg-001 |
| msg-010 lapsed renewal | `human_review` → reject | tool ran but returned ok=false; reviewer chose to call |
