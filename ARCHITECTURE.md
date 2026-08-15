# Architecture

Reference for the V0.1 brain: what each layer owns, and why the boundaries sit
where they do.

## Principle: the software is the agent, the model is a component

The model contributes language and reasoning. Everything that makes the system
*trustworthy* lives in code, deliberately outside the model's control:

| Concern | Owner | Why not the model |
|---|---|---|
| Risk of an action | `Tool.risk` (code) | A model could otherwise declare a delete "low risk" |
| Consent | `PermissionManager` | Authority must not be delegated to a text generator |
| Did it work? | `Verifier` | Models will claim success they never observed |
| Sandbox bounds | `RealFileSystem._resolve` | Prompt-level restrictions are negotiable; code isn't |
| Step budget | `Agent.chat` | A confused model would loop forever |

## Request lifecycle

```
chat(user_input)
 ├─ memory.add_message(user)
 ├─ Task(PENDING → PLANNING)
 └─ loop, bounded by max_steps:
     ├─ ContextManager.build()      tools + task + observations + memories + history
     ├─ provider.complete()         → JSON
     ├─ parse_decision()            → respond | tool | plan | remember | error
     └─ dispatch:
         respond  → final answer (one repair attempt if it wasn't valid JSON)
         plan     → attach plan, keep going (re-plan guard prevents spinning)
         remember → write long-term memory
         tool     → permission gate → execute → retry/replan → record expectations
 ├─ VERIFYING: re-check every expectation against the live filesystem
 ├─ COMPLETED or FAILED (verification failure is never reported as success)
 └─ persist transcript + task state
```

## Layers

### Providers (`brain/providers/`)
`AIProvider` is two methods: `complete()` and `available()`. `OllamaProvider`
talks to a local model; `MockProvider` is a deterministic scripted brain used by
tests and the offline demo. A future cloud provider sets `is_cloud = True`,
which is what flips the UI badge — privacy state is derived from the wiring, not
from a setting someone remembered to update.

### Protocol (`brain/protocol.py`)
One JSON object per reply, four actions. Small models drift, so the parser
accepts code fences, surrounding prose, and alternative key names
(`tool_name`/`parameters`). Unparseable output is a typed error that triggers a
repair prompt rather than a crash.

### Context (`brain/context.py`)
Assembles the prompt from prioritised blocks under a character budget:

```
0 tools · 1 task state · 2 observations · 3 memories · 4 extras · then history
```

Blocks are dropped from the *lowest* priority up, so a long conversation can
never evict the tool list. Semantic recall is hybrid: cosine similarity blended
with keyword overlap, plus a mild recency and importance nudge.

### Memory (`brain/memory/`)
One SQLite file. `messages` is short-term (per session); `memories` holds
long-term, semantic and knowledge entries, each with an embedding.
"Semantic memory" is a capability of the store, not a separate silo.

### Tools (`brain/tools/`)
A tool is a callable plus metadata: parameter schema, risk level, `mutating`
flag, and a human-readable summary template used verbatim in permission
prompts. `Tool.run()` validates and coerces arguments and **never raises** —
failures come back as typed `ToolResult`s. Both filesystem backends implement
one interface, which is what makes simulated → real a one-line change.

### Permissions (`brain/permissions.py`)
`evaluate()` decides with no side effects; `check()` resolves an ASK via the
approval callback. Order: read-only mode → trusted mode → explicit rules →
session grants → paranoid mode → low-risk auto-approve → ask. With no approval
channel wired up, ASK becomes DENY — it fails closed. Every decision is audited.

### Verification (`brain/verification.py`)
Successful mutating calls record `Expectation`s (`EXISTS`, `NOT_EXISTS`,
`IS_DIR`, …). After the turn each is re-checked against the live filesystem.
A move produces two: the file is at the destination **and** gone from the
source. Failures are surfaced in the reply.

### Events (`brain/events.py`)
Thread-safe bus with JSONL persistence. The CLI tracer, the web UI's Trace
panel and the assertions in `test_agent_loop.py` all consume the same stream —
observability is a real interface, not printf debugging.

## Concurrency

The agent loop is synchronous and single-threaded per turn. The web server runs
it in a worker thread (`asyncio.to_thread`) and serialises turns behind a lock.
Permission prompts bridge threads through `PermissionBroker`: the agent thread
blocks on a `queue.Queue` while the browser is notified over SSE; the user's
answer releases it. A 300-second timeout fails closed.

## Deliberate V0.1 limitations

- **Delete is permanent.** A trash/undo layer must land before real files.
- **Hashed embeddings** are weaker than a trained model on paraphrase.
- **Single session** in the web UI; the store already supports more.
- **No streaming** of tokens to the UI; events stream, text does not.
- **The mock brain is scripted**, so demo phrasings are recognised patterns —
  it validates the *machinery*, not the model's intelligence.
