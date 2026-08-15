# local-ai-brain

A local-first AI computer agent. **V0.1 is the brain.**

> We aren't building an AI model. We're building a local computer intelligence
> system around an AI model.

The model supplies language and reasoning. This repository supplies everything
else: memory, context, planning, tools, permissions, execution, verification,
error recovery and observability.

```
                    🧠 BRAIN
                       │
       ┌───────────────┼────────────────┐
    MEMORY          PLANNER          REASONING
       └───────────────┼────────────────┘
                 TOOL SYSTEM
                       │
              PERMISSION LAYER          ← the authority, not the LLM
                       │
                 ACTION ENGINE
                       │
                  🔒 LOCAL DATA
```

## What V0.1 is (and isn't)

V0.1 is a reliable local AI brain capable of **conversation, memory, planning,
tool calling, permissions, error handling and verification** — running against
**simulated tools**, so the reasoning core can be trusted *before* it is given
real hands.

It is deliberately **not** yet: voice, browser automation, full PC control,
autonomous coding, or vision. Those are body layers; the brain comes first.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

brain                      # interactive CLI
brain-server               # web UI at http://127.0.0.1:8000
pytest                     # 107 tests
```

No model required to try it: with no local LLM reachable, the brain runs on a
deterministic offline provider that speaks the same protocol.

**New here? [USAGE.md](USAGE.md) is the full guide** — install, the web UI, the
CLI, permissions, memory, connecting Ollama, real files, the HTTP API and
troubleshooting.

### With a real local model

```bash
ollama serve
ollama pull qwen2.5:7b-instruct
brain --provider ollama --model qwen2.5:7b-instruct
```

### Try these

```
Move all PDFs into the Documents/PDF folder
Clean up duplicates in my Downloads
Remember that Acme Corp is my main client
What project am I working on?
```

## The agent loop

```
USER → BRAIN → TOOL REQUEST → PERMISSION → EXECUTION → RESULT
     → BRAIN → … → VERIFY → FINAL RESPONSE
```

A real transcript of `Move all PDFs into the Documents/PDF folder`:

```
plan.created         4 steps
tool.request         search_files {'extension': 'pdf'}      → 3 found
permission.decision  create_folder → allow (user approved)
permission.decision  move_file → allow (user approved)   ×3
verify.result        7/7 checks passed
```

The reply is `Moved 3 PDF file(s) into /Documents/PDF … Verified: 7/7 checks passed.`
If a file had not arrived, the agent would have said so instead.

## The five guarantees

**1. Permission-first.** The risk level of an action is declared in code on the
tool, never taken from the model's output — a model cannot talk its way into a
higher privilege. Destructive actions are refused outright when there is no
channel to ask the user (fail closed, not open).

```
READ FILE → low     CREATE FOLDER → medium    MOVE/MODIFY → high
DELETE / RUN PROGRAM → critical
```

**2. Verification.** Mutating tools record post-conditions; after the turn those
are re-checked against the live filesystem. "Done!" is only said when the world
agrees. Plan → Act → Verify, not Think → Act → Pretend.

**3. Recoverable.** Every failure is a typed `ErrorCode` mapped to a strategy:

| Error | Strategy |
|---|---|
| `TIMEOUT`, `TOOL_FAILED`, `MODEL_MALFORMED` | retry |
| `FILE_NOT_FOUND`, `ALREADY_EXISTS` | re-plan |
| `PERMISSION_DENIED`, `MODEL_UNAVAILABLE` | ask the user |
| otherwise | fail gracefully |

**4. Local by default.** Model, memory, embeddings and state live on the device.
`BrainConfig.privacy_mode` drives a visible badge; a provider must explicitly
declare `is_cloud = True`, which flips the UI to a warning.

**5. Observable.** Every decision emits an event (`plan.created`, `tool.request`,
`permission.decision`, `recovery`, `verify.result`…). The Trace panel and
`/events` show exactly what the agent decided and why anything failed.

## Architecture

| Module | Role |
|---|---|
| `brain/agent.py` | the loop: think → permission → act → recover → verify |
| `brain/planner.py` | `Plan`/`Step` + the task state machine |
| `brain/permissions.py` | risk policy, modes, session grants, audit log |
| `brain/verification.py` | expectations recorded, then re-checked |
| `brain/context.py` | budgeted assembly of the model's context |
| `brain/memory/` | SQLite: short-term, long-term, semantic, knowledge |
| `brain/tools/` | tool contract, registry, filesystem backends |
| `brain/providers/` | `AIProvider` → Ollama / mock / (future cloud) |
| `brain/protocol.py` | the JSON contract + forgiving parser |
| `brain/server.py` | local HTTP API and web UI |

### Task states

```
PENDING → PLANNING → EXECUTING ⇄ WAITING_FOR_PERMISSION
                          ↓
                      VERIFYING → COMPLETED | FAILED | CANCELLED
```

Illegal transitions raise, so state bugs surface immediately.

### Swapping the model

Nothing outside `brain/providers/` knows which model is in use:

```python
class AIProvider(ABC):
    is_cloud: bool = False
    def complete(self, messages: list[Message], **kw) -> ModelResponse: ...
```

### Simulated → real files

The same tools run against either backend, so promoting the brain to real files
is one line in the composition root, not a rewrite:

```bash
brain --real-files    # RealFileSystem, hard-sandboxed to ~/.local-ai-brain/workspace
```

`RealFileSystem` resolves every path and rejects anything escaping the root with
`OUT_OF_SANDBOX` — enforced in code, not in the prompt.

## Design notes

**Why a mock provider?** It is a conformance harness. Because it speaks the same
protocol, the entire loop — permissions, recovery, verification — is tested
deterministically in CI with no GPU. If a change breaks the mock, it would have
broken a real model too.

**Why hashed embeddings?** Semantic recall with zero downloads, instant, fully
offline and deterministic. `EmbeddingModel` is an interface, so a trained local
embedder can be swapped in without touching the memory store.

**Why the forgiving parser?** Small local models wrap JSON in prose and code
fences constantly. `protocol.py` tolerates fences, prose and key drift. Prose
where JSON was expected triggers one repair attempt before it is accepted —
otherwise an agent can "reply" without ever doing the work.

## Tests

```
$ pytest
107 passed
```

Covering memory and semantic recall, tool contracts and the sandbox boundary,
permission policy in every mode, the task state machine, verification (including
catching a tool that *claims* success), protocol robustness, context budgeting,
the full agent loop, provider swapping and Ollama's wire format, and the HTTP
permission round-trip.

## Documentation

- **[USAGE.md](USAGE.md)** — the full user guide
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — how the layers fit together

## Roadmap

V0.1 is the brain. Body layers attach next, in this order:

1. **Files** — flip to `RealFileSystem`, add undo/trash before real deletes
2. **Applications** — open and inspect app state
3. **Browser** — navigate, read, extract
4. **Vision** — screenshot → vision model → screen understanding
5. **Voice** — Whisper → brain → TTS
6. **Automation** — scheduled agent runs

Before layer 1 ships: a real embedding model, per-path permission rules in the
UI, and a trash-based delete so mistakes are recoverable.
