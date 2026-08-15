# Using local-ai-brain

A complete guide to running the V0.1 brain. Every command here was run against
this repo and produced the output shown.

---

## Table of contents

1. [Install](#1-install)
2. [First run: the web UI](#2-first-run-the-web-ui)
3. [The CLI](#3-the-cli)
4. [What to say to it](#4-what-to-say-to-it)
5. [Permissions: staying in control](#5-permissions-staying-in-control)
6. [Memory](#6-memory)
7. [Connecting a real local model (Ollama)](#7-connecting-a-real-local-model-ollama)
8. [Simulated files vs. your real files](#8-simulated-files-vs-your-real-files)
9. [Where your data lives](#9-where-your-data-lives)
10. [Using it from Python](#10-using-it-from-python)
11. [The HTTP API](#11-the-http-api)
12. [Configuration reference](#12-configuration-reference)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Install

Requires Python 3.10+. No GPU, no model, no internet needed to start.

```bash
git clone https://github.com/dpatav-png/local-ai-brain.git
cd local-ai-brain

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
```

Verify:

```bash
pytest
# 108 passed
```

If `brain` isn't on your PATH after install, use `python -m brain.cli` and
`python -m brain.server` everywhere below — they're identical.

---

## 2. First run: the web UI

```bash
brain-server
```

Open **http://127.0.0.1:8000**.

```
🔒 Local mode - your data is staying on this device
```

The layout:

| Area | What it shows |
|---|---|
| **Header badge** | Privacy state. Green = nothing leaves the device |
| **Chat** | Conversation. Click a suggestion chip to start |
| **Trace** | Every decision the agent made, live |
| **Plan** | The current plan with per-step status |
| **Memory** | What the brain has stored about you |
| **Files** | The filesystem it can see |
| **policy** dropdown | Switch permission mode on the fly |

Click **"Move all PDFs into the Documents/PDF folder"**. You'll see it plan, ask
permission for each change, then verify:

```
✓ verified 7/7 checks
```

That verification line is the point of the whole project: it moved the files,
then went back and *confirmed* they actually arrived.

### Options

```bash
brain-server --port 9000            # different port
brain-server --host 0.0.0.0         # reachable from other devices on your LAN
brain-server --provider ollama      # use a real local model
brain-server --real-files           # operate on real files (see section 8)
```

> `--host 0.0.0.0` exposes the UI to your whole network, and anyone who reaches
> it can approve the agent's actions. Only use it on a network you trust.

---

## 3. The CLI

```bash
brain
```

```
local-ai-brain v0.1 - a local-first AI computer agent
Commands: /help /status /memory /plan /events /policy /reset /quit
🔒 Local mode - your data is staying on this device

you
```

### One-shot mode

Ask a single question and exit — handy for scripts:

```bash
$ brain "Find files related to Acme"

brain Found 7 matching file(s): /Documents/business/acme_proposal.md,
/Downloads/contract_v2.pdf, /Downloads/invoice_march.pdf, ...
```

### Slash commands

| Command | Does |
|---|---|
| `/status` | Provider, privacy mode, tools, memory counts |
| `/memory` | Everything stored long-term |
| `/plan` | The plan from the last task |
| `/events` | Full event trace of the last turn |
| `/policy` | Current permission rules and grants |
| `/files` | List the filesystem the agent sees |
| `/reset` | Clear the conversation (keeps long-term memory) |
| `/quit` | Exit |

### Flags

```bash
brain --verbose                     # show tool timings and step counts
brain --mode read_only              # let it look, never touch
brain --provider ollama             # real local model
brain --real-files                  # your real files, sandboxed
```

---

## 4. What to say to it

The V0.1 brain does five kinds of work. With the **offline mock provider**
(the default), phrasing matters — it recognises patterns rather than
understanding language. With **Ollama** connected, phrase things however you like.

### Search

```
Find files related to Acme
Where is that website project?
```

### Organise

```
Move all PDFs into the Documents/PDF folder
```

Plans → finds 3 PDFs → creates the folder → asks before each move → verifies.

### Clean up

```
Clean up duplicates in my Downloads
```

Finds byte-identical files, keeps one of each, asks before every delete.

### Remember

```
Remember that Acme Corp is my main client
```

### Recall

```
What project am I working on?
→ From what you've told me before: Acme Corp is my main client.
```

### Inspect

```
How many files are on this machine?
```

> **Offline-mode phrasings that work:** "find…", "where…", "move all PDFs…",
> "clean up duplicates…", "remember that…", "what project am I working on?",
> "how many files…". Anything else gets a friendly catch-all reply. This is a
> limitation of the *scripted stand-in*, not the brain — see section 7.

---

## 5. Permissions: staying in control

The agent never changes anything without asking. Risk levels are fixed in code
on each tool, so the model cannot talk its way into more power than it has.

| Action | Risk | Behaviour |
|---|---|---|
| `read_file`, `search_files`, `list_folder`, `find_duplicates`, `get_system_info` | low | Runs automatically |
| `create_folder`, `copy_file` | medium | Asks |
| `move_file`, `write_file` | high | Asks |
| `delete_file` | critical | Asks |

A prompt in the CLI:

```
  PERMISSION REQUEST
  The agent wants to: DELETE /Downloads/invoice_march.pdf
  Risk: critical
  Why:  This file is a byte-identical duplicate of one we're keeping.
  Approve? [y/n]
```

Answer `n` (or just press Enter) and it doesn't happen. The agent reports this
honestly rather than pretending:

```
Left 2 alone because you declined: /Downloads/invoice_march.pdf, ...
```

You can approve some and refuse others in the same task — each is a separate decision.

### Modes

```bash
brain --mode normal       # default: asks before any change
brain --mode paranoid     # asks before every change, including low-risk ones
brain --mode read_only    # refuses all changes outright
brain --mode trusted      # approves everything — testing only
```

Switch live in the web UI with the **policy** dropdown.

> `trusted` exists for automated tests. Don't use it on real files.

In the web UI, tick **"Don't ask again for this tool this session"** to stop
repeat prompts for one tool until you restart.

---

## 6. Memory

Four kinds, all in one local SQLite file:

- **Short-term** — the current conversation
- **Long-term** — durable facts you tell it
- **Semantic** — anything searchable by meaning
- **Knowledge** — chunks from local documents

Storing and recalling survives a restart:

```bash
$ brain "Remember that Acme Corp is my main client"
brain Got it - I'll remember that Acme Corp is my main client.

# quit, come back later
$ brain "What project am I working on?"
brain From what you've told me before: Acme Corp is my main client.
```

Inspect or clear:

```bash
brain
you /memory      # list everything stored
you /reset       # clear conversation, keep long-term memory
```

Delete one memory from the web UI's Memory tab, or:

```bash
curl -X DELETE http://127.0.0.1:8000/api/memories/<id>
```

Wipe everything:

```bash
rm ~/.local-ai-brain/brain.db
```

---

## 7. Connecting a real local model (Ollama)

Out of the box the brain uses a **deterministic offline stand-in** so you can
try it with zero setup. For actual reasoning, point it at a local model.

**1. Install Ollama** — <https://ollama.com/download>

**2. Pull a model:**

```bash
ollama pull qwen2.5:7b-instruct     # good default, ~5 GB
# smaller machines:
ollama pull llama3.2:3b
```

**3. Make sure it's running:**

```bash
ollama serve                        # often already running as a service
curl http://127.0.0.1:11434/api/tags
```

**4. Start the brain against it:**

```bash
brain --provider ollama --model qwen2.5:7b-instruct
brain-server --provider ollama
```

Confirm with `/status`:

```
provider: ollama
model: qwen2.5:7b-instruct
provider_available: True
```

If Ollama isn't reachable, the brain **falls back to the offline stand-in and
tells you** rather than crashing:

```
Using the offline mock brain (no local model reachable).
Start Ollama and pass --provider ollama for real reasoning.
```

### Model choice

| Model | Size | Notes |
|---|---|---|
| `qwen2.5:7b-instruct` | ~5 GB | Best tested balance; reliable JSON |
| `llama3.1:8b` | ~5 GB | Good reasoning |
| `llama3.2:3b` | ~2 GB | Runs on modest hardware; plans less reliably |

Smaller models produce malformed JSON more often. The brain tolerates code
fences, stray prose and key drift, and asks for one correction before giving up.

Everything stays on your machine — Ollama is local, and `is_cloud` is `False`.

---

## 8. Simulated files vs. your real files

### Simulated (default)

A small in-memory demo filesystem with `/Downloads`, `/Documents`, `/Projects`
and deliberate duplicates. Nothing you do can affect your actual files. This is
where V0.1 is meant to be judged: it lets you test destructive behaviour safely.

### Real files

```bash
brain --real-files
brain-server --real-files
```

This operates on a **sandboxed workspace** — by default
`~/.local-ai-brain/workspace`, not your whole home directory. Every path is
resolved in code and anything escaping the root is rejected:

```python
read_file("../../../etc/passwd")   # → FILE_NOT_FOUND / OUT_OF_SANDBOX
```

Point it at a different folder:

```bash
# macOS / Linux
LOCAL_AI_BRAIN_HOME=~/my-brain brain --real-files
```

Or set `workspace_root` in the config file (section 12).

A real run, on actual disk:

```
  PERMISSION REQUEST
  The agent wants to: move /invoice.pdf to /Documents/PDF
  Risk: high
  Approve? [y/n] y

brain Moved 2 PDF file(s) into /Documents/PDF.
Verified: 4/4 checks passed.
```

```bash
$ find ~/.local-ai-brain/workspace -type f
.../workspace/Documents/PDF/contract.pdf
.../workspace/Documents/PDF/invoice.pdf
```

> ⚠️ **`delete_file` is permanent in V0.1** — no trash, no undo. Try real files
> on a copy of a folder first. A recoverable delete is the next thing on the
> roadmap.

---

## 9. Where your data lives

Everything is in one folder, `~/.local-ai-brain/`:

```
~/.local-ai-brain/
├── brain.db            # memories, conversations, task history (SQLite)
├── events.log.jsonl    # full audit trail of every decision
├── config.json         # optional settings
└── workspace/          # the sandbox for --real-files
```

Nothing is sent anywhere. To verify, inspect the audit log:

```bash
tail -f ~/.local-ai-brain/events.log.jsonl
```

To back up your brain, copy `brain.db`. To reset completely:

```bash
rm -rf ~/.local-ai-brain
```

Move it elsewhere with `LOCAL_AI_BRAIN_HOME=/path/to/dir`.

---

## 10. Using it from Python

```python
from brain import create_app

app = create_app(
    approval_callback=lambda req: input(f"{req.summary}? [y/n] ") == "y",
)

result = app.agent.chat("Move all PDFs into the Documents/PDF folder")

print(result.reply)
print(result.task.state.value)          # COMPLETED
print(result.verification.passed)       # True
print([t["tool"] for t in result.tool_calls])
```

### Approval policies

The callback receives the request and returns a bool — so policy can be code:

```python
# Auto-approve everything except critical (delete) actions
app = create_app(approval_callback=lambda req: req.risk < 4)

# Never allow anything outside a folder
app = create_app(
    approval_callback=lambda req: req.args.get("path", "").startswith("/Downloads")
)
```

### Useful entry points

```python
app.status()                       # provider, privacy, tools, memory counts
app.memory.remember("fact")        # store directly
app.memory.search("query")         # semantic recall
app.memory.all_memories()
app.tools.names()
app.permissions.audit_log          # every decision made
app.events.history()               # full event stream
app.filesystem.walk("/")
```

### Watching what it does

```python
app.events.subscribe(lambda e: print(e.kind, e.data))
```

### Options

```python
create_app(
    simulated=True,        # False = real sandboxed files
    demo_data=True,        # preload the demo tree
    in_memory_db=True,     # don't touch disk (tests)
    mode=Mode.READ_ONLY,   # permission mode
    provider=MyProvider(), # swap the model
)
```

---

## 11. The HTTP API

With `brain-server` running:

```bash
curl http://127.0.0.1:8000/api/status
curl http://127.0.0.1:8000/api/files
curl http://127.0.0.1:8000/api/memories
curl http://127.0.0.1:8000/api/audit

curl -X POST http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Find files related to Acme"}'
```

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/status` | GET | Provider, privacy mode, tools |
| `/api/chat` | POST | Run a turn (blocks until done) |
| `/api/stream` | GET | Server-sent events: live trace + permission prompts |
| `/api/permission` | POST | Answer a pending prompt |
| `/api/memories` | GET / DELETE | List or forget memories |
| `/api/files` | GET | Current filesystem |
| `/api/audit` | GET | Permission decision log |
| `/api/mode` | POST | Change permission mode |

### Handling permissions over the API

`/api/chat` blocks while the agent waits for approval. Watch `/api/stream` for a
`permission_request`, then answer:

```bash
curl -X POST http://127.0.0.1:8000/api/permission \
  -H 'Content-Type: application/json' \
  -d '{"request_id":"req_1234567","approved":true,"remember":false}'
```

Unanswered prompts fail closed after 300 seconds.

---

## 12. Configuration reference

### Environment variables

```bash
LOCAL_AI_BRAIN_HOME=/path/to/dir      # where data lives
LOCAL_AI_BRAIN_PROVIDER=ollama        # mock | ollama
LOCAL_AI_BRAIN_MODEL=llama3.1:8b      # model name
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

### `~/.local-ai-brain/config.json`

```json
{
  "provider": {
    "kind": "ollama",
    "model": "qwen2.5:7b-instruct",
    "base_url": "http://127.0.0.1:11434",
    "temperature": 0.2,
    "timeout_s": 120.0
  },
  "agent": { "max_steps": 12, "max_tool_retries": 2, "max_replans": 2 },
  "memory": { "max_recalled": 6, "min_similarity": 0.12 },
  "context": { "max_chars": 12000, "max_recent_messages": 12 },
  "workspace_root": "/home/you/Documents/agent-workspace"
}
```

Key settings:

- **`max_steps`** — hard cap on tool calls per turn. Raise for complex tasks;
  it's the safety valve against runaway loops.
- **`temperature`** — keep low (0.1–0.3). Higher values break JSON reliability.
- **`max_chars`** — prompt budget. Lower it for small-context models.
- **`workspace_root`** — which folder `--real-files` may touch.

Generate a starting file:

```python
from brain.config import BrainConfig
BrainConfig().save()
```

---

## 13. Troubleshooting

**"Using the offline mock brain"**
Ollama isn't reachable. Check `curl http://127.0.0.1:11434/api/tags`, run
`ollama serve`, and pass `--provider ollama`.

**It gives a generic reply to everything**
You're on the offline stand-in, which only recognises set phrasings. Use one
from section 4, or connect Ollama.

**"I couldn't form a valid decision from the local model"**
The model isn't producing usable JSON. Try a larger model
(`qwen2.5:7b-instruct`), or lower `temperature` to `0.1`.

**"I stopped after 12 steps"**
The task needed more tool calls than the budget. Raise `max_steps`, or break the
request into smaller ones.

**"Verification FAILED"**
Working as intended — the agent checked its own work and something didn't match.
It's telling you the truth instead of claiming success. Read which check failed
and re-run that part.

**Nothing happens when I approve in the web UI**
The prompt may have timed out (5 minutes). Send the message again.

**"the brain is already working on something" (409)**
One turn at a time. Wait for the current one to finish.

**Port already in use**
`brain-server --port 9000`

**Permission prompts every single time**
Tick "Don't ask again for this tool this session" in the UI, or add a rule:

```python
from brain.permissions import Rule, Decision
app.permissions.rules.append(
    Rule(tool_pattern="move_file", path_pattern="/Downloads/*", decision=Decision.ALLOW)
)
```

**I want to start completely fresh**

```bash
rm -rf ~/.local-ai-brain
```

---

## Where to go next

- **[README.md](README.md)** — what V0.1 is and the guarantees it makes
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — how the layers fit together
- **`pytest`** — 108 tests; `tests/test_agent_loop.py` is the best description
  of how the brain actually behaves
