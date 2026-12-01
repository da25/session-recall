# session-recall

Local-first, private, **hybrid (semantic + lexical) search** over your Claude Code session
transcripts (`~/.claude/projects/**/*.jsonl`). Find the session where you did something —
by a vague recollection *or* an exact identifier (UUID, class name, file path, PR#) — then
read it and resume it.

- **Private:** embeddings run locally via [ollama](https://ollama.com); nothing leaves the machine.
- **Hybrid:** dense vectors (EmbeddingGemma) + BM25 word + trigram substring, fused with RRF,
  exact-identifier matches pinned to the top.
- **One SQLite file**, incremental indexing, a CLI built for both humans and coding agents.

## Prerequisites

- **[uv](https://docs.astral.sh/uv/)** (manages Python + the tool).
- **Python 3.13+** — `uv` will provision it if you don't have it.
- **[ollama](https://ollama.com)** running locally, with the embedding model pulled:
  ```bash
  ollama pull embeddinggemma-2:270m
  ```

## Install (clone + build)

```bash
git clone <this-repo> session-recall && cd session-recall
uv tool install .          # installs the `session-recall` command on your $PATH
# (developers hacking on it: `uv tool install --editable .`)
```

Then index your sessions and search:

```bash
session-recall ingest                     # build the index (incremental; minutes first time)
session-recall search "that auth bug we hit on staging last week"
```

## Install the agent skill (optional but recommended)

So Claude Code auto-invokes the tool when you refer to past work:

```bash
mkdir -p ~/.claude/skills/session-recall
cp skill/SKILL.md ~/.claude/skills/session-recall/SKILL.md
```

## Commands

```bash
session-recall status                       # how stale is the index (new/changed since last ingest)
session-recall ingest                       # (re)index — incremental, only new/changed sessions
session-recall search "<query>" [--json] [-k N] [--since YYYY-MM-DD] [--project <substr>]
session-recall show <session|prefix> [--round N | --rounds N-M] [--json]
```

(Dev/quality — not shipped as end-user commands: `python -m session_recall.evaluate` for eval, `uv run pytest tests/` for the invariant suite.)

The agent loop: `search --json` (find) → `show --round N` (read) → reason. `search` without
`--json` prints a table plus a `resume` command per hit.

## Configuration

Sane defaults need no config. Override via **env (`SESSION_RECALL_*`)**, a **`.env`**, or a
**TOML file** (precedence: env > .env > TOML > defaults). Copy the example:

```bash
mkdir -p ~/.session-recall
cp config.example.toml ~/.session-recall/config.toml
```

Common knobs: `ollama_url`, `embed_model` (+ `embed_dim`), `projects_dir`, `db_path`,
`embed_batch_size`. Quality tunables (`rrf_k`, `pool`, `pin_bonus`) are env/TOML-overridable
for experiments. See `config.example.toml` for all of them.

## Where it keeps data

Everything the tool owns lives under **`~/.session-recall/`** — the index (`index.db`) and
`config.toml`. Relocate the whole lot with `SESSION_RECALL_HOME=/some/dir`. The index is
**rebuildable** from your raw `.jsonl` transcripts (the system of record), so it's safe to
delete and re-`ingest`. (On the data-dir choice vs platformdirs/XDG, see
`docs/RESEARCH-AND-DECISIONS.md` §23.)

## How it works / design

See `docs/RESEARCH-AND-DECISIONS.md` — the full research, benchmarks, and every design
decision (chunking, hybrid fusion, the hardened schema, the frontier-model-as-reranker call).
