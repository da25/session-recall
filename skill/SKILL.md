---
name: session-recall
description: >
  Search the user's past Claude Code sessions by MEANING or by EXACT identifier (UUID, class name, file path, PR number, error string) to recall prior context, decisions, or where something was done. Use whenever the user refers to earlier work ("that session where we…", "how did we fix…", "where did we discuss…", "what did we decide about…"), or when you need context from a past conversation to continue current work. Local + private: runs via the `session-recall` CLI over on-device embeddings; nothing leaves the machine.
---

## What this is

`session-recall` is a local **hybrid (semantic + lexical) search** over every Claude Code session transcript (`~/.claude/projects/**/*.jsonl`), indexed in a local SQLite DB. It finds the right past session from a vague recollection *and* nails exact identifiers via a lexical lane. Embeddings run locally (ollama); the corpus never leaves the machine. The `session-recall` binary is on `$PATH` and works from any directory.

## How to use it

```bash
session-recall search --json "<what you're looking for>"
```

**Always pass `--json`.** You reason over the output programmatically — the tool's human-readable table is for a person, not for you; never use non-JSON output. Options: `-k N` (count), `--since YYYY-MM-DD`, `--project <substr>`, `--exclude <id-prefix>` (repeatable), `--fuzzy`.

Phrase the query the way you'd *describe* the thing (gist works); when you remember an exact token (a UUID, `ClassName`, `path/to/file.ts`, `PR 786`), include it verbatim — the lexical lane pins exact matches to the top.

**If an exact-identifier search comes back empty or thin, retry once with `--fuzzy`** — it adds a typo-tolerant lane (trigram overlap) that recovers mis-typed/mis-remembered identifiers, de-ranked so a correctly-typed hit always wins. Fuzzy-only hits are flagged `fuzzy: true` (treat them as approximate — verify by reading).

## It's an adaptive search you drive — not one shot

A search is cheap and repeatable, and every run is as much a probe as an answer: what comes back — and what doesn't, since an empty or thin pool is itself a signal — is information you can fold into the next move. The controls are composable building blocks, not a fixed procedure: rephrasing toward the words a transcript would actually use; narrowing by `--since` / `--project`; scoping into one or more sessions (`--session`) to drop from "which session" to "which exchange"; excluding known-irrelevant or current sessions (`--exclude`); widening with `-k`; pulling surrounding turns with `--context`; loosening to approximate matches with `--fuzzy`; reading candidates with `show` before committing — with `pins`, `also_in`, `lane_agreement`, and dedup as signals along the way. How you combine them, in what order, and when you have enough evidence is yours to decide; the first result set is a starting position, not a verdict. One-query retrieval is simply the degenerate case where you stop after the first probe.

## How to reason over the results (you are the reranker)

**Route-aware reranking (important — measured).** How much to rerank depends on the query:
- **Exact-identifier queries** (a UUID, SHA, `#1234`, `ClassName`, `path/to/file.ts`, env var, error string — `route: "code"`, `pins` non-empty): the lexical lane **pins** the literal match to the top, and that top hit is almost always right. **Trust rank 1; do not second-guess it from snippets** — reranking *hurts* here (a semantic read of a 140-char snippet will talk you out of the correct exact match). Only look past rank 1 if rank 1 clearly lacks the literal token.
- **Vague / semantic ("gist") queries** (you're describing a topic from memory, `route: "nl"`): *this* is where you add value — weigh the whole pool and reason, per below.

The tool returns a **generous ranked pool** of candidate sessions — it does not force a single answer. Each result carries `session_id`, `project`, `round_index`, `session_rounds` (the session's total size), a `prompt` snippet, `first_ts`, `cwd`, `score`, `source_path`, `also_in` (other sessions holding the byte-identical exchange — forked/resumed copies collapsed into this hit, empty for most), and `is_sidechain` / `parent_session_id` (when `is_sidechain` is true the hit comes from a **subagent** transcript, attributed to the parent conversation `parent_session_id`; `project`/`session_rounds` describe that parent, and `show <session_id>` — the `agent-…` id — reads the subagent content itself), and `fuzzy` (true only when `--fuzzy` is on and the hit matched *only* approximately — an inexact identifier match to verify), and `lane_agreement` (0–3: how many of the three lanes corroborate this hit — 3 is strongly trustworthy, 1 is a lone-lane hit worth verifying; the best confidence/answerability signal we have). Read the pool and pick / synthesize by reasoning — you are a far better reranker than any small model, which is why the tool hands you the pool.

**On gist queries, do NOT blindly trust rank 1 — weigh the whole pool.** A known bias: the ranking rolls up to sessions by their single best-matching chunk, so a **very large / long-running session (high `session_rounds`) can out-rank a smaller, more on-point one** simply because it has more chunks and so more chances to match — even when a focused session is the real answer. Signals that rank-1 may be an over-general giant: a large `session_rounds`, a match at a high `round_index` deep in a big session, and a `prompt`/topic that's broader than your query. In those cases, **give the smaller, more specific candidates a fair look** (they often sit at rank 2–3), and verify before concluding.

**How to dig in and verify** (don't guess — read):

```bash
session-recall show <session_id|prefix> --round <N> --json   # read the exact matched round
session-recall show <session_id|prefix> --rounds <N-M> --json # read a span for context
session-recall search "<subtopic>" --session <id> [--session <id2> …] --json
            # SCOPED semantic search: rank the ROUNDS inside one session (or a set) by
            # relevance — the drill-down for "I found session X; now find the exchange about Y"
```

Also widen the pool with `-k 20`, or filter with `--project` / `--since`, when the best answer isn't obviously in the top few. Add `--context N` (or `-C N`) to attach the ±N neighbour rounds of each hit (surrounding turns, as a `context` field) so you can reason with context without a separate `show`. Prefer confirming a candidate by reading its actual content over trusting its rank.

The scope is a spectrum: **omit `--session` = global** (results are *sessions* — "which session"); **`--session X` (repeatable) = scoped** (results are *rounds* — "which exchange"), tolerant of ids that don't resolve.

`--json` returns a uniform, self-complete envelope every time: `{query, route, pins, mode, granularity, fuzzy, requested, resolved, unresolved, results}`. Read `unresolved` to see which requested sessions didn't match (don't rely on console text), and `granularity` (`session` vs `round`) to know the result shape. No match is a valid empty `results: []` (exit 0), never an error.

To **read** a found session's content, use `show` (above) — straight from the index, no resume, no raw-JSON parsing. To *continue* an old session interactively (rarely needed), construct it yourself from the result fields: `cd <cwd> && claude --resume <session_id>`.

## When NOT to use

- To search the *current repo's code or files*, use ripgrep — not this. This searches **conversation history**, not the filesystem.

## Keeping the index fresh (manual, with a cursor)

The index updates only when invoked — it is not auto-synced. To see how far it lags:

```bash
session-recall status --json     # new / changed / removed since last ingest
```

If the user asks about **very recent** work and `status` shows pending sessions, run `session-recall ingest` (incremental — only new/changed, a few seconds). The user's *current* in-progress session normally shows as `changed` (it grows as you talk) — expected.

If a search errors or returns nothing sensible and you suspect the environment (ollama down, model not pulled, a Python whose SQLite can't load `sqlite-vec`, a stale/corrupt index), run `session-recall doctor --json` — a one-shot preflight that reports each of those with an actionable fix, and warns when the index's chunker/parser/model provenance drifted from the current build (→ re-ingest).
