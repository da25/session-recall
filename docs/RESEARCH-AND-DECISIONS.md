# session-recall — research & decisions

> Durable, local-first, hybrid (semantic + lexical) search over the full Claude Code
> session history (`~/.claude/projects/**/*.jsonl`). Not a one-off; a tool that is
> re-indexed incrementally as new conversations happen and is queryable for years.

Status: **research / stack-selection** (no pipeline built yet). Date: 2026-11-24.

---

## 1. Requirements (what makes this different from a one-off index)

| # | Requirement | Why it drives the design |
|---|---|---|
| R1 | **Local-first, zero cloud egress** | Corpus is confidential + personal. Shipping text to a hosted embedding API is disallowed. Embedding must run on-device (ollama / MLX / llama.cpp). Hard constraint, not a preference. |
| R2 | **Hybrid retrieval (lexical + semantic)** | Corpus is identifier-dense (UUIDs, class names, PR#s, file names). Dense-only has exact-token blindspots; lexical already carried every search in the originating session. Need both, fused. |
| R3 | **Incremental indexing** | 235 sessions today, ~30/month growth. Must index only new/changed sessions (watermark + content-hash dedup), never full rebuild. |
| R4 | **Swappable embedding model** | Models improve. Store model name+dim+version with the index; support re-embed as a first-class op. |
| R5 | **Evolvable** | Should grow toward rerankers, agentic retrieval, maybe an MCP surface — without a rewrite. |
| R6 | **Low impedance** | Prefer well-built, maintained foundations over hand-rolled, but not a heavy framework that fights a simple search tool. |

## 2. Corpus facts (measured 2026-11-24)

- 235 main session files (775 incl. subagents), 1.2 GB, 71 project dirs.
- Growth ~30 sessions/month (~360/yr).
- Projected chunks (turn-pairs): ~35k today → ~100–200k in ~2yr.
- **Scale verdict:** brute-force cosine is fine today but hits a wall at ~100k+. A real ANN index is the durable choice. (This corrects an earlier "brute force is fine" call that was scoped to a 2,430-chunk subset.)

## 3. Empirically verified (not assumed)

- `ollama` 0.40.14 present; `embeddinggemma-2:270m` (378 MB) pulls & serves.
- `/api/embed` returns 768-dim vectors; **14 ms/embed warm** → full 2,430-chunk subset ≈ 35 s.
- Ollama does **not** auto-apply task prefixes (raw vs prefixed cosine = 0.90) → prefixes are applied by us.
- Prefixes give a small but real ranking-margin gain; hybrid+RRF matters more than prefix perfection.
- `float16` is unsafe for EmbeddingGemma (silent NaN/garbage); use bf16/float32.

## 4. The modern landscape (all present & current on PyPI, 2026-11-24)

### Embedding runtimes (local, R1)
| Tool | Note |
|---|---|
| **ollama** (installed) | HTTP `/api/embed`, no torch, EmbeddingGemma 2 available. Verified. Default. |
| fastembed 0.9.1 | ONNX, no torch; Qdrant's lib; EmbeddingGemma 2 support TBD. |
| mlx-embeddings 0.1.0 | Apple-silicon native; needs venv. |
| llama-cpp-python 0.3.38 | GGUF embeddings; needs a GGUF + venv. |

### Vector stores / DBs
| Tool | Hybrid? | Server? | Fit |
|---|---|---|---|
| **LanceDB** 0.41.0 | **native vector + BM25 FTS + rerank** | no (embedded, single dir) | Strong — modern, local-file-native, scales to millions, low ceremony. |
| Qdrant (client 1.20.0) | native dense+sparse | usually server (has local mode) | Excellent runway, slightly more ceremony for single-user local. |
| sqlite-vec 0.1.9 | dense only (bolt FTS5 + DIY RRF) | no (in sqlite) | Lightest, but we hand-roll the hybrid half. |
| chromadb 1.5.9 | weak hybrid | embedded/server | Popular, simple, lower ceiling. |
| txtai 9.15.0 | built-in hybrid + RAG | embedded | All-in-one lean; lower flexibility for custom chunk/metadata/resume-cmd. |

### Orchestration frameworks
| Tool | Note |
|---|---|
| **LlamaIndex** 0.14.26 (+ `-embeddings-ollama` 0.11, `-vector-stores-lancedb` 0.7, `-vector-stores-qdrant` 0.11) | THE RAG framework. IngestionPipeline + docstore = incremental hash-dedup **for free** (R3). Pluggable embed/store. Max runway; framework weight + version churn is the cost. |
| Haystack 3.5.0 | Production pipelines, explicit, less "magic." |
| `llm` (datasette) 0.38 | CLI, sqlite embeddings, dense-only. |
| rerankers 0.10.0 | Unified reranker lib; drop-in later (R5). |

### Google cookbook signal
- RAG notebooks are intentionally low-level (sentence-transformers + sqlite/numpy; LiteRT). Only framework integration shipped is **LangChain**. Cookbook validates the *primitives*, not a framework.

## 5. Candidate architectures

**A — Framework-forward (max runway):** LlamaIndex IngestionPipeline (incremental, hash-dedup) → LanceDB store → ollama/EmbeddingGemma embed → retriever/query-engine. Evolves naturally to rerankers + agentic retrieval. Cost: framework abstraction + churn.

**B — DB-forward (lean & modern, recommended):** LanceDB directly (native hybrid vector+FTS + rerank) + ollama/EmbeddingGemma + a thin ingest layer we own (jsonl → turn-pairs → embed → add; watermark for incremental). Low impedance, good runway, every layer swappable; can graduate to LlamaIndex later without changing the store.

**C — All-in-one lean:** txtai (embeddings + ANN + hybrid + RAG in one). Lowest impedance, decent runway, least flexible for custom chunk/metadata/resume-command shaping.

## 6. Recommendation (pending confirmation)

**Option B — LanceDB-forward.** It gives the modern-correct substrate (embedded, single-dir, native hybrid + rerank, scales to the 2-yr horizon) with low impedance, keeps ollama/EmbeddingGemma for R1, and leaves the door open to adopt LlamaIndex (Option A) later since the store stays. LanceDB's native hybrid means we do **not** hand-roll RRF (unlike sqlite-vec).

Design principle regardless of choice: **separate ingest / embed / store / query** so each is swappable (R4, R5).

## 7. Open decisions for the human

1. **Framework posture:** B (LanceDB-forward, lean) vs A (LlamaIndex, max runway) vs C (txtai, all-in-one).
2. **Invocation surface:** CLI · upgrade the existing `/session-search` skill to hybrid · local **MCP server** (any future Claude session queries it as a tool).
3. **Language:** Python (ecosystem-native for all of the above) vs Deno (matches prior demo; viable for a thin LanceDB/ollama client but off the mainstream path).

## 8. Claims to still verify empirically before locking B

- LanceDB native hybrid (vector + FTS) + reranker on our data, embedded mode, single dir.
- LanceDB + a non-native embedder (ollama) wiring (we embed, then `add` vectors).
- Incremental add + dedup ergonomics at ~235 sessions.

---

# PART II — CONSOLIDATED FINDINGS (3-model deep research, reconciled 2026-11-24)

Three independent research models (anthropic-free-account, gemini-pro-neon, openai-pro)
each reported on all 5 topics; five reader-agents triangulated them. Raw reports:
`.playground/research/findings/<model>/0X.*.md`. Data-quality notes: anthropic's `01` was
empty (still running → DB topic is a 2-model vote); gemini's `02` was mis-filed as an
embedding report (→ framework topic is a 2-model vote). Both low-regret topics, strong
agreement among the reports that exist.

## 9. Per-topic verdicts

### 9.1 Build vs adopt (Topic 05) — BUILD a thin core; benchmark prior art first
- **No single tool is adopt-and-stop.** But the 2026 ecosystem exploded and converged on
  one architecture: JSONL parser → incremental index → FTS5/BM25 + dense vectors → RRF →
  CLI + MCP. Benchmark the closest 2–3 against a golden set *before* writing much.
- **Closest prior art to study/fork:** `claude-code-session-rag`/`SessionFlow` (best
  Apple-silicon + EmbeddingGemma fit, byte-offset append parser), `mneme` (closest arch
  twin: Python + LanceDB + 4 modes + a 30-query Recall@k/MRR eval harness), `qmd` (best
  hybrid pipeline reference: BM25 + sqlite-vec + Qwen3-Reranker + position-aware RRF),
  `Callimachus` (most complete product, but **AGPL-3.0** + fixed bge-small embedder),
  `code-recall` (best eval story), `obra/episodic-memory` (most-adopted MCP contract).
- **Do NOT adopt as core:** mem0 (lossy fact-extraction, went hosted-first Jul 2026), Khoj
  (full app), Onyx/Danswer (enterprise), claude-mem (compresses, doesn't index raw),
  LlamaIndex/txtai as a framework.

### 9.2 Vector DB (Topic 01) — storage now OPEN; SQLite-first default, LanceDB challenger
- **LanceDB OSS embedded = Apache-2.0, free, unrestricted** (only Enterprise/Cloud paid;
  no BSL/AGPL). Dedicated DB research ranked it #1; sqlite-vec+FTS5 razor-close #2.
- BUT the prior-art + chunking + framework readers tilt the *other* way for THIS tool:
  2-of-3 lean **SQLite + FTS5 + sqlite-vec**. Reasons: (a) we own the RRF regardless, so
  "native hybrid" isn't a real advantage — and LanceDB's built-in hybrid/reranker has
  active 2026 bugs (LinearCombinationReranker mis-scoring, lone-FTS-match zero weight);
  (b) brute-force vector scan over 200k×768 on M3 Max ≈ 8–25 ms — **no ANN needed at our
  2-yr scale**; (c) single-file durability + atomic ACID ingest (watermark+text+FTS+vector
  in one txn); (d) LanceDB PyPI classifier still "3-Alpha", 3.14-untested, rapid format
  churn / writer-fencing → must pin SDK.
- **Both paths share one immature piece:** sqlite-vec is pre-v1 (0.1.x); LanceDB is alpha.
- **Decision: SQLite-first as lower-risk default; settle SQLite vs LanceDB by golden-set
  benchmark, behind a ~4-method store adapter so the choice is a re-index, not a rewrite.**

### 9.3 Embedding + reranker (Topic 03) — EG2 is a co-finalist, not the winner
- EmbeddingGemma 2 (Apache-2.0, Ollama, 768d) is a legit top-2 pick but its code lead is
  **vendor-self-reported, unreplicated**; **Qwen3-Embedding-0.6B** (Apache-2.0, Ollama)
  beats it on prose and edged it in the one independent mixed eval. openai ranked Qwen3-0.6b
  #1; anthropic+gemini kept EG2 #1.
- **Commit v1 on EG2 @ 768d; run a bake-off vs Qwen3-Embedding-0.6b on our golden set.**
  Store `(model_id, dim, prompt_version, quant)` per vector → model swap is a clean re-embed.
- Dims: **768 (or 512); never 128.** Storage at 200k×768 FP32 ≈ 0.6 GB — trivial.
- Exact-identifier recall is **architectural, not a model choice** → belongs to the lexical
  lane; **pin exact matches above fusion** so a reranker can't demote them.
- **Reranker deferred but architected** — mneme's eval shows hybrid can *drop* R@1 (70.4%)
  below pure dense (74.1%); a cross-encoder recovers it (81.5%). Default = **Qwen3-Reranker
  -0.6b** (Apache-2.0, ChatML template mandatory). **Avoid bge-reranker-v2-m3 on code.**
  Runs out-of-band (Ollama has no rerank endpoint).

### 9.4 Chunking + retrieval (Topic 04) — the one real design change
- **Replace "turn-pair" with the "round/exchange" unit** = one user prompt + ALL assistant
  text + tool activity until the next user prompt. (Turn-pairs shatter on agentic loops.)
- **Don't size to 8K:** target ~256–512 tok, hard cap ~1,024 (EG2's 1,024 sliding window).
- **Three lanes:** dense (EG2) + word-FTS (BM25) + **trigram/extracted-identifier**, with a
  **deterministic regex router** that detects UUID/SHA/path/PR#/CamelCase and pins exact
  hits above fusion. **Tool results → lexical-only lane, never embedded.** Summaries kept,
  indexed separately, down-weighted lexically (never replace raw text).
- **Add small-to-big neighbor expansion + MaxP session roll-up** (cheap, high value).
- **Fusion: own RRF k=60** v1 → weighted/convex (α≈0.4 BM25) after a gold set.
- **Skip at our scale:** late chunking, RAPTOR, per-chunk LLM contextual blurbs, always-on
  HyDE/multi-query, learned-fusion gates, graph memory. Do zero-LLM *structural*
  contextualization (project/branch/date/topic into EG2's `title:` prefix) instead.
- **Eval = the real arbiter:** 50–100 stratified dogfood golden queries (exact-ID / gist /
  code-concept / temporal + a few should-find-nothing); gate on **Pool Recall@50 ≥ 90%**
  before touching rerankers; MRR@10 as the "resume the right session" proxy.

### 9.5 Framework (Topic 02) — no framework; DB-forward confirmed
- Both usable reports rank **no-framework #1** — it IS the recommendation, not a compromise.
- LlamaIndex dedup is **document-granular → actively wrong** for append-only JSONL (whole-
  conversation re-embed on every append). We want chunk-level content-hash + byte-offset
  watermark (~50–100 lines we own).
- Deferred options only: **Haystack 3.x** (query-side, later) · **DSPy** (query-rewrite,
  later). **GraphRAG is hard-blocked** (requires Python <3.14). Avoid `llama-index`
  meta-package + HF integrations (drag torch).

## 10. Revised v1 design

```
Parse      ~/.claude/projects/**/*.jsonl  → byte-offset watermark, tail-parse appends
           (physical line order authoritative; group fragments by message-id; 2.09
            lines/assistant-msg; subagents ranked lower not excluded; skip isCompactSummary)
Archive    mirror raw JSONL into an immutable local store = system of record (index is
           rebuildable/disposable)
Chunk      round/exchange unit, 256–512 tok (cap 1024), structural splits, repeat the
           user-prompt header onto continuations
Embed      ollama EmbeddingGemma 2 @ 768d (bf16/float32 — NEVER float16), asymmetric
           prefixes; cache by (model-fingerprint, content-hash); bake-off vs Qwen3-0.6b
Store      SQLite + FTS5 (word) + FTS5 (trigram) + sqlite-vec + extracted-identifier
           column + chunk-hash/watermark/epoch tables — all in ONE transaction
           (LanceDB kept as benchmarked challenger behind a 4-method adapter)
Retrieve   regex ID-router → 3 lanes → OWN RRF(k=60) with exact-match pinning →
           small-to-big expansion → MaxP session roll-up → (optional) Qwen3-Reranker-0.6b
Surface    one core library + CLI (canonical) + upgrade /session-search skill (policy) +
           optional thin stdio MCP (3 read-only tools: search_sessions / get_session_timeline
           / read_session_turns) — MCP context cost is a non-issue in 2026 (ToolSearch)
Reindex    SessionEnd/PreCompact hooks drive freshness; a stat() reconcile scan is the
           correctness authority; no always-on watcher v1; model change = shadow build +
           atomic flip
Runtime    Python 3.14 via uv venv (PEP-668). NOT Deno (Cloudflare acquired it Oct 2026;
           runtime sunsetting ~Oct 2027).
```

## 11. What changed from the original Option-B lean
1. **Storage softened:** LanceDB → **SQLite-first default**, LanceDB as benchmarked
   challenger (2/3 models + brute-force-is-fine math + own-the-RRF-anyway).
2. **"Native hybrid + rerank" is NOT a DB selection criterion** — own the fusion in ~50
   lines regardless of store; treat reranking as a separate out-of-band stage.
3. **Embedding is a bake-off, not a given:** EG2 vs Qwen3-0.6b decided on our data.
4. **Chunk unit:** turn-pair → round/exchange.
5. **Runtime:** Deno dropped (sunsetting) → Python 3.14 + uv.
6. Confirmed unchanged: local-first/private, hybrid, thin-core-we-own, no framework.

## 12. Immediate actions
- [x] **Transcript-deletion risk: already mitigated** — `cleanupPeriodDays=3650` is set; 203
  older sessions safe. (Tool still archives raw JSONL as system-of-record.)
- [ ] Build the **golden query set** (50–100, stratified) from our own logs — the arbiter.
- [x] **Smoke-test PASSED (2026-11-24)** — `smoke/smoke_stack.py`: Python 3.14 + uv venv;
  sqlite-vec 0.1.9 loads; FTS5 word+trigram available (sqlite 3.50.4); extension-loading
  enabled; ollama EG2 embed → 3-lane store → own-RRF retrieve. All 3 query types (gist /
  code-concept / exact-ID `da983a52`) returned the correct chunk at rank #1. Stack locked:
  **SQLite + FTS5(word) + FTS5(trigram) + sqlite-vec + ollama EG2, own RRF.**
- [ ] Decide invocation surface order (CLI first is agreed; MCP optional-after).

## 13. Open decisions for the human
1. **Storage:** accept SQLite-first (benchmark LanceDB later) — or still prefer LanceDB v1?
2. **Prior art:** build fresh on these learnings, or first fork/benchmark one of
   `SessionFlow`/`mneme`/`qmd` to save runway?
3. **Surface order:** CLI → skill → MCP (agreed default) — confirm.
4. **Embedding bake-off:** run EG2 vs Qwen3-0.6b now, or ship EG2 v1 and compare later?

## 14. Build progress (2026-11-24)

Package: `src/session_recall/` (uv, Python 3.14). All verified against real sessions.

- [x] **parse.py** — round/exchange chunker. Verified: 62c08de0→8 rounds, d63d132d→63
  (exact prompt counts). Thinking stripped, tool_use→digest, tool_results→lexical lane.
- [x] **Schema hardening (quicktype)** — parser relies only on universally-present fields;
  defensive on `parentUuid`/`message`/`isCompactSummary`.
- [x] **embed.py** — ollama EG2 client; model fingerprint; doc `title:…|text:…`;
  per-query prefix (`search result` vs `code retrieval`). *(Gemma gap #1 + #2 wired.)*
- [x] **chunk.py** — structural `title: project·branch·date | text:` header; oversized-round
  split at ~1,024 tok with repeated prompt header on continuations.
- [x] **store.py** — SQLite: chunks + vec0 + fts(word) + fts(trigram) + embed_cache
  (model_fp, content_hash) + files watermark (size/mtime/inode, no device id).
- [x] **ingest.py** — incremental: file-skip on unchanged stat; chunk-skip on unchanged
  hash; vector reuse from cache. Verified: 2 files→115 chunks (71 rounds, 44 splits),
  re-run skipped both files.
- [x] **search.py** — ID-router → 3 lanes → own RRF(k=60) + exact-match pin → MaxP
  session roll-up → resume command. Verified: exact-ID pin, gist, code-concept all #1.
- [ ] **Full-corpus ingest** (235 sessions) — running.
- [ ] **Golden query set + eval harness** (Recall@k/MRR, Pool Recall@50 gate).
- [ ] **CLI polish → /session-search skill upgrade → optional MCP.**
- [ ] **EG2 vs Qwen3-0.6b bake-off.**

## 15. Modernization pass (2026-11-24) — canonical tooling

Done per "use the canonical tool, read docs first" + astral stack:

- **Packaging:** proper uv packaged app (hatchling backend, `src/` layout,
  `[project.scripts] session-recall`). `uv run session-recall` works with no `PYTHONPATH`.
  Deps via `uv add` + committed `uv.lock`.
- **CLI:** **Typer** + **Rich** (`ingest`, `search`, `version`; table output + resume list).
- **Logging:** **structlog** (console now; JSON-ready for the MCP server).
- **HTTP/embed:** **httpx** + **batched** `/api/embed` (list input → N vectors).
- **Config:** **pydantic-settings** (`SESSION_RECALL_*` env / `.env`; e.g. flip
  `EMBED_MODEL` for the bake-off without code changes).
- **Schema (hardened):** `PRAGMA user_version` migration runner on our extension-loaded
  connection; NOT NULL / CHECK / UNIQUE constraints; `embed_cache` `length=dim*4` guard;
  **FTS5 external-content + triggers** (word + trigram lanes auto-synced to `chunks`, no
  text triplication, automatic orphan cleanup) — which also shrinks the index vs the first
  hand-rolled schema (that build hit 761 MB from storing text 3×).
- **Quality:** **ruff** (format + lint) clean; **ty** (astral type checker) passes.
- **Ops:** long runs wrapped in `run-logged` (persistent timestamped logs).

Verified: `uv run session-recall ingest/search` end-to-end; exact-ID pin, gist,
code-concept all correct; `user_version=1`, `integrity_check=ok`, constraints enforced.

## 16. Parallelism / concurrency analysis (DEFERRED — revisit later)

Measured where ingest time goes before optimizing. Conclusion: **embedding is ~95% of
ingest; everything else is noise** → most parallelism ideas don't pay.

- Parse+chunk: whole corpus ≈ **3.6 s** (280 MB/s; 172 MB file = 581 ms). Negligible.
- Embedding: ~15–20k chunks → the bottleneck. DB writes: SQLite single-writer, tens of s.

Verdicts:
- **Parse across files** (multiprocessing) — ❌ skip, saves ~3 s of a multi-min run.
- **Parallel DB writes** — ❌ impossible (SQLite single-writer) and not the bottleneck.
- **Concurrent retrieval lanes** — ❌ skip; a query is one embed call (~14 ms) + µs-ms lane
  queries; parallelizing saves ~2–5 ms.
- **Producer–consumer overlap** (parse→embed→store) — 🔶 marginal (~25 s for real threading
  complexity).
- **Embedding batch size** — ⏳ the one real lever; if ollama does true batched GPU
  inference, bumping `embed_batch_size` is a free config win. MEASURE (throughput vs
  batch {1,8,32,64,128}).
- **Embedding request concurrency** — ⏳ only helps if `OLLAMA_NUM_PARALLEL`>1 converts to
  real GPU throughput (vs time-slicing one GPU). MEASURE (concurrency {1,2,4}).

Key framing: the full ingest is a one-time ~few-minute cost (embed-cache makes re-ingests
near-free; only the EG2↔Qwen3 bake-off repeats it). So optimize for the 2–3×-ever ingest,
not per-query latency. Benchmark must run on a clean ollama (no competing ingest).

Accuracy note (decision 2026-11-24): **parallelism/throughput is accuracy-NEUTRAL** (same
vectors, just faster) → remains a valid future option. The **index-size levers are
REJECTED outright** — because each can reduce precision/recall even slightly, and we will
not trade *any* accuracy for index size (size is a non-issue: 737 MB now, ≈5–10 GB at the
2-yr scale, trivial on a 36 GB machine):
- `trigram detail=none` — would coarsen the trigram lane's ranking. **Won't do.**
- capping / truncating tool-output — would risk exact-identifier recall (an ID in the
  dropped span becomes unfindable). **Won't do.**
If size ever genuinely forces the issue, the only acceptable move is a *lossless* one
(e.g. compression / vacuuming) that provably does not change retrieval — verified on the
eval. No lossy size lever ships.

## 17. Configuration model (implemented 2026-11-24)

Layered precedence: **env (`SESSION_RECALL_*`) > `.env` > `~/.config/session-recall/
config.toml` > code defaults**; CLI flags override per-invocation. Via pydantic-settings
(`TomlConfigSettingsSource`) + Typer. Example: `config.example.toml`.

Tiers:
- **Operational** (env/TOML/CLI): `ollama_url`, `embed_model`, `embed_dim`, `batch_size`,
  `embed_timeout`, `projects_dir`, `db_path`.
- **Per-call** (CLI): `-k`, `--db`, `--since`, `--project`, `--json`, `--log-level`.
- **Quality knobs** (env/TOML, off main CLI — the golden-eval sweeps them):
  `rrf_k`, `pool`, `pin_bonus`, `max_embed_chars`.
- **Locked (code)**: task prefixes, fingerprint composition, schema, ID-router regexes.

Safety invariant (implemented): text-affecting knobs self-invalidate via `content_hash`;
vector-affecting knobs live in `model_fingerprint`; and `store.connect()` **refuses to open
an index whose stored fingerprint ≠ current** (raises with a clear message) — so a model
swap can never silently mix vectors; the bake-off must use a separate `--db`.

## 18. Decision: frontier model is the reasoner/reranker — DROP the dedicated reranker

(Supersedes the reranker in §9.3 and the `Qwen3-Reranker` stage in §10's pipeline.)

Two jobs, two kinds of model, which never compete:
- **Finders** (embedder / reranker): small, specialized, run over the *whole corpus* +
  every query. EmbeddingGemma 2 / Qwen3-Embedding. Must be **local** — embedding the full
  confidential corpus via a cloud API (OpenAI/Gemini/Voyage/Cohere, all excellent) would
  bulk-export it, violating R1. Quality-disqualified only on privacy, not merit.
- **Reasoner**: the frontier LLM the user already uses (**Claude Code / Gemini / GPT**).
  Runs only over the *tiny retrieved slice* (top-k). This is where actual understanding
  happens — the finders exist to put the *right* chunk in front of it.

Consequence: **the frontier model IS the reranker/synthesizer.** If it reasons over the
retrieved pool anyway, a dedicated local cross-encoder (Qwen3-Reranker) is largely
redundant — and the frontier model is a *better* reranker than a 0.6B local one (research
reader 04/05: the calling agent over MCP out-reasons a local 4B). So:

- **Drop the dedicated reranker from the v1 plan.** Instead, return a **generous pool
  (top ~30–50)** so imperfect dense/lexical ranking doesn't matter — the frontier model
  sorts and synthesizes it.
- A dedicated local reranker earns its place ONLY for a pure-CLI path with no model in the
  loop (terminal glance at ranked results). Optional, not v1.
- **Still stands:** the EG2-vs-Qwen3-**Embedding** bake-off (the *finder* choice), decided
  by the golden eval.

Privacy posture this encodes: never bulk-export the corpus (local embed); only ever surface
small retrieved slices to the model the user already trusts. The natural home for "frontier
model reasons over the pool" is the **MCP surface** (`search_sessions` → Claude reasons) —
deferred to when we start using the tool.

## 19. First eval results (2026-11-24) — v1 validated

Full corpus: 235 files → **182 sessions, 16,543 chunks**, integrity ok, index 737 MB,
ingest 18.8 min (16,402 embeds; real chunks ~69 ms each, not the short-probe 14 ms).
Golden set: 12 graded queries (gist/code/exact) + 1 negative, `eval/golden.toml`.

```
cohort    n   R@1   R@5   R@10  MRR@10  Pool@50
overall  12  0.67  1.00  1.00   0.833    1.00
code      3  1.00  1.00  1.00   1.000    1.00
exact     4  0.50  1.00  1.00   0.750    1.00
gist      5  0.60  1.00  1.00   0.800    1.00
negative: "how to bake sourdough" → top score 0.028 (garbage → near-zero)
```

Reading:
- **Pool Recall@50 = 1.00 and R@5 = 1.00** — the right session is *always* retrieved and
  *always* in the top 5. The retrieval ceiling is perfect: chunking / tokenizer / 3-lane
  hybrid miss nothing. **Pool-recall gate (≥0.90) PASSES.**
- **R@1 = 0.67; the misses are all rank-2** — usually edged by a broad
  meta-session (one that discusses every topic) or a sibling session on the
  same subject.
- **This validates §18 (frontier-as-reranker):** retrieval reliably puts the answer in a
  ≤5 pool; the frontier model picks #1 from 5 trivially. A dedicated reranker would only
  nudge rank-2→1 — marginal — confirming it was right to drop from v1. (The eval is the
  switch: if Pool@50 were high but R@5 low, we'd revisit.)
- Negatives score near-zero → no false confident matches.

Status: **core tool complete** (ingest · hybrid search · eval, all canonical + measured).
Deferred by choice: MCP surface (wire when we start using it), EG2-vs-Qwen3 bake-off (lower
priority now that retrieval already ceilings at Pool@50=1.00), opt-in `--rerank` flag.

## 20. Surface decision (2026-11-24): CLI + `--json` is the agent surface, not MCP

The agent (Claude Code) lives in a shell, so a PATH CLI gives it the **same affordance as an
MCP tool plus "code mode"** — it can pipe to `jq`, filter by score, loop queries, chain
search→resume, and combine with other CLIs, none of which a fixed `search_sessions(query,k)`
MCP schema allows. Also: no server lifecycle, no schema-token cost, transparent bash in the
transcript, and one surface for humans *and* agents. MCP's only edge is non-shell GUI
clients + permission allow-listing.

Decision: **CLI is primary; MCP downgraded to optional-for-GUI (further deferred, maybe
dropped).** This delivers the §18 "frontier model reasons over the pool" design better:
Claude runs `session-recall search --json`, reasons over the JSON, composes the next query
in code.

Implemented: `uv tool install --editable .` → `session-recall` on `$PATH`, runs from any
cwd against the default index. Discoverability **done**: global model-invocable skill
`~/.claude/skills/session-recall/SKILL.md` (v2; semantic successor to the grep-based
`session-search`, left untouched) — Claude Code auto-invokes it on "that session where
we…"-type references and reasons over the returned pool. (Startup ~1.2s CPU cold —
acceptable; lazy imports a later polish.)

Also done this pass: `.gitignore` (never commit the rebuildable 737 MB index / `.venv` /
`.env` / logs / `.playground`); stable session-level `project` label (first-round cwd
basename, query-side, no re-index); `version` reads package metadata. Incremental verified
on the full corpus (234 skipped, only this live session re-indexed as it grew).

## 21. Freshness: manual refresh + an index cursor (2026-11-24)

Decision: **manual refresh for now**, Claude Code `SessionEnd`/`PreCompact` hook deferred.
To make manual refresh informed, added `session-recall status` — the index **cursor** vs
Claude Code's current sessions: indexed-vs-on-disk file counts and how many are
**new / changed / removed** since the last ingest (`--json` for the skill). The current
in-progress session always shows as `changed` (it grows as you talk) — expected.
The `session-recall` skill now checks `status` before trusting results for recent work and
runs `session-recall ingest` (incremental, seconds) to refresh. Hook automation is a clean
future drop-in on top of this same `ingest`/`status` core.

## 22. `show` command — closes the search → read → reason loop (2026-11-24)

`session-recall show <session|prefix> [--round N | --rounds N-M] [--json]` reads a session's
**clean rounds** (user prompt + assistant text + tool digests) straight from the index — no
`claude --resume` (context switch) and no parsing the raw `.jsonl` (noise / 176 MB). This is
the "read" step of the agent code-mode loop: `search --json` (find) → `show --round N`
(read the exact content) → reason inline. Nearly free to build since the index already
stores the cleaned round text. Verified: search→show on a real session returned the exact
round's content with no resume. The skill can now find *and* hand itself the content.

## 23. Data location — XDG, platformdirs, and why we chose `~/.session-recall`

For a distributable tool, "where do the index + config live?" must make no assumption about
a user's machine. Three options, and what each means:

**XDG Base Directory Specification** — a freedesktop.org (Linux) standard that says *where*
apps put files, via env vars with defaults:
- `$XDG_CONFIG_HOME` → config (default `~/.config/`)
- `$XDG_DATA_HOME`   → data that should persist (default `~/.local/share/`)
- `$XDG_CACHE_HOME`  → disposable cache (default `~/.cache/`)
- `$XDG_STATE_HOME`  → logs/state (default `~/.local/state/`)
Benefits: keeps `$HOME` uncluttered (no pile of `~/.foo` dot-dirs) and **separates config
(small, precious, backup-worthy) from data (large, regenerable) from cache (disposable)**.
It's a Linux convention — macOS and Windows don't natively follow it.

**platformdirs** — a Python library that returns the *correct per-OS* directory for each of
those roles, following each platform's own convention: Linux → the XDG paths (honoring the
env vars), macOS → `~/Library/Application Support` (data) / `~/Library/Caches`, Windows →
`%LOCALAPPDATA%` / `%APPDATA%`. So: **XDG is the Linux spec; platformdirs is the library that
does the native-correct thing on every OS** (it's a superset — XDG on Linux, Apple/Windows
conventions elsewhere), and still respects `XDG_*` overrides.

**Our choice (for now): `~/.session-recall/`** — a single visible dot-dir in `$HOME` holding
`config.toml` + `index.db`, relocatable via `SESSION_RECALL_HOME`.
- Pros: dead simple, everything in one obvious place a dev can find/inspect/delete; trivial
  mental model; one env var to move it all.
- Cons vs XDG/platformdirs: clutters `$HOME` with a dot-dir, and does *not* separate the
  small precious config from the large regenerable index (you can't back up config without
  the 737 MB db, nor easily put the big index on another volume).
- Verdict: acceptable for a single-purpose internal tool. **Migrating to platformdirs later
  is a ~2-line change** (swap the `APP_HOME` default to `platformdirs.user_data_dir` /
  `user_config_dir`), and `SESSION_RECALL_HOME` already lets power users relocate today.

Also in this pass (productionization): removed all per-user paths (default db was a personal
dir; skill referenced a personal project home); lowered `requires-python` to ≥3.13; friendly
errors when ollama is unreachable or the model isn't pulled; `store.connect()` creates the
app home on first use; generic README (clone + `uv tool install .`) and an in-repo
`skill/SKILL.md` for teams to install.

## 24. Index levels, the giant-session bias, and skill-aware mitigation (2026-11-24)

**Levels.** The atomic indexed unit is a **round-level chunk** (one user prompt + assistant
text + tool digests, split if >~1024 tok) — not the prompt alone, not the whole session.
Dense + FTS **match at chunk granularity**; results **roll up to session granularity** via
MaxP (a session scored by its best chunk, returned with the best round pointer). So
**index level (chunk) ≠ output level (session)**; `show` drops back to round granularity.

**Bias found by reasoned judging (not the mechanical eval).** MaxP favors **large sessions**:
a 2,651-round session has far more chunks → more chances to own the "best chunk," so it
takes rank-1 on many queries even when a smaller, focused session is the real answer (e.g.
a narrow-topic query ranked a 1,462-round catch-all session above the dedicated
investigation for that topic). `R@5=1.00` hid this because the right answer was still in the pool (at #2).

**Mitigation chosen: skill-aware reasoner, not a scorer hack.** Consistent with §18
(frontier model is the reranker): rather than contort MaxP, we (1) expose a **size signal**
— `session_rounds` per result + `r{matched}/{total}` in the table/JSON — and (2) teach the
skill to *not trust rank-1*, weigh the whole pool, spot over-general giants (high
`session_rounds`, deep `round_index`), give focused sessions a fair look, and verify by
`show`-ing content. Retrieval's job is only to get the answer into the pool (it does:
Pool@50=1.00); the aware reasoner picks the right one. A size-normalized MaxP remains a
possible later code fix for the no-model-in-loop CLI-glance path, eval-gated.

**Within-session / scoped search (implemented).** Scope is a spectrum — global → a
collection → one session — unified under one repeatable `--session` option on `search`:
- **omit `--session`** → global, **session-level** roll-up ("which session").
- **`--session X` (repeatable)** → scope to the union of matching sessions, **round-level**
  output ("which exchange"), ranked by brute-force dense cosine over the set's chunks +
  exact-identifier pin, each with a `show` command. Tolerant: unresolved ids warn and are
  skipped; all-unresolved is a clean error. This is the drill-down "dig" tool
  (`search "Y" --session X` = "find the exchange in X about Y") and completes the loop:
  global find → scoped find → `show` read → reason.

## 25. CLI surface tidy-ups (2026-11-24, current state)

- **`resume` field removed** from search output (JSON + table). It was redundant: every
  result still carries `session_id` + `cwd`, so to continue a session interactively you
  construct `cd <cwd> && claude --resume <session_id>` yourself. The skill was updated to
  match (it no longer tells the model to use a `resume` field). (Earlier doc sections that
  mention a "resume list/command" describe the state at the time and are left as history.)
- **`session-recall guide`** added — a holistic, readable overview (what it is · the levels ·
  the scope spectrum · the find→read→reason workflow · commands · config · examples). Help is
  now layered: `--help` (command list, points to guide) → `guide` (overview) → `<cmd> --help`
  (full options). Rendered via Rich (which also formats the search table / `--help`).
- **`search` output is now a complete, uniform envelope** (API-complete, not a side-channel
  warning). Every `--json` response has the same keys:
  `{query, route, pins, mode, granularity, requested, resolved, unresolved, results}`.
  `mode` = global|scoped, `granularity` = session|round, and the resolution outcome is carried
  *in* the response: `requested` (the `--session` prefixes or null), `resolved`, `unresolved`
  (prefixes that matched nothing). A no-match is a valid empty `results: []` at **exit 0** —
  never an error, including the all-unresolved case. The human (non-JSON) path shows the same
  info as a `unresolved (skipped): [...]` line + table. This replaces the earlier design where
  "no index match for: [...]" was a console-only warning absent from the JSON.

## 26. Skipped / rejected / deferred — consolidated ledger

The governing principle (set with the user): **performance / size / quality changes ship only
if they are accuracy-neutral or strictly additive AND eval-proven. Anything with the
*potential* to reduce precision/recall is rejected, no matter the other upside.**

### A. REJECTED outright — lossy tradeoffs (can reduce precision/recall)
- **trigram `detail=none`** — would coarsen the trigram lane's ranking (§16).
- **capping / truncating tool-output** — would risk exact-identifier recall (ids in the
  dropped span become unfindable) (§16).
- **identifier-extraction lexical lane** (splitting camelCase → component words) — precision
  risk via common-component dilution (`impl`/`service`/`create` become match-everything) +
  BM25 TF/length distortion; and the gap is already covered by EmbeddingGemma subword vectors
  + the trigram lane. Verified `unicode61` already splits snake/kebab/path; only camelCase
  stays glued, and that's double-covered.
- **finer chunk target (512 vs 1024 cap)** — can hurt recall on holistic queries, produces
  more chunks → amplifies the giant-session MaxP bias, and costs index/embed. Tuning dial;
  left at default.
- **weighted / convex fusion (α-tuned) instead of RRF** — a ranking change that can regress;
  needs α-tuning (overfits a small gold set) + cross-lane score normalization (fragile). RRF
  is the tuning-free, scale-free, robust default.
- **size-normalized MaxP roll-up (code fix for the giant-session bias)** — chose the
  skill-aware reasoner instead (§24); a code fix stays possible only for the no-model CLI
  path, and only if eval-proven.

### B. DEFERRED by choice — not lossy, addable later
- **MCP surface** — CLI + "code mode" is superior for a shell agent (§20); MCP only earns
  its keep for non-shell GUI clients.
- **EG2-vs-Qwen3-Embedding bake-off** — retrieval already ceilings (Pool@50=1.00); low
  expected delta; it only *measures*, so safe but low priority. One-liner when wanted.
- **Qwen3-Reranker / `--rerank` flag** — frontier-model-as-reranker covers it (§18); a local
  reranker only helps a no-model-in-loop CLI glance.
- **parallelism / throughput** (batch-size tuning, request concurrency) — accuracy-neutral,
  purely ingest speed; revisit only if the one-time ingest cost matters (§16).
- **SessionEnd / PreCompact auto-freshness hook** — manual refresh + the `status` cursor
  chosen for now (§21); the hook is a clean drop-in on the same core.
- **byte-offset tail-parse** of huge growing files — perf only; whole-file re-parse is fine
  at current sizes (176 MB → 581 ms).
- **raw-JSONL archive / low-`cleanupPeriodDays` warning** — mitigated (the index stores the
  content, so `show` works even if raw files are later deleted; user has `cleanupPeriodDays
  =3650`); courtesy feature only.
- **platformdirs / XDG data location** — `~/.session-recall` chosen for now (§23); swapping
  to platformdirs is a ~2-line change.

### C. NOT DONE — scope / user choice
- **Tests** — user declined for now. Would be the clearest POC→production step (parse
  edge-cases, oversized-split, RRF, migration, fingerprint + NaN guards, scoped envelope).

### D. Rejected during the research phase — never on the table (research said skip)
- per-chunk LLM contextual blurbs (used zero-LLM structural `title:` header instead);
- RAPTOR trees, late chunking, always-on HyDE / multi-query expansion, learned/LTR fusion;
- graph memory (GraphRAG / LightRAG) and summary-based memory (mem0 / claude-mem) — they
  strip the exact identifiers this corpus depends on.

### Adopted for contrast (the safe ones)
Pure-additive / accuracy-neutral items we *did* take: round/exchange chunking, 3-lane hybrid
+ RRF + exact-pin, MaxP roll-up, model-fingerprint guard, NaN/dim embed guard, the
`status` cursor, scoped `--session` search, and **small-to-big neighbor expansion**
(`search --context N` / `-C N` — attaches the ±N neighbour rounds of each hit as a `context`
field *after* ranking; presentation-only, never changes what matches or ranks; implemented
2026-11-25).

## 27. Verbatim-read gaps audit (2026-11-25)

All **14 completed** deep-research reports were read verbatim (3 models × topics 01–05;
`anthropic/01.ongoing.md` is a 0-byte stub that never finished — nothing to read). The
earlier pass relied on subagent reconciliations; this pass is the full text, end to end, so
"nothing-missed" is now a verified claim, not an assertion. Findings below are cross-checked
against the actual code and tagged by the governing principle (§26).

### A. Verbatim read CONFIRMED every core decision — no change
- **SQLite + FTS5(unicode61+trigram) + sqlite-vec** is a validated *peer* to LanceDB at our
  scale, not a fallback. scrydb (arXiv:2608.24060, *"SQLite is Enough"*, Aug 2026) and the
  MemX benchmark (FTS5 1–3 ms at 100–220 k rows) back it directly; gemini/01 calls it a 55/45
  near-tie where **SQLite wins the four axes we actually weight** (single-file atomic
  transactions across watermark+FTS+vectors, decade format stability, exact-token UX, Deno+
  Python). Our raw-vector-blobs-behind-an-adapter posture is exactly the recommended hedge.
- **No framework** (DB-forward, ~300–500 LOC owned) — unanimous across all three topic-02
  reports. LlamaIndex/LangChain/Haystack ingestion are document-granular; append-only JSONL
  wants chunk-level content-hash identity, which we have.
- **EmbeddingGemma 2**: asymmetric task prefixes, keep 768-dim, **never float16** (silent
  NaN) — we have the NaN/dim guard. Context is **8 K** (the Ollama "256 K" header is wrong);
  our ~1024-char cap sits well inside.
- **Round/exchange chunking** — LongMemEval (ICLR 25), SeCom (ICLR 25), ReFind (2026) all
  find user-initiated rounds beat both turn-pairs and whole-session. Matches `chunk.py`.
- **RRF k=60**, dense+word+trigram lanes, **exact-ID pinning**, **MaxP roll-up**,
  **small-to-big neighbour expansion** ("adopt first" in openai/04) — all confirmed as the
  right v1; convex/weighted fusion and rerankers correctly deferred behind a gold set.
- **Exact identifiers are architectural, not a model choice** — "no embedding model should
  own exact-token recall"; the lexical lane + pin must carry it. Matches our design.

### B. Real gaps the verbatim read surfaced — ranked, tagged
1. **Cross-session result duplication (7.9 %, measured) — SAFE, highest-value fix.**
   Forked/copied sessions replay earlier turns into new files → duplicate chunk *rows* →
   duplicate *results*. (Same-session `--resume` appends to the *same* file, so that path is
   already fine.) `embed_cache` already dedups the embedding *work* by (model_fp,
   content_hash), but we still emit duplicate result rows. Fix at roll-up time: collapse hits
   sharing a `content_hash`, keep a provenance list of the sessions they came from. Strictly
   additive, *improves* precision (removes dup noise), zero recall risk. **Recommend shipping.**
2. **Append-only raw-JSONL archive — SAFE; elevate from §26-B "courtesy" to a real rec.**
   The single most-repeated operational recommendation (both topic-05 reports + prior art
   cass/mneme). Framing is stronger than ours: *raw archive = immutable source of truth; index
   = 100 %-rebuildable projection.* Empirical teeth: a SkyWalking audit found **330 of 345**
   sessions had no surviving main transcript (Claude Code's default 30-day `cleanupPeriodDays`).
   Our mitigation ("index stores content; `show` works; *I* have 3650") does **not** protect a
   teammate who installs the tool without that setting, and we persist only
   `embed_text`/`lexical_text`/`user_prompt` — not raw bytes — so we **cannot re-chunk
   differently later** or recover dropped content. For the distributable-internal-tool goal
   this is a genuine durability gap. Additive, zero precision risk.
3. **`doctor` command — SAFE; highest-value production addition.** Named explicitly in both
   topic-05 reports (cass `doctor`, haiku-rag `doctor`). Preflight: Ollama reachable, model
   pulled + digest matches fingerprint, Python-sqlite links an **extension-enabled** SQLite,
   DB integrity (`PRAGMA quick_check`), index backlog. We have `status` (backlog/cursor) but
   no health check. For devs installing it cold this converts confusing tracebacks into one
   actionable line. Additive.
4. **macOS Homebrew-Python + sqlite-vec extension gotcha — DOC/doctor.** Apple's system
   libsqlite3 disables loadable extensions; the interpreter must link extension-enabled
   Homebrew SQLite or `sqlite-vec` won't load. A real teammate install-failure we never hit
   (our box works). Belongs in README + the `doctor` check. No code-path risk.
5. **Richer per-vector provenance — SAFE, additive metadata.** Research wants each vector
   stamped with model tag **+ immutable digest**, quantization, dim, prompt-template version,
   tokenizer version, normalization, `chunker_version`, `parser_version` ("EG2 as a label
   isn't enough to reproduce years later"). We have `model_fingerprint = model|dim|
   prompt_version` — good but coarse. Adding ollama digest + `chunker_version`/`parser_version`
   columns strengthens the atomic model-migration story (backfill sibling table → flip).
6. **Subagent transcripts excluded — EVAL-GATED (has a precision dimension).** `discover()`
   drops `/subagents/` files entirely; we do capture *inline* `isSidechain` records on the
   main transcript. Research (anthropic/05, gemini/05, obra/episodic-memory): `isSidechain` is
   unreliable (absent on 28.7 % of records in the audit), so identify subagents by **path**
   and **include but de-rank** them, don't drop. Dropping risks a real recall gap (a subagent
   may hold the only copy of a finding); including risks surfacing noise. Per §26, test behind
   a flag with eval before shipping — do **not** auto-adopt.
7. **Compaction summaries dropped — EVAL-GATED.** `parse.py` skips `isCompactSummary`.
   openai/04 + anthropic say keep them as `kind=summary`, dense-index them at **lower lexical
   weight** (so a generated token can't outrank a raw-log occurrence), resolve back to raw
   rounds; treat `compact_boundary` as a clean chunk boundary. Additive *only if* down-weighted
   — otherwise generated text pollutes the exact-match lane. Eval-gate it.

### C. Minor / confirm-only (no action beyond a doc note)
- **Backups:** never raw-`cp` a live WAL DB; snapshot via `VACUUM INTO` / `sqlite3_rsync`,
  verify with `quick_check`. (We already open WAL + `synchronous=NORMAL` + `busy_timeout=5000`
  + `foreign_keys=ON` — verified in `store.connect`.) Doc note for the archive/backup section.
- **Secret hygiene:** transcripts routinely contain pasted `.env`/tokens; for a shared tool,
  note "don't put `~/.session-recall` in unencrypted cloud sync" + optional output redaction.
- **Recency weighting / time-aware filtering** — LongMemEval shows +11.4 % on temporal
  queries *but only with a strong time parser*; weak parsers regress. Precision risk → stays
  rejected, consistent with §26-A.
- **Qwen3-Embedding-0.6B bake-off** (gemini/02 ranks it the #1 challenger to EG2) — still the
  deferred §26-B measure-only item; retrieval already ceilings (Pool@50=1.00), low expected
  delta.
- **launchd nightly `PRAGMA optimize`** — perf hygiene only; irrelevant at current size.

### D. Net
Reading the full text **reversed no decision** and **found no missed lossy-vs-safe
misjudgement**. It did elevate four strictly-additive, precision-safe items worth doing for
the *distributable* goal — **(1) cross-session result dedup, (2) raw-JSONL archive,
(3) `doctor`, (5) richer provenance** — plus two eval-gated recall questions
(**(6) subagents, (7) compaction summaries**) that must prove out on a gold set before
shipping, exactly per the governing principle. None of these were visible at the
reconciliation layer; all are now on the table with their evidence.

## 28. Implemented from the §27 audit (2026-11-25)

Shipped the three SAFE items the user approved; the raw-JSONL archive (§27-B2) was
**declined as a deliberate non-goal** (noted here so it isn't re-proposed).

- **Cross-session result dedup** (§27-B1) — global `search()` now collapses sessions whose
  best chunk shares a `content_hash` into one hit, recording the rest as an `also_in`
  provenance list on the result. New `dedup: bool = True` kwarg (default preserves behaviour;
  exists so the eval can A/B it). **Eval-proven accuracy-neutral:** on the 18-query golden
  set, dedup OFF vs ON are byte-identical — R@1=0.556, R@5=1.00, R@10=1.00, MRR@10=0.7639,
  Pool@50=1.00 — because it only collapses genuine forked/boilerplate duplicates, never a
  content answer. Verified it fires: a search for the `/add-configuration-settings`
  boilerplate collapsed **5 sessions → 1 hit + 4 `also_in`**. Surfaced in the human table as
  `(+N forked copy/ies)` and in `--json` via the `also_in` field (SKILL.md updated).
- **`doctor` command** (§27-B3) — new read-only preflight (`src/session_recall/doctor.py`):
  ollama reachable · embed model pulled (+digest) · `sqlite-vec` loads (with the macOS
  system-SQLite extension gotcha as the hint) · DB integrity (`quick_check`) · index size ·
  provenance drift · freshness. `--json`; exits non-zero only on a hard `fail`. NOT wrapped
  in `_clean_errors` (that decorator catches `RuntimeError`, and `typer.Exit` subclasses it —
  wrapping would reprint `Exit(0)` as `error: 0`).
- **Richer provenance** (§27-B5) — `PARSER_VERSION` (parse.py) + `CHUNKER_VERSION` (chunk.py)
  constants, and the live ollama **model digest**, are now stamped into `meta` on every
  ingest via `ingest.record_provenance()`, which warns on drift (old≠new with chunks present
  → re-ingest). Deliberately kept OUT of `model_fingerprint()` so the existing index stays
  valid (no forced rebuild) and the embed-cache key stays deterministic/offline; the
  content_hash already handles text changes, and the digest is a drift *warning* + `doctor`
  signal rather than a hard cache key (tightening to a hard guard is a future option if the
  `embeddinggemma-2:270m` tag ever mutates in practice). `store.set_meta`/`get_meta` added.

Declined: **raw-JSONL archive** — user's call; the index already stores the processed text
(so `show` survives source deletion), and the durability/re-chunk argument didn't outweigh
the added moving part for this deployment. Left documented in §27-B2 as the known tradeoff.

Still eval-gated, not shipped: subagent inclusion (§27-B6), compaction-summary keep-and-
down-weight (§27-B7) — both have a precision dimension and need gold-set proof first.

## 29. Subagent inclusion — eval-proven and shipped ON (2026-11-25)

§27-B6 resolved. The corpus check settled both eval-gated items:
- **#7 compaction summaries — dropped.** `grep` found **0** `isCompactSummary` records in the
  whole corpus; nothing to index, no recall to gain, un-provable. Left documented in §27-B7
  for a corpus that has them; not built.
- **#6 subagents — implemented with parent-attribution + de-rank, proven, default ON.**

**Why the precision dimension mostly evaporated.** Subagent conversation records carry
`sessionId` = their **parent** session id (and the `fork-context-ref` header carries
`parentSessionId`); the parent's main transcript is already a top-level session. So a subagent
chunk is **attributed to its parent** at roll-up (group key = `parent_session_id or
session_id`) — it reinforces an already-plausible session instead of appearing as a new one.
It keeps its **own** `session_id` (the `agent-…` filename) so chunk identity never collides
with the parent's rounds and `show` reads it directly; it's flagged `is_sidechain` and
**de-ranked** by `sidechain_weight=0.85` so it only wins when clearly more relevant.

**Implementation.** `include_subagents` (config, default **True**); `discover()` adds
`…/subagents/*.jsonl` via rglob (they nest deeper than one level); `parse_session` detects
subagent files by path, forces `is_sidechain=True`, and records the parent id; migration
**0002** added a nullable `parent_session_id` column (existing rows migrate untouched → NULL
→ group by `session_id`, i.e. the no-subagent path is a verified no-op); `search()` hydrates
parent/sidechain, de-ranks, rolls up by parent, and labels the row from the parent's
cwd/size. Results expose `is_sidechain` + `parent_session_id` (SKILL.md updated; human table
shows `(subagent)`).

**Evidence (A/B on the 18-query golden set; treatment = main index copy + subagent ingest,
+546 files / +1,774 chunks ≈ +11%):**

```
                overall R@1   MRR@10   exact R@1   R@5/R@10/Pool@50   negative
baseline            0.56       0.764      0.29        1.00/1.00/1.00     ~0.03
+subagents          0.67       0.819      0.57        1.00/1.00/1.00     ~0.03
```

No regression on any query; two exact queries moved rank-2→1; no gold answer displaced by a
subagent. Honest caveat: the R@1 lift is partly a second-order effect of the larger candidate
pool changing lane compositions — the firm claims are **no regression + proven new recall**,
not a guaranteed universal gain. **Recall gain proven directly:** a genuinely subagent-only
chunk (content-hash absent from every main chunk) surfaces at rank 1, tagged
`[SUBAGENT→<parent>]`, invisible in the baseline. This clears the governing principle's gate
(eval-proven neutral-or-better AND additive), so the default was flipped ON (user decision),
and the main index re-ingested once to populate subagents (incremental; existing chunks
skipped, shared text cache-hit).

## 30. Evaluation program — Phase 1 (2026-11-25)

Scaled the eval from **18 hand-labeled queries → 2,169 labeled queries** plus invariant and
operational suites, entirely offline. Research prompt for the field survey:
`.playground/research/06-evaluation-program.md`. Full design rationale: that prompt + the
reframe below.

**Reframe (the North Star).** Because the downstream consumer is a frontier LLM reranking the
pool (§18), the metrics that matter most are **Pool Recall@k** (is the answer in the pool the
model reasons over?) and **calibrated abstention** (return nothing when absent) — not R@1.
R@1/MRR/nDCG are component diagnostics.

**Ground-truth engine (self-labeled, retriever-independent).** Labels come from a substring
oracle over `chunks.lexical_text` (fast via the trigram index), never from the retriever under
test. Gold is an **equivalence set** (subagent→parent collapsed, forks merged) so dedup and
subagent attribution are scored correct, never penalised. Generators (`eval/generators/`):
- `mk_known_item.py` — 800 discriminative exact-identifier queries, 100 each × 8 subtypes
  (uuid/sha/pr/jira/path/env/camel/snake), gold = oracle.
- `mk_negatives.py` — 150 negatives: synthetic-absent (right shape, not present) + near-miss
  (real id perturbed one char, verified absent) → the hard abstention cases.
- `perturb.py` — 1,200 robustness perturbations (lower/typo/truncate/wrap), gold preserved.

**Harness (`evaluate.py`, CLI `eval --corpus`).** Equivalence-set matching on `session_id` OR
`parent_session_id`; metrics R@{1,5,10,20,50}, MRR@10, nDCG@10, Pool@{20,50}; **abstention
AUROC** (answerable vs negative by top-1 score); **bootstrap 95% CIs**; per-cohort gates;
capped miss dumps.

**Invariant + operational suites (`checks.py`, CLI `check`).** 9 properties that must hold
regardless of scores: pin→rank-1, determinism, dedup soundness (also_in only ever shares the
winner's content_hash — no false merge), subagent attributed+readable, bogus-scope→empty-not-
error, fresh-DB-at-latest-schema, provenance stamped, content_hash stable, parse monotonic.
**All 9 pass.**

**Results (full corpus, main index):**
```
cohort          n     R@1   R@5   R@10  MRR    nDCG   Pool@50
overall        2018   0.79  0.86  0.90  0.822  0.834  0.91     (R@1 95% CI [0.77,0.81])
exact:uuid/sha/env      1.00  …                                 (near-perfect)
exact:camel/jira/snake  ~1.00
exact:path     100    0.97
exact:pr       100    0.84                                      (weakest exact: "PR 339" space-tokenised)
perturb:lower  183    0.99
perturb:wrap   389    0.93
perturb:truncate 267  0.78
perturb:typo   361    0.12  0.35  0.46  0.219  0.274  0.54      ← headline weakness
abstention AUROC = 0.872 (weak)   pos̄ 0.69 vs neḡ 0.12
```

**What the scaled eval revealed (invisible at N=18):**
1. **Typo robustness is poor** — a single-char typo in an identifier is largely unrecoverable
   (Pool@50=0.54). Cause: the trigram lane does *substring/phrase* matching, not fuzzy
   trigram-overlap, so a mangled token has no literal substring to hit; and a dense embedding
   of a garbled identifier is noise. This is a genuine limitation, now *measured*. A fix (a
   fuzzy / edit-distance lane) carries a precision cost → **eval-gated, deferred**; the point
   is we can now judge any such attempt.
2. **Near-miss abstention is weak** (AUROC 0.872) — perturbed-real-id negatives share trigrams
   with real content and score above true off-topic negatives (which reject cleanly: neḡ
   0.12). A calibration/threshold layer is the lever, now measurable → deferred.
3. **CIs are now tight** (R@1 [0.77,0.81] at N=2018 vs the golden set's [0.44,0.89] at N=18) —
   exactly the reason to scale: 2-point deltas are now distinguishable from noise.
4. Exact-identifier recall is essentially solved (pin + trigram); `exact:pr` is the one soft
   spot (space in "PR 123" tokenises awkwardly).

**Phase 2 (deferred; judge TBD per user "decide at Phase 2"):** gist paraphrase-generation +
LLM-judge for unlabeled semantic queries; a graded multi-answer set for real nDCG;
mined-from-usage corpus (needs opt-in query logging). None shipped; all designed in the
research prompt.

Governing-principle note: the generators/harness/suites are **additive tooling** (no retrieval
path changed), so they ship freely; the two weaknesses they surfaced (typo lane, near-miss
calibration) are precision-risky fixes held behind the eval, exactly as intended.

### Fuzzy-lane A/B result (2026-11-25)

Built the fuzzy lane behind a default-off flag (`search(fuzzy=False)`, `config.fuzzy_weight
=0.3`, `_fuzzy_tri` = trigram-OVERLAP over the existing `fts_tri` index, de-ranked so the
exact pin always dominates) and A/B'd the full corpus fuzzy-off vs fuzzy-on
(`.playground/ab_fuzzy.py`):

```
cohort            n     R@1 off→on          Pool@50 off→on
perturb:typo     361    0.12 → 0.37 (+0.24)   0.54 → 0.93
perturb:truncate 267    0.78 → 0.84           0.97 → 0.97
exact:* (×8)     800    all 1.00/0.97/0.84 → UNCHANGED (+0.00 every cohort)
gist               8    0.62 → 0.62 (+0.00)
overall         2018    0.79 → 0.84           0.91 → 0.98
abstention AUROC        0.872 → 0.838 (-0.033);  neg top-score mean 0.12 → 0.28
```

Read: fuzzy **triples typo R@1 (0.12→0.37) and lifts typo Pool@50 0.54→0.93**, while **every
exact cohort is byte-for-byte unchanged** (the de-rank + pin dominance works exactly as
designed — a correctly-typed identifier is never affected). Cost: abstention AUROC drops
0.033 because near-miss negatives now match more (their top-score mean rose 0.12→0.28). That
cost only applies when fuzzy is engaged — so as a **per-call opt-in (default off)** it's free
for normal use and paid only by a caller who has said "I may have mistyped, find near matches"
(who *wants* near-miss leniency anyway).

Caveat: the precision guard is well-established on exact queries (n=800, all unchanged) but
**under-measured on semantic/gist** (n=8 only). A Phase-2 gist set should confirm fuzzy doesn't
pollute NL queries before fuzzy could ever be considered for default-on.

Verdict: clears the bar as an **opt-in** feature. The lane ships dormant (default off =
proven identical). Promotion to a user-facing `--fuzzy` flag + envelope `mode` + skill
escalation (exact first → retry fuzzy if thin) is the Phase-B step, pending the gist check and
a go-ahead.

### Phase B shipped (2026-11-25): `--fuzzy` + `--min-score`, opt-in

Both are per-call, default-off, so the default path is **proven unchanged** (full-corpus eval
with both off reproduced overall R@1 0.79 / MRR 0.822 / Pool@50 0.91 / AUROC 0.872 exactly).
- **`search --fuzzy`** — engages `_fuzzy_tri` (de-ranked). Results expose a per-hit `fuzzy`
  flag (true only when the winning chunk matched *only* via the fuzzy lane, i.e. an
  approximate identifier match), rendered `(fuzzy)` in the table. Verified: a typo'd
  `CacheManagrImpl` keeps the exact gold session at rank 1 (`fuzzy:false`) and adds
  the second gold session lower down tagged `fuzzy:true` — exact never displaced.
- **`search --min-score F` / `-m`** — pure post-filter dropping results below score F
  (default 0 = no-op); applies to global and scoped; empty is a valid empty. It's the
  abstention *control* (lets a caller demand confident hits); it does not raise the AUROC
  ceiling (that needs score calibration).
- Envelope gained `fuzzy` + `min_score`; SKILL.md teaches the escalation ("exact first; retry
  `--fuzzy` if empty/thin; fuzzy hits are approximate — verify"). `search_scoped` gained
  `min_score`. All 9 invariant/operational checks still pass; lint + types clean.

Still open: Phase-2 gist set (to measure fuzzy's effect on semantic queries, currently n=8)
before fuzzy could ever be considered for default-on; score calibration for the near-miss
abstention ceiling.

### Phase 2 results (2026-11-25): gist set + abstention ceiling — both resolved by measurement

Generated a 150-query **gist cohort** with a LOCAL model (`qwen2.5:3b` via ollama;
`mk_gist_llm.py` paraphrases real prompts into vague "from memory" recollections in different
words; gold = source session, labels noisy-but-direction-valid). Now rides along in
`eval --corpus`. Two evaluations:

**Gist at scale + fuzzy precision guard (`.playground/ab_gist_fuzzy.py`):**
```
fuzzy OFF: n=150  R@1 0.45 (CI 0.37-0.53)  R@5 0.65  R@10 0.77  MRR 0.538  nDCG 0.592  Pool@50 0.89
fuzzy ON : n=150  R@1 0.43 (CI 0.36-0.51)  R@5 0.65  R@10 0.75  MRR 0.526  nDCG 0.579  Pool@50 0.92
```
- The honest gist baseline is **much lower than the 8-query golden implied** (R@1 0.45 vs 0.62,
  R@5 0.65 vs 1.00) — vague semantic recall is the genuinely hard case. (Pessimistic floor:
  generated single-session labels are noisy / sometimes ambiguous.)
- **Fuzzy does not pollute semantic queries:** off→on is within CI (R@1 −0.02, nDCG −0.013, not
  significant; Pool@50 +0.03). The precision guard invisible at n=8 **holds for gist too** →
  confirms `--fuzzy` is safe as opt-in; it's *neutral* on gist, *strong* on exact-typo, so
  opt-in-default-off is right and default-on is still not justified.

**Abstention ceiling — can a better feature raise 0.872? (`.playground/ab_abstention.py`):**
```
feature      ALL pos vs ALL neg   pos vs NEAR-MISS   GIST vs NEAR-MISS
top          0.889                0.857              0.855
margin       0.858                0.838              0.854
top+margin   0.887                0.855              0.853
```
- **No cheap confidence feature beats raw top-score** (margin is worse; combo a wash). The
  ceiling is **real and not raisable by score calibration** — a near-miss negative and a
  genuine gist query overlap in every cheap signal. **Decision: do NOT build calibration** (it
  would over-promise; the eval proves it can't work). The near-miss "weakness" is largely
  mislabeled anyway: surfacing the real approximate match for a mistyped id is often *desired*,
  and `--fuzzy` already flags it `fuzzy:true`; true off-topic negatives reject cleanly (~0.12).
  The correct abstention tools (clean off-topic rejection + fuzzy flag + blunt `--min-score`)
  already exist.

Net: both §30 open items are **resolved by measurement, nothing new shipped** — gist precision
guard confirmed, abstention calibration ruled out. The n=150 gist cohort is the lasting
artifact: future semantic-recall work (Qwen3 bake-off, a reranker) now has a real cohort and
an honest baseline (R@1 0.45 / Pool@50 0.89) to be judged against.

## 31. Deep-research topic-06 (eval program) folded in — corrections & upgrades (2026-11-25)

Read all three topic-06 reports (anthropic/gemini/openai) verbatim; they converge hard and
both validate our design and catch things we did naively. Prompt:
`.playground/research/06-evaluation-program.md`. Acted on the value-per-effort items in order.

**#1 — Abstention calibration: REVERSED the §30 "don't build it" conclusion.** §30 tested
fused-score features (top/margin) and plateaued at AUROC ~0.87. But RRF is score-blind by
construction (all three reports stress this), so confidence must come from PRE-FUSION raw-lane
evidence. New `search.lane_signals()` (raw per-lane lists + derived features from one embed)
+ `.playground/ab_abstention2.py` measured: `lane_agreement` alone = **0.975** (even vs
near-miss), `dense_top` is **anti-correlated (0.26)** — dense always returns a close neighbour
so raw similarity is worse-than-useless alone (this is *why* §30 plateaued) — and a 4-feature
logistic combiner = **0.997 on held-out test**. So calibration IS feasible; `lane_agreement`
is the signal. Caveat: synthetic negatives sharing construction; needs real-negative (miss-
ledger) confirmation before shipping a `--min-confidence` gate. Safe additive step: surface a
`confidence` field in the envelope (deferred to a real-negative check).

**#3 — Cluster-bootstrap CIs + non-inferiority gate.** Per-query bootstrap was falsely tight
(perturbation variants / same-source queries are correlated). `evaluate._cluster_bootstrap_ci`
now resamples by **family** (perturbations carry `family` = source query); `noninferiority()`
(paired, family-clustered) is the right A/B gate; the CLI `eval` gate moved from a point
estimate to the **lower CI bound** of Pool@50 ≥ 0.90.

**#4 — Two new invariants (all 11 `check`s pass).** `incremental ≡ batch` (ingest all-at-once
≡ one-then-next → identical chunks; the core append-only promise) and `filter: soundness +
completeness` (filtering by a hit's own project keeps it; a bogus project drops it and every
row is in-filter — catches the post-filter-truncation trap).

**#2 — Lane-cache offline sweep (the parallelization lesson).** The fuzzy_weight sweep
re-embedded every query ×|grid| (13 min). Added an internal `search(_lanes=...)` hook: embed
each query ONCE (via `lane_signals`), re-fuse every grid point offline through the SAME fusion
code. Rebuilt sweep caches 639 queries in **48s**, then re-fuses instantly — the lesson being
*memoize the invariant work; only the cheap arithmetic varies* (beats parallelizing the waste).

**fuzzy_weight tuning (dev/test, cluster CIs, plateau selection) — KEEP 0.3, now
eval-justified.** True fuzzy-off baseline (w=0): typo R@1 0.13 / Pool 0.54. Any w≥0.1 is a
big win (typo R@1 → 0.36–0.40, Pool → 0.92) with exact (~0.97) and gist (~0.37) dead flat —
so the **ON/OFF matters, not the weight value**, which is a gentle plateau (0.36→0.40,
overlapping CIs). Held-out TEST: w=0.3 (typo 0.36, Pool 0.93, gist 0.52) vs w=0.5 (0.38 /
0.93 / 0.52) are statistically indistinguishable. The picker's mechanical "0.5" is a
sub-0.02 knife-edge = noise; moving the default would be Goodhart. Decision: **keep 0.3**
(on the plateau, robustly non-critical), no code change. Cross-check: the offline re-fusion's
w=0 baseline (0.13/0.54) reproduces the independent A/B exactly — the lane-cache is faithful.

Deferred backlog (ranked, from the reports): E2E reader loop (validates §18 with data);
independent uuid/parentUuid lineage oracle for equivalence (removes content_hash circularity);
token-budget recall; pooled/Judged@k gist labels; `confidence` envelope field + real-negative
abstention check; egress test; scale ladder. Tooling to consider: `ranx` (fusion-opt +
significance) + `ir_measures` under our equivalence layer. Prior art: ReFind (closest
published architecture — verify arXiv id), LongMemEval-V2 supersession/abstention taxonomy,
SeCom granularity, TREC pooling "qrels are conditional", AbstentionBench (can't lean on the
downstream LLM to abstain).

## 32. E2E reader loop — first result (local 3B reader), 2026-11-25

Built `.playground/e2e_reader.py` (§31 backlog #1): search → reader picks from the pool,
decomposed as P(gold∈pool) × P(pick | in pool), reader-vs-rank-1, and pool-order sensitivity.
Local reader `qwen2.5:3b`, n=85 (gist 60 + exact 25), pool k=10:

```
P(gold in pool)              = 0.89   (retrieval ceiling — pool has the answer ~9/10)
P(rank-1 is gold | in pool)  = 0.67   (naive: take the top hit)
P(reader picks gold | pool)  = 0.36   (3B reranks — WORSE than rank-1)
E2E reader = 0.32   vs   E2E rank-1 = 0.60
pool-order flip rate         = 0.41   (position-sensitive; "lost in the middle")
```

Finding: a **weak reranker is net-negative** — picks worse than top-1 and flips 41% under
shuffle. This sharpens §18 rather than refuting it: "hand the pool to a reranker" pays off
only with a STRONG reranker. Caveats (both make 0.36 a floor, not the real number): (a) 3B is
the deliberate lower bound — production reranker is a frontier model; (b) the harness does
single-shot pick from 140-char snippets, not the real search→show→reason loop (no `show`).

Next: measure with a strong reader (opt-in frontier, or in-session Claude on a subset) and a
show-then-pick 2-step harness. Until then, the data says the retriever is good (ceiling 0.89)
and rank-1 is a respectable 0.67 baseline — the reranker's job is the ~33% where rank-1 misses
but gold is in-pool, and that recovery requires a capable reader.

**§32 addendum — snippet hypothesis ruled out.** Re-ran with richer per-candidate context
(the matched round's ~400-char text, not the 140-char prompt): reader 0.36→0.32, flip
0.41→0.46 — i.e. *slightly worse*. So the 3B's failure is genuine reader weakness, not thin
snippets. Firm conclusion: a weak local reranker is net-negative here irrespective of context;
validating §18 requires a strong (frontier) reader. The retriever itself is fine (ceiling
0.89) and rank-1 (0.67) is the baseline a reranker must beat.

## 33. Strong-reader E2E (in-session reader) + route-aware reranking (2026-11-25)

Measured the §18 "reader picks from pool" loop with a STRONG reader (the in-session frontier
model), blinded + shuffled (no rank, no gold visible; picks committed before scoring).
23 in-pool queries: 15 DECISIVE (rank-1 wrong) + 8 CONTROL (rank-1 right):

```
decisive (rank-1 wrong): 7/15 = 0.47   reranker recovery
control  (rank-1 right): 5/8  = 0.62   reranker should be ~1.0 — it BROKE 3/8
overall:                 12/23 = 0.52
```

Headline (counterintuitive, actionable): **blanket LLM reranking is net-negative because it
corrupts exact-identifier queries the pin already got right.** All three control misses
(`c9078145`, `delete_binding`, `INCUMBENT_WORLD_UNDOCUMENTED`) are exact-ID queries where the
pin had the literal match at rank 1 and the reader second-guessed it from a semantic snippet
and chose wrong; the same sinks the `#27`/SHA/UUID decisive cases (unresolvable from snippets).
The reader's value is confined to vague/gist queries.

**Change shipped (skill-level, low-risk, design-aligned): route-aware reranking.** SKILL.md
now tells the reader to **trust rank 1 on exact-identifier queries (`route:"code"`, pins
non-empty) and NOT rerank** — reserve pool-reasoning for gist (`route:"nl"`). This matches the
pin's existing purpose (put exact matches at #1) and prevents the reranker from demoting them.

Caveats: n=23, gist labels noisy (e.g. a genuinely-relevant pick scored as miss), and the
reader knew it was an eval (non-neutral). Confirming the pattern with a fresh no-context agent
as a neutral reader (per the fork suggestion). Retrieval ceiling stays strong (gold in pool
~0.89); the open gist-recall lead (R@1 ~0.45) is unchanged and still the target for a
Qwen3/reranker-model experiment.

**§33 confirmation (neutral no-context reader, via a fresh forked agent).** An agent with
none of the eval framing or hypotheses picked from the same blinded pools: decisive 7/15=0.47,
control 4/8=0.50, overall 0.48 — nearly identical picks to the in-session reader (differing on
only 4/23, all exact-ID/ambiguous). This (a) retires the non-neutrality caveat (fresh reader
scored no higher) and (b) shows the two strong readers AGREE (systematic errors, not jitter —
vs the 3B's 0.41 shuffle-flip). Route-aware reranking is thus confirmed by independent readers:
trust the pin on exact-ID queries; rerank the pool only for gist.

## 34. Additive backlog shipped; embedder swap off the table (2026-11-25)

User decision: **keep EmbeddingGemma 2** (no embedder bake-off). That retires the model-level
gist lever; gist's final pick is already handled by the route-aware frontier reader (§33), and
the 0.89 pool ceiling is healthy. Worked the remaining *additive, embedder-independent* backlog
value-first:

- **`confidence` / `lane_agreement` field (shipped).** Each result now carries
  `lane_agreement` (0-3: how many of the 3 exact lanes corroborate the hit) — the strongest
  answerability signal from §32 (0.975 AUROC). Surfaced in `--json` + SKILL.md so the reasoner
  can weight corroboration and verify lone-lane hits. Foundation for a future `--min-confidence`
  (which still waits on real-negative validation). Additive, no ranking change.
- **Egress test (shipped).** `check` now blocks every non-localhost socket, runs a real search,
  and asserts it still works — the executable form of the local-only/privacy guarantee. 12/12
  checks pass.

Judged NOT worth building (for THIS design — recorded so they aren't re-proposed):
- **uuid/parentUuid lineage oracle** — low value: our dedup only collapses *byte-identical*
  content (content_hash), so there's no false-split for a lineage oracle to catch. Only worth
  it if we ever adopt fuzzy/near-dup dedup.
- **token-budget recall** — low value: our pool is compact 140-char snippets (full rounds are
  fetched on demand via `show`), so the pool rarely strains the reader's window; the research's
  concern assumed full-round pools.

Remaining real item: **pooled / Judged@k gist labels** — would make the gist baseline (R@1
~0.45) *honest* (some "misses" are genuinely-relevant unlabeled sessions, e.g. the §33 q7
false-miss) rather than an artificially-low single-source number. Medium effort; needs a judge
(deferred). Topic-07 (tuning frameworks) still pending from external research.

## 35. Deferred: behavioral gist labels (miss-ledger) — and why not simply `show`

The principled source of gist ground truth is the user (not grep, not an AI judge) — captured
from real behavior. Sketch: log `search` + the pool it returned, log when a session is later
opened, and `harvest` (query → opened session) offline into eval labels; an explicit
`session-recall miss "<what I wanted>"` captures true failures (the highest-value labels).

**Why deferred (key caveat, raised 2026-11-25):** the obvious "opened" signal — `session-recall
show` — is **confounded in code mode**: the agent (Claude) calls `show` routinely to read
candidates while reranking, so `show` mostly reflects *agent exploration*, not a *human*
confirming "that's the session I meant." A trustworthy behavioral label would need to
distinguish human intent from agent traffic (e.g. a human-only resume/open, or an explicit
confirm step) — a design not worth settling now.

Decision: **do not build yet.** Noted here; revisit only if we actually want honest gist
labels later. Until then: gist stays a known noisy floor (R@1 ~0.45; retrieval pool ceiling
~0.89, reranked by the frontier reader), and the AI-judge labeling idea (§34) is likewise
shelved — it produces *more-complete* but *not true* labels, and the user is the only gist
oracle. Both parked, neither on the critical path.

## 36. Self-audit — mistakes, naive choices, and the judged backlog (2026-11-25)

Recorded honestly so they're on the record and not repeated.

**Got wrong (caught + reversed):**
- **Abstention "don't build calibration" (§30) → reversed (§32):** concluded a negative from an
  incomplete test (fused-score features only; RRF is score-blind). `lane_agreement`=0.975
  overturned it. Lesson: before publishing a negative, test every lever the literature names.
- **Over-trusted myself as a gist oracle (§33→§35):** treated my own picks as "genuinely
  relevant" vs the labels — i.e. assumed I was right. I can't know that; the judge isn't an
  oracle (the RLAIF-circularity trap). Corrected.
- **fuzzy_weight sweep baseline bug:** first run forced `fuzzy=True` at all weights, so `w=0`
  wasn't a true fuzzy-off baseline (zero-weight fuzzy candidates leaked into the pool). Fixed
  to `fuzzy=(w>0)`. Also the auto-picker's "0.5" was a float knife-edge nearly chased as signal.
- **nDCG > 1.0** — wrong IDCG (assumed one relevant) in the first impl; caught on first run.
- **Edit-hygiene slips:** dropped `@_clean_errors` from `show`; deleted `inv_empty_not_error`;
  `incremental≡batch` first failed on 2 empty (smallest-by-bytes) sessions. All caught by the
  lint+`check`+run loop — which is the thing that worked.

**Naive / soft (not bugs):**
- E2E harness is a single-shot snippet-pick proxy, not the real search→show→reason loop — so
  absolute E2E numbers are floors, though the route-aware conclusion is robust.
- I was designer+reader+judge in several measurements (conflict of interest); the neutral fork
  (§33) only came after the user suggested it — should be the default for self-interested evals.
- The abstention combiner 0.997 is overfit-suspect (synthetic negatives share construction).
- Only `fuzzy_weight` was swept; `rrf_k`/`pool`/`pin_bonus`/`sidechain_weight` stay reasoned
  defaults.
- Propagated the "ReFind" citation unverified (anthropic couldn't find it) — flagged, pending
  verification against the actual paper.

**Backlog, judged:**
- WORTH: frozen dev/test split (§37, done); hold `--min-confidence` until real-negative
  validation (discipline — a threshold tuned on the overfit 0.997 could make the live tool
  *silently abstain on real answers*, the one user-harming failure); verify the ReFind/[R]
  citations.
- WORTH IF DAILY USE: auto-freshness hook; faithful 2-step E2E.
- DECLINED (keep declined): embedder swap, uuid lineage oracle (no false-split in exact dedup),
  token-budget recall (snippet pool), AI-judge gist labels (not truth), behavioral miss-ledger
  now (`show` confounded by agent traffic, §35), MCP, more knob sweeps on the same noisy eval.

## 37. Frozen dev/test split shipped (2026-11-25)

Closed the one real methodology gap (everything had been dev == test → Goodhart risk).
`evaluate.split_of(family)` assigns each family to dev/test by a stable SHA-1 hash (≈30% test),
keyed by **family** so perturbation variants / same-source queries never straddle (leakage).
Deterministic + frozen (nothing stored; membership never drifts across reruns/regens).
Verified: 2319 queries → 1668 dev / 651 test, **0 families straddling**. `eval --split
dev|test|all` (default **dev** = tuning view); the release gate is `--split test`, the lockbox
never tuned against. Future tuning uses dev; releases are gated on test.

## 38. Decision: expose NO abstention/suppression knob until calibrated (2026-11-25)

User-confirmed: do not expose `--min-confidence` (never built — stays held). Rationale (§36):
a threshold tuned on the overfit synthetic 0.997 could make the live tool silently abstain on
real answers — the one user-harming failure. `lane_agreement` stays as an informational field
(the reasoner reads it; no suppression). The abstention gate ships only when a confidence
signal is validated on REAL negatives (miss-ledger / hand-built), never on synthetic.

Consistency note: `--min-score` (shipped in Phase B) is the one abstention-adjacent knob
currently exposed, and it thresholds on uncalibrated RRF scores — same weakness. Pending user
nod: hold it too (remove the CLI flag + SKILL suggestion; keep the dormant `min_score=` param)
so NO uncalibrated suppression knob is advertised until we have a calibrated one.

**Update:** user confirmed — `--min-score` CLI flag + SKILL suggestion removed; the
`min_score=` library param stays dormant (default 0). No uncalibrated suppression knob is
exposed. Re-expose alongside a calibrated confidence gate when real-negative validation exists.

## 39. ReFind citation VERIFIED + the lever it reveals (2026-11-25)

Read the paper in full (arXiv:2608.12888v2, Li et al., USTC + MetaStone, CC BY 4.0) via
markitdown on the arXiv HTML. **Citation confirmed real + accurate** (anthropic's model was
wrong to not find it; gemini/openai correct). Closes the last self-audit (§36) open thread.

**Corroboration:** ReFind is our architecture independently — raw logs, no pre-built structure,
BM25@turn + **RRF k=60** (turn-rank fused with session-aggregate-rank) + **±2 context
expansion** + temporal filter + session dedup + ReAct search loop + separate reasoner. It tops
a 6-benchmark memory leaderboard (58.2 vs HippoRAG 2 53.2) and hits 93.2/89.3 on
LongMemEval-S/M — i.e. *beats* graph/tree structured memory. Strong external validation of our
whole premise (preserve raw, search on demand, agent reasons over the pool).

**New lever (embedder-independent — fits the keep-EG2 decision):** their ablations show the
biggest contributors are the **multi-round agentic loop** (one-search ablation −8.5/−20.4) and
**context expansion** (−9.2, the single biggest). We expose the pieces (`search`, `--since`,
`--context`, `--session`, dedup) but the skill doesn't teach the agent to RUN the loop
(reformulate on thin results → swap in a distinctive term from a partial hit → narrow `--since`
→ skip seen sessions → expand `--context`). That's a concrete, free, skill-level improvement,
aligned with §33 (agent as reranker → also as iterative searcher), and it argues `--context`
deserves more prominence (ours is off-by-default; theirs is the top control).

**Nuance (do NOT over-read):** their backend ablation found dense/hybrid didn't beat BM25 — but
that's *conditional on the agentic reformulation loop* (the agent supplies semantic adaptation,
so lexical can stay exact). We're single-shot hybrid, so dense still carries gist; not a reason
to drop EG2. Their eval is also conversational-QA (answer-gen metrics), not our session-refind,
so transfer is strong-but-not-1:1. Differences worth a future A/B: their session-aggregate RRF
(SumP-ish) vs our MaxP roll-up (SumP may worsen the giant-session bias we saw in §24).

**§39 audit note:** the above was first read via markitdown(HTML), then **audited against the
lossless TeX source** (`arxiv.org/src/2608.12888` → `main.tex`/`appendix.tex`, in
`.playground/refind_src/`). Every cited number and claim (58.2/53.2/48.8/93.2/89.3, RRF k=60,
ablation deltas, the dense-vs-BM25 claim + its agentic-loop conditionality) matches the source
exactly — markitdown dropped nothing load-bearing here. Methodological note (per user): don't
trust a lossy HTML→md converter on faith; TeX source is the ground truth for paper
verification. Figure `method.png` is the only non-text artifact (not relied on).

## 40. Agentic search-loop framing in the skill (2026-11-25)

Acted on the ReFind lever (§39) — but as a **100-foot framing, not a recipe.** Added a short
"It's an adaptive search you drive — not one shot" section to SKILL.md: states the facts (a
search is cheap/repeatable; empty/thin pools are signals; the controls — rephrase, `--since`/
`--project`, `--session` scope, `-k`, `--context`, `--fuzzy`, `show`, plus pins/also_in/
lane_agreement/dedup — are composable building blocks) and explicitly hands orchestration to
the reasoner ("how you combine them… and when you have enough is yours to decide; the first
result set is a starting position, not a verdict"). No prescribed loop, no worked examples, no
imperatives — deliberately, so a high-powered reasoner isn't pinned into a local minimum. Also
de-recipe'd the old "Full loop: search → show → reason" line. Skill-only change (no code, no
embedder); synced to the repo copy.

## 41. Topic-07 (tuning/HPO) digest — validates right-sizing; don't build the optimizer (2026-11-25)

Read all three topic-07 reports (anthropic/gemini/openai) verbatim; near-unanimous. Prompt:
`.playground/research/07-parameter-optimization-and-tuning.md`.

**Convergent verdict:** at ~2,300 queries (150 noisy gist) the binding constraint is
**statistical power + label quality, not the optimizer.** No search can manufacture power; the
likely honest outcome of tuning our knobs is **"keep the defaults."** Spend on labels/split
hygiene, not fancier search.

**Validates what we already shipped:** grid+CI+plateau for one scalar (keep fuzzy_weight 0.3);
lane-cache / fusion-as-pure-function (the key architectural move); cluster bootstrap;
non-inferiority guards; frozen split; default-shrinkage. And it endorses NOT reaching for
Optuna/Ax/Ray — Optuna earns its keep only if sensitivity analysis leaves ≥3 live dims, and the
prior is most are flat. We're aligned and ahead of the curve.

**New discipline to adopt (RULE): role-partition the suites.** Never TUNE on the gist set —
it's local-model-generated, so optimizing against it overfits the generator's phrasing / the
local embedder (circularity/Goodhart, biases toward the semantic lane). Tune on
exact/perturbation (oracle-truth); gist is a GUARD / one-shot confirm only. (Our fuzzy sweep
already did this; now it's a rule.) Refinements noted: a 3-way dev/val/lockbox vs our 2-way;
key the split by session/provenance cluster, not just family.

**Candidate experiments surfaced (eval-gated, embedder-independent, recorded not built):**
(1) convex-combination fusion vs RRF (Bruch et al. TOIS 2023) — preserves score magnitude RRF
discards → may help abstention/min-score; higher-leverage than micro-tuning rrf_k; but it's a
ranking change (eval-proven), and ReFind found fusion didn't beat BM25 under its agentic loop →
a maybe. (2) joint-vector Optuna study (Sobol→PED-ANOVA sensitivity→freeze flat→MOTPE→
shortlist→lockbox) — low expected value (likely confirms defaults); recipe recorded, not built.

**Citation corrections:** the "Ndiaye" ref I put in the topic-07 prompt for validation-overfit
is WRONG (that's "Safe Grid Search", about grid acceleration); correct refs are Cawley & Talbot
2010, Varma & Simon 2006, Dwork et al. (reusable holdout), Schneider et al. 2025 (overtuning).
Tool statuses: NNI/skopt/SigOpt dead, Katib deprecated, FLAML & AutoGluon require <3.14 (would
break our py3.14 runtime), Optuna 5.1 + DeepHyper py3.14-ready. EG2 (Oct 2026) + Qwen3-Embedding
confirmed real (moot — keeping EG2).

**Standing conclusion:** don't build the optimizer; the lever is labels (→ the parked
user-oracle/usage idea, §35). This completes the external deep-research threads (topics 01–07).
