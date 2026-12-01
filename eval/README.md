# eval/ — retrieval evaluation

Measures retrieval quality against query sets whose correct answer (which session) is known.
See [`SCHEMA.md`](SCHEMA.md) for the query-set format and `../docs/RESEARCH-AND-DECISIONS.md`
§30 for the rationale and numbers.

## Query sets
- `fixtures/sample.toml` — a tiny **synthetic** set (fake queries + ids), committed. A working
  template, and a zero-data smoke:
  `python -m session_recall.evaluate --set eval/fixtures/sample.toml`.
- `golden.toml`, `corpus/*.toml` — the real sets. **Gitignored** — they're derived from your
  *private, local* session index, so they live only on your machine. Generate them first:
  ```bash
  python -m session_recall.generators.mk_known_item --per-type 100   # exact-identifier queries
  python -m session_recall.generators.mk_negatives  --n 150          # synthetic + near-miss negatives
  python -m session_recall.generators.perturb       --per-query 2    # robustness perturbations
  python -m session_recall.generators.mk_gist_llm   --n 150          # semantic/gist (local LLM)
  ```

## Run (from the repo root, so it finds `eval/golden.toml` + `eval/corpus/`)
```bash
python -m session_recall.evaluate --corpus                 # golden + corpus
python -m session_recall.evaluate --corpus --split test    # frozen release-gate split
python -m session_recall.evaluate --set <file.toml>
```
Reports Recall@k / MRR / nDCG / Pool@k + abstention AUROC with bootstrap CIs; exits non-zero
below the pool-recall gate (≥ 0.90), so it slots into CI.

## Invariant + operational suite
Properties that must hold regardless of ranking scores — pin→#1, determinism, dedup
soundness, subagent attribution, cascade integrity, prune, local-only egress, … — are the
tool's tests:
```bash
uv run pytest tests/
```
