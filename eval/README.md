# eval/ — the session-recall evaluation program

Two kinds of eval, both runnable offline against your local index. See
`docs/RESEARCH-AND-DECISIONS.md` §30 for rationale and the latest numbers, and
`.playground/research/06-evaluation-program.md` for the deep-research prompt behind it.

## Scored query sets

> **These sets are gitignored and not shipped** — they're derived from your *private, local*
> session index, so they live only on your machine. Generate them locally with the commands
> below before running `session-recall eval`.

- `golden.toml` — small, hand-curated graded set (the trusted dev set).
- `corpus/*.toml` — large, **auto-generated, self-labeled** sets. Ground truth comes from a
  substring oracle over the index (never from the retriever under test); gold is an
  *equivalence set* (subagent→parent collapsed, forks merged) so dedup/attribution score as
  correct.
- `fixtures/sample.toml` — a tiny **synthetic** fixture (fake queries, fake session ids,
  committed) that documents the `[[query]]` schema and lets a smoke-level
  `session-recall eval --set eval/fixtures/sample.toml` run in CI without any real data.

Regenerate (safe to re-run; deterministic, seeded):

```bash
uv run python eval/generators/mk_known_item.py --per-type 100   # exact-identifier queries
uv run python eval/generators/mk_negatives.py  --n 150          # synthetic + near-miss negatives
uv run python eval/generators/perturb.py       --per-query 2    # robustness perturbations
uv run python eval/generators/mk_gist_llm.py   --n 150          # semantic/gist (local qwen2.5:3b)
```

Run:

```bash
session-recall eval                 # curated golden set only
session-recall eval --corpus        # golden + every corpus/*.toml (Recall@k / MRR / nDCG /
                                    # Pool@k + abstention AUROC + bootstrap 95% CIs)
session-recall eval --set path/to/custom.toml
```

Set schema (`[[query]]` tables): `text`, `cohort` (`family:subtype`), `expect` (list of
session ids/prefixes — the equivalence set; `[]` = negative).

## Invariant + operational suites

Properties that must hold regardless of ranking scores, plus pipeline oracles. These live in
the package (`session_recall/checks.py`) so they ship with the tool:

```bash
session-recall check            # pin→#1 · determinism · dedup soundness · subagent attribution
                                # · scope-empty-not-error · migration · provenance · chunk hash
                                # stability · parse monotonic
```

Exit non-zero on any failure, so both commands slot into a CI/pre-release gate
(current gate: Pool Recall@50 ≥ 0.90).
