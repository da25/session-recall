# Eval query-set format

An eval set is a TOML file of `[[query]]` tables. The same format is used by the curated
`golden.toml`, the generated `corpus/*.toml`, and the committed `fixtures/sample.toml`
(fake data — a working template).

## Fields

| field | required | meaning |
|---|---|---|
| `text` | ✅ | the search query, exactly as it'd be typed |
| `cohort` | — | a `family:subtype` label, used only to group rows in the report (e.g. `gist:semantic`, `known_item:exact-id`) |
| `expect` | — | list of session-id **prefixes** that count as a correct hit. **`[]` marks a negative** (nothing should match) |

```toml
[[query]]
text = "how do we handle flaky network calls with retries and backoff"
cohort = "gist:semantic"
expect = ["aaaaaaaa"]        # the 8-char prefix is enough

[[query]]
text = "quarterly tax spreadsheet"
cohort = "negative:off-topic"
expect = []                  # negative: used for abstention AUROC
```

## Equivalence sets (why `expect` is a list)
A result counts as correct if **either** its `session_id` **or** its `parent_session_id`
starts with any prefix in `expect`. So subagent→parent attribution and deduped forks all
score as correct rather than being penalised. List every id you'd accept.

## Producing sets
- **Hand-curated** (`golden.toml`) — write queries by hand; this is the trusted dev set.
- **Generated** (`corpus/*.toml`) — build from your own local index:
  ```bash
  python -m session_recall.generators.mk_known_item --per-type 100   # exact-identifier queries
  python -m session_recall.generators.mk_negatives  --n 150          # synthetic + near-miss negatives
  python -m session_recall.generators.perturb       --per-query 2    # robustness perturbations
  python -m session_recall.generators.mk_gist_llm   --n 150          # semantic/gist (local LLM)
  ```
  Ground truth comes from a substring oracle over the index — never from the retriever under test.

## Running
```bash
python -m session_recall.evaluate --set <file.toml> [--corpus] [--split dev|test|all]
```
Reports Recall@k / MRR / nDCG / Pool@k + abstention AUROC with bootstrap CIs, and a
pool-recall gate. Tune on `--split dev`; gate releases on the frozen `--split test`.
