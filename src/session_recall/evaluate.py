"""Retrieval eval harness (§30) — metrics, equivalence-aware matching, CIs, abstention.

Upgrades over the first cut:
- Loads one or many query sets (the hand-curated `golden.toml` + generated `corpus/*.toml`).
- EQUIVALENCE-SET matching: `expect` is a set of session ids/prefixes; a result matches on
  EITHER its `session_id` or its `parent_session_id` (so deduped forks and subagent→parent
  attribution are scored as correct, never penalised).
- Metrics: Recall@{1,5,10,20,50}, MRR@10, nDCG@10, Pool Recall@{20,50}.
- Abstention: AUROC separating answerable vs negative queries by top-1 score.
- Bootstrap 95% CIs on every headline number (so a 2-point delta isn't mistaken for signal).

Library module; the CLI (`session_recall.cli`) renders it.
"""

from __future__ import annotations

import hashlib
import math
import random
import tomllib
from collections.abc import Callable, Iterable
from pathlib import Path
from statistics import mean

from .search import search

POOL = 50
RANK_CUTS = (1, 5, 10, 20, 50)
TEST_FRACTION = 30  # % of families held out as the frozen lockbox test split


def split_of(family: str) -> str:
    """Deterministic, frozen dev/test assignment keyed by FAMILY (not query) so perturbation
    variants / same-source queries never straddle the split (leakage). Stable across reruns and
    corpus regenerations — the test lockbox membership never drifts, nothing is stored."""
    h = int(hashlib.sha1(family.encode("utf-8")).hexdigest(), 16) % 100
    return "test" if h < TEST_FRACTION else "dev"


def load_queries(paths: Iterable[Path]) -> list[dict]:
    qs: list[dict] = []
    for p in paths:
        spec = tomllib.loads(Path(p).read_text())
        for q in spec.get("query", []):
            q.setdefault("cohort", "uncohorted")
            q.setdefault("expect", [])
            q.setdefault("family", q["text"])  # cluster unit; perturbations share a source family
            qs.append(q)
    return qs


def _result_keys(r: dict) -> set[str]:
    keys = {r["session_id"]}
    if r.get("parent_session_id"):
        keys.add(r["parent_session_id"])
    return keys


def _matches(r: dict, expect: list[str]) -> bool:
    return any(key.startswith(p) for key in _result_keys(r) for p in expect)


def _rank_of_expected(results: list[dict], expect: list[str]) -> int | None:
    for i, r in enumerate(results, start=1):
        if _matches(r, expect):
            return i
    return None


def _ndcg(results: list[dict], expect: list[str], k: int = 10) -> float:
    gains = [1.0 if _matches(r, expect) else 0.0 for r in results[:k]]
    dcg = sum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))
    nrel = int(sum(gains))  # ideal packs the matched relevants at the top
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, nrel + 1))
    return dcg / idcg if idcg else 0.0


def run_eval(
    conn, paths: Iterable[Path], *, pool: int = POOL, fuzzy: bool = False, split: str = "all"
) -> dict:
    rows: list[dict] = []
    for q in load_queries(paths):
        if split != "all" and split_of(q["family"]) != split:
            continue
        results = search(conn, q["text"], k=pool, fuzzy=fuzzy)
        top = results[0]["score"] if results else 0.0
        if not q["expect"]:
            rows.append({"cohort": q["cohort"], "text": q["text"], "rank": None,
                         "negative_top_score": top, "is_negative": True})
            continue
        rank = _rank_of_expected(results, q["expect"])
        rows.append({"cohort": q["cohort"], "text": q["text"], "family": q["family"],
                     "rank": rank, "ndcg@10": _ndcg(results, q["expect"]), "top_score": top,
                     "is_negative": False})
    return {"rows": rows}


# ---- metrics ----


def _recall_at(ranks: list[int | None], k: int) -> float:
    return sum(1 for x in ranks if x and x <= k) / len(ranks) if ranks else 0.0


def metrics(subset: list[dict]) -> dict:
    graded = [r for r in subset if not r.get("is_negative")]
    if not graded:
        return {}
    ranks = [r["rank"] for r in graded]
    m = {"n": len(graded),
         "mrr@10": mean((1.0 / x if x and x <= 10 else 0.0) for x in ranks),
         "ndcg@10": mean(r.get("ndcg@10", 0.0) for r in graded),
         "pool_recall@20": _recall_at(ranks, 20),
         "pool_recall@50": _recall_at(ranks, 50)}
    for k in RANK_CUTS:
        m[f"recall@{k}"] = _recall_at(ranks, k)
    return m


def _auroc(pos: list[float], neg: list[float]) -> float | None:
    """P(score(answerable) > score(negative)) — abstention separability (Mann-Whitney U)."""
    if not pos or not neg:
        return None
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _bootstrap_ci(
    items: list, stat: Callable[[list], float], *, n: int = 1000, seed: int = 17
) -> tuple[float, float]:
    if not items:
        return (0.0, 0.0)
    rng = random.Random(seed)
    vals = sorted(stat(rng.choices(items, k=len(items))) for _ in range(n))
    return (vals[int(0.025 * n)], vals[int(0.975 * n)])


def _cluster_bootstrap_ci(
    rows: list[dict], value_fn: Callable[[dict], float], *, n: int = 1000, seed: int = 17
) -> tuple[float, float]:
    """Resample by FAMILY (source cluster), not by query — queries sharing a source
    (perturbation variants, same-session gist) are correlated, so per-query resampling gives
    falsely-tight CIs. Grouping by family widens them honestly."""
    from collections import defaultdict

    groups: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        groups[r.get("family") or r["text"]].append(value_fn(r))
    fams = list(groups.values())
    if not fams:
        return (0.0, 0.0)
    rng = random.Random(seed)
    vals = sorted(
        mean([v for g in rng.choices(fams, k=len(fams)) for v in g]) for _ in range(n)
    )
    return (vals[int(0.025 * n)], vals[int(0.975 * n)])


def _hit1(r: dict) -> float:
    return 1.0 if (r["rank"] and r["rank"] <= 1) else 0.0


def _pool50(r: dict) -> float:
    return 1.0 if (r["rank"] and r["rank"] <= 50) else 0.0


def noninferiority(
    base_rows: list[dict], cand_rows: list[dict], value_fn: Callable[[dict], float],
    *, margin: float = 0.01, n: int = 1000, seed: int = 17,
) -> dict:
    """Paired, family-clustered non-inferiority of candidate vs baseline on `value_fn`.
    Passes iff the lower CI bound of the mean per-query delta is above -margin (i.e. the
    candidate is not meaningfully worse). The right gate for 'did this change regress us?'."""
    from collections import defaultdict

    base = {r["text"]: r for r in base_rows}
    by_fam: dict[str, list[float]] = defaultdict(list)
    for r in cand_rows:
        b = base.get(r["text"])
        if b is not None:
            by_fam[r.get("family") or r["text"]].append(value_fn(r) - value_fn(b))
    fams = list(by_fam.values())
    if not fams:
        return {"mean_delta": 0.0, "ci": (0.0, 0.0), "noninferior": True}
    rng = random.Random(seed)
    boots = sorted(
        mean([d for g in rng.choices(fams, k=len(fams)) for d in g]) for _ in range(n)
    )
    lo, hi = boots[int(0.025 * n)], boots[int(0.975 * n)]
    alld = [d for g in fams for d in g]
    return {"mean_delta": mean(alld), "ci": (lo, hi), "noninferior": lo > -margin}


def aggregate(rows: list[dict]) -> dict:
    graded = [r for r in rows if not r.get("is_negative")]
    negs = [r for r in rows if r.get("is_negative")]
    cohorts = sorted({r["cohort"] for r in graded})
    out: dict = {"overall": metrics(graded)}
    for c in cohorts:
        out[c] = metrics([r for r in graded if r["cohort"] == c])

    # family-clustered bootstrap CIs on the headline numbers
    if graded:
        out["_ci"] = {
            "recall@1": _cluster_bootstrap_ci(graded, _hit1),
            "mrr@10": _cluster_bootstrap_ci(
                graded, lambda r: 1.0 / r["rank"] if r["rank"] and r["rank"] <= 10 else 0.0
            ),
            "pool_recall@50": _cluster_bootstrap_ci(graded, _pool50),
        }

    # abstention: can top-1 score separate answerable from negative?
    pos_scores = [r["top_score"] for r in graded if "top_score" in r]
    neg_scores = [r["negative_top_score"] for r in negs]
    out["_abstention"] = {
        "n_negative": len(negs),
        "auroc": _auroc(pos_scores, neg_scores),
        "neg_top_score_mean": mean(neg_scores) if neg_scores else None,
        "pos_top_score_mean": mean(pos_scores) if pos_scores else None,
    }
    out["_rows"] = rows
    return out
