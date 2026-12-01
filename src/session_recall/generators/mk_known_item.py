"""Generate a large self-labeled KNOWN-ITEM query set (§30, Phase 1).

For distinctive identifiers found across the corpus, emit `query = token` with the gold =
sessions literally containing it (oracle, retriever-independent), keeping only DISCRIMINATIVE
tokens (1..3 gold sessions). Stratified by identifier subtype. Deterministic (seeded).

    python -m session_recall.generators.mk_known_item [--db PATH] [--per-type 120] [--out PATH]
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from session_recall.config import settings
from session_recall.index import store as S

from .common import TYPED_PATTERNS, extract_typed_tokens, gold_sessions_for_token


def _emit_toml(queries: list[dict]) -> str:
    lines = ["# AUTO-GENERATED known-item set — do not hand-edit (regenerate via the script).", ""]
    for q in queries:
        text = q["text"].replace("\\", "\\\\").replace('"', '\\"')
        expect = ", ".join(f'"{e}"' for e in q["expect"])
        lines += ["[[query]]", f'text = "{text}"', f'cohort = "{q["cohort"]}"',
                  f"expect = [{expect}]", ""]
    return "\n".join(lines)


def generate(db: Path, per_type: int, seed: int = 7) -> list[dict]:
    conn = S.connect(db)
    rng = random.Random(seed)
    ids = [r[0] for r in conn.execute("SELECT id FROM chunks").fetchall()]
    rng.shuffle(ids)
    want = {t for t, _ in TYPED_PATTERNS}
    picked: dict[str, list[dict]] = defaultdict(list)
    seen: set[str] = set()
    for cid in ids:
        if all(len(picked[t]) >= per_type for t in want):
            break
        row = conn.execute("SELECT lexical_text FROM chunks WHERE id=?", (cid,)).fetchone()
        for subtype, token in extract_typed_tokens(row[0] or ""):
            if token.lower() in seen or len(picked[subtype]) >= per_type:
                continue
            seen.add(token.lower())
            gold = gold_sessions_for_token(conn, token, cap=3)
            if gold:
                picked[subtype].append(
                    {"text": token, "cohort": f"exact:{subtype}", "expect": sorted(gold)}
                )
    out = [q for t in sorted(picked) for q in picked[t]]
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=settings.db_path)
    ap.add_argument("--per-type", type=int, default=120)
    ap.add_argument("--out", type=Path, default=Path("eval/corpus/known_item.toml"))
    a = ap.parse_args()
    qs = generate(a.db, a.per_type)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(_emit_toml(qs))
    from collections import Counter

    by = Counter(q["cohort"] for q in qs)
    print(f"wrote {len(qs)} known-item queries → {a.out}")
    for c, n in sorted(by.items()):
        print(f"  {c}: {n}")


if __name__ == "__main__":
    main()
