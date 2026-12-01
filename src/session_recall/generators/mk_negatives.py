"""Generate NEGATIVE queries (§30, Phase 1) — queries that SHOULD return (near-)nothing.

Two kinds, both verified absent by the substring oracle:
- synthetic: identifiers with the right SHAPE but not in the corpus (random UUID/SHA/PR/path).
- near_miss: a real discriminative identifier perturbed by one char (the hardest abstention
  case — looks almost real). These exercise calibrated abstention, not just off-topic rejection.

    python -m session_recall.generators.mk_negatives [--db PATH] [--n 150] [--out PATH]
"""

from __future__ import annotations

import argparse
import random
import string
from pathlib import Path

from session_recall.config import settings
from session_recall.index import store as S

from .common import extract_typed_tokens, token_absent

_HEX = "0123456789abcdef"


def _rand_uuid(rng: random.Random) -> str:
    h = "".join(rng.choice(_HEX) for _ in range(32))
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def _perturb(token: str, rng: random.Random) -> str:
    i = rng.randrange(len(token))
    alt = rng.choice(string.ascii_lowercase + _HEX)
    return token[:i] + alt + token[i + 1 :]


def generate(db: Path, n: int, seed: int = 11) -> list[dict]:
    conn = S.connect(db)
    rng = random.Random(seed)
    out: list[dict] = []

    # synthetic absent, shaped like real identifiers
    while sum(1 for q in out if q["cohort"] == "negative:synthetic") < n // 2:
        kind = rng.choice(["uuid", "pr", "sha", "path"])
        tok = {
            "uuid": _rand_uuid(rng),
            "pr": f"PR {rng.randint(100000, 999999)}",
            "sha": "".join(rng.choice(_HEX) for _ in range(12)),
            "path": f"src/{rng.choice('abcdef')}/{rng.randint(1000, 9999)}_nonexistent.ts",
        }[kind]
        if token_absent(conn, tok):
            out.append({"text": tok, "cohort": "negative:synthetic", "expect": []})

    # near-miss: perturb real discriminative tokens until absent
    ids = [r[0] for r in conn.execute("SELECT id FROM chunks ORDER BY id").fetchall()]
    rng.shuffle(ids)
    for cid in ids:
        if sum(1 for q in out if q["cohort"] == "negative:near_miss") >= n - n // 2:
            break
        row = conn.execute("SELECT lexical_text FROM chunks WHERE id=?", (cid,)).fetchone()
        for _subtype, token in extract_typed_tokens(row[0] or ""):
            if len(token) < 8:
                continue
            pert = _perturb(token, rng)
            if pert != token and token_absent(conn, pert):
                out.append({"text": pert, "cohort": "negative:near_miss", "expect": []})
                break
    rng.shuffle(out)
    return out


def _emit_toml(queries: list[dict]) -> str:
    lines = ["# AUTO-GENERATED negatives — should return empty / low score.", ""]
    for q in queries:
        text = q["text"].replace("\\", "\\\\").replace('"', '\\"')
        lines += ["[[query]]", f'text = "{text}"', f'cohort = "{q["cohort"]}"', "expect = []", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=settings.db_path)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", type=Path, default=Path("eval/corpus/negatives.toml"))
    a = ap.parse_args()
    qs = generate(a.db, a.n)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(_emit_toml(qs))
    from collections import Counter

    print(f"wrote {len(qs)} negatives → {a.out}")
    for c, nn in sorted(Counter(q["cohort"] for q in qs).items()):
        print(f"  {c}: {nn}")


if __name__ == "__main__":
    main()
