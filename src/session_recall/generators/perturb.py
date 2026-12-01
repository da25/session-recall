"""Generate ROBUSTNESS perturbations of an existing labeled set (§30, Phase 1).

Each transform keeps the gold label, so the metric delta vs the clean set measures robustness
to how people actually mis-type/half-remember identifiers: case changes, a one-char typo
(trigram-tolerance test), truncation to a prefix, and wrapping the token in a sentence.

    python -m session_recall.generators.perturb --in eval/corpus/known_item.toml \
        --out eval/corpus/perturbations.toml [--per-query 2]
"""

from __future__ import annotations

import argparse
import random
import tomllib
from pathlib import Path


def _lower(t: str, rng: random.Random) -> str | None:
    return t.lower() if t.lower() != t else None


def _typo(t: str, rng: random.Random) -> str | None:
    if len(t) < 6:
        return None
    i = rng.randrange(len(t))
    return t[:i] + ("x" if t[i] != "x" else "y") + t[i + 1 :]


def _truncate(t: str, rng: random.Random) -> str | None:
    return t[: max(6, len(t) * 2 // 3)] if len(t) >= 9 else None


def _wrap(t: str, rng: random.Random) -> str | None:
    return rng.choice([f"the {t} thing", f"where did we touch {t}", f"that {t} again"])


_TRANSFORMS = {"lower": _lower, "typo": _typo, "truncate": _truncate, "wrap": _wrap}


def generate(src: Path, per_query: int, seed: int = 13) -> list[dict]:
    spec = tomllib.loads(src.read_text())
    rng = random.Random(seed)
    out: list[dict] = []
    for q in spec.get("query", []):
        if not q.get("expect"):  # don't perturb negatives
            continue
        names = rng.sample(list(_TRANSFORMS), k=min(per_query, len(_TRANSFORMS)))
        for name in names:
            pert = _TRANSFORMS[name](q["text"], rng)
            if pert and pert != q["text"]:
                out.append(
                    {"text": pert, "cohort": f"perturb:{name}", "expect": q["expect"],
                     "family": q["text"]}  # variants of one source share a family (cluster unit)
                )
    rng.shuffle(out)
    return out


def _emit_toml(queries: list[dict]) -> str:
    lines = ["# AUTO-GENERATED robustness perturbations (gold preserved).", ""]
    for q in queries:
        text = q["text"].replace("\\", "\\\\").replace('"', '\\"')
        expect = ", ".join(f'"{e}"' for e in q["expect"])
        lines += ["[[query]]", f'text = "{text}"', f'cohort = "{q["cohort"]}"',
                  f"expect = [{expect}]", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", type=Path, default=Path("eval/corpus/known_item.toml"))
    ap.add_argument("--out", type=Path, default=Path("eval/corpus/perturbations.toml"))
    ap.add_argument("--per-query", type=int, default=2)
    a = ap.parse_args()
    qs = generate(a.src, a.per_query)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(_emit_toml(qs))
    from collections import Counter

    print(f"wrote {len(qs)} perturbations → {a.out}")
    for c, n in sorted(Counter(q["cohort"] for q in qs).items()):
        print(f"  {c}: {n}")


if __name__ == "__main__":
    main()
