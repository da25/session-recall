"""Generate a GIST query set (§30 Phase 2) with a LOCAL model (qwen2.5:3b via ollama).

For a distinctive real user-prompt, ask the local model to write a vague "from memory" search
query in DIFFERENT words — forcing semantic (dense) retrieval, not lexical. gold = the source
session (parent-collapsed). Labels have some noise (a topic may recur across sessions), but the
noise cancels in an off-vs-on A/B, and the set is a far better semantic probe than the 8
hand-labeled golds. Deterministic sampling; fully offline.

    python -m session_recall.generators.mk_gist_llm --n 150 [--model qwen2.5:3b] [--out PATH]
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import httpx

from session_recall.config import settings
from session_recall.index import store as S

_PROMPT = (
    "A developer sent this message while working in a coding session:\n\n"
    '"""{p}"""\n\n'
    "Write ONE short search query (max 14 words) they might type months later, from vague "
    "memory, to find this session again. Describe the TOPIC in DIFFERENT words — do NOT copy "
    "identifiers, class names, file paths, or exact phrases. Output only the query, no quotes."
)


def _generate(client: httpx.Client, model: str, prompt: str) -> str | None:
    try:
        r = client.post(
            "/api/generate",
            json={"model": model, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.4, "num_predict": 40}},
        )
        r.raise_for_status()
        txt = r.json().get("response", "").strip()
    except Exception:
        return None
    txt = txt.splitlines()[0].strip().strip('"').strip()
    txt = re.sub(r"^(query|search)\s*[:\-]\s*", "", txt, flags=re.I).strip()
    return txt if 3 <= len(txt.split()) <= 20 else None


def _overlap(a: str, b: str) -> float:
    wa, wb = set(a.lower().split()), set(b.lower().split())
    return len(wa & wb) / len(wa) if wa else 1.0


def generate(db: Path, n: int, model: str, seed: int = 23) -> list[dict]:
    conn = S.connect(db)
    rng = random.Random(seed)
    rows = conn.execute(
        """SELECT COALESCE(parent_session_id, session_id), user_prompt FROM chunks
           WHERE is_sidechain=0 AND sub_index=0
             AND length(user_prompt) BETWEEN 60 AND 300
             AND user_prompt NOT LIKE '<%' AND user_prompt NOT LIKE '[%'"""
    ).fetchall()
    rng.shuffle(rows)
    client = httpx.Client(base_url=settings.ollama_url, timeout=60.0)
    out: list[dict] = []
    for sid, prompt in rows:
        if len(out) >= n:
            break
        q = _generate(client, model, _PROMPT.format(p=prompt[:400]))
        if not q:
            continue
        # keep it a GIST test: reject if it parroted too many of the source words
        if _overlap(q, prompt) > 0.6:
            continue
        out.append({"text": q, "cohort": "gist:gen", "expect": [sid]})
    return out


def _emit_toml(queries: list[dict]) -> str:
    lines = ["# AUTO-GENERATED gist set (local qwen2.5:3b paraphrases). Labels are noisy;", ""]
    for q in queries:
        text = q["text"].replace("\\", "\\\\").replace('"', '\\"')
        expect = ", ".join(f'"{e}"' for e in q["expect"])
        lines += ["[[query]]", f'text = "{text}"', f'cohort = "{q["cohort"]}"',
                  f"expect = [{expect}]", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=settings.db_path)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--out", type=Path, default=Path("eval/corpus/gist.toml"))
    ap.add_argument("--preview", action="store_true", help="Print generated pairs to inspect.")
    a = ap.parse_args()
    qs = generate(a.db, a.n, a.model)
    if a.preview:
        for q in qs:
            print(f"[{q['expect'][0][:8]}] {q['text']}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(_emit_toml(qs))
    print(f"\nwrote {len(qs)} gist queries → {a.out}")


if __name__ == "__main__":
    main()
