"""Shared helpers for the self-labeled eval generators (§30, Phase 1).

Ground-truth principle: labels come from a **retriever-independent oracle** — a literal
substring scan of `chunks.lexical_text` — never from the retriever we are testing. For a
distinctive token, the gold set is every session whose text literally contains it, with
subagent sessions collapsed to their PARENT (because search attributes them there, and dedup
collapses forks). So gold is an **equivalence set**: any member counts as a hit.
"""

from __future__ import annotations

import re

# Typed identifier patterns → cohort subtype. Order matters (first match wins per token).
TYPED_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("uuid", re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)),
    ("sha", re.compile(r"\b[0-9a-f]{7,40}\b", re.I)),
    ("pr", re.compile(r"(?:PR|#)[ ]?\d{2,6}\b")),
    ("jira", re.compile(r"\b[A-Z][A-Z0-9]{1,9}-\d{1,6}\b")),
    ("path", re.compile(r"\b[\w.-]+/[\w./-]+\.\w{1,6}\b")),
    ("env", re.compile(r"\b[A-Z][A-Z0-9]{2,}_[A-Z0-9_]{2,}\b")),
    ("camel", re.compile(r"\b[A-Z][a-z]+(?:[A-Z][a-z0-9]+){1,}\b")),
    ("snake", re.compile(r"\b[a-z][a-z0-9]+(?:_[a-z0-9]+){1,}\b")),
]


def extract_typed_tokens(text: str) -> list[tuple[str, str]]:
    """Return [(subtype, token)] of distinctive identifiers found in `text`."""
    out: list[tuple[str, str]] = []
    for subtype, pat in TYPED_PATTERNS:
        for m in pat.findall(text):
            tok = m if isinstance(m, str) else m[0]
            tok = tok.strip("\"'.,()[]{}")
            if len(tok) >= 4 and not any(ord(c) < 32 for c in tok):  # no control chars
                out.append((subtype, tok))
    return out


def _fts_tri_rows(conn, token: str) -> list[int] | None:
    """Fast substring lookup via the trigram FTS index (needs >=3 chars). Returns matching
    chunk rowids, or None if the token is too short / the MATCH can't be formed."""
    if len(token) < 3:
        return None
    phrase = '"' + token.replace('"', '""') + '"'
    try:
        rows = conn.execute("SELECT rowid FROM fts_tri WHERE fts_tri MATCH ?", (phrase,)).fetchall()
    except Exception:
        return None
    return [r[0] for r in rows]


def gold_sessions_for_token(conn, token: str, *, cap: int = 6) -> set[str] | None:
    """Oracle: sessions whose text literally contains `token`, subagent→parent collapsed.
    Uses the trigram index to find candidate rows, then an `instr` substring check as the
    authoritative filter. Returns None if 0 or > cap sessions (not a clean known-item target)."""
    rowids = _fts_tri_rows(conn, token)
    if not rowids:
        return None
    qmarks = ",".join("?" * len(rowids))
    rows = conn.execute(
        f"""SELECT COALESCE(parent_session_id, session_id), lower(lexical_text)
            FROM chunks WHERE id IN ({qmarks})""",
        rowids,
    ).fetchall()
    gold = {sid for sid, lex in rows if sid and token.lower() in lex}
    if not gold or len(gold) > cap:
        return None
    return gold


def token_absent(conn, token: str) -> bool:
    """True iff `token` appears in NO chunk (trigram prefilter + instr confirm)."""
    rowids = _fts_tri_rows(conn, token)
    if not rowids:
        return True
    qmarks = ",".join("?" * len(rowids))
    row = conn.execute(
        f"""SELECT 1 FROM chunks WHERE id IN ({qmarks})
            AND instr(lower(lexical_text), lower(?)) > 0 LIMIT 1""",
        [*rowids, token],
    ).fetchone()
    return row is None
