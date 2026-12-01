"""Invariant + operational eval suites (§30, Phase 1) — properties that must hold regardless
of ranking scores, plus pipeline oracles. Complements the scored query sets: these catch
correctness bugs that averaged metrics hide. Every check is defensive and reports pass/fail.

    uv run python eval/suites/checks.py [--db PATH]
    # or: session-recall check
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import tempfile
from pathlib import Path

from session_recall import store as S
from session_recall.config import settings

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def _c(name: str, ok: bool, detail: str) -> dict:
    return {"name": name, "status": "ok" if ok else "fail", "detail": detail}


def _tri_sessions(conn, token: str) -> set[str]:
    phrase = '"' + token.replace('"', '""') + '"'
    try:
        rows = conn.execute(
            """SELECT COALESCE(c.parent_session_id, c.session_id), lower(c.lexical_text)
               FROM fts_tri t JOIN chunks c ON c.id = t.rowid WHERE fts_tri MATCH ?""",
            (phrase,),
        ).fetchall()
    except Exception:
        return set()
    return {s for s, lex in rows if s and token.lower() in lex}


# ---- invariants (search-level properties) ----


def inv_pin_rank1(conn) -> dict:
    """A full, discriminative UUID query must rank its session #1 (exact-id pin invariant)."""
    from session_recall.search import search

    rows = conn.execute(
        "SELECT lexical_text FROM chunks WHERE lexical_text LIKE '%-%-%-%-%' LIMIT 3000"
    ).fetchall()
    tested = failed = 0
    for (lex,) in rows:
        if tested >= 25:
            break
        m = _UUID.search(lex or "")
        if not m:
            continue
        uid = m.group(0)
        gold = _tri_sessions(conn, uid)
        if len(gold) != 1:  # only discriminative ids give a well-defined #1
            continue
        tested += 1
        res = search(conn, uid, k=5)
        keys = {res[0]["session_id"], res[0].get("parent_session_id")} if res else set()
        if not (res and (keys & gold)):
            failed += 1
    return _c("pin: full UUID → rank 1", failed == 0, f"{tested - failed}/{tested} ranked #1")


def inv_determinism(conn) -> dict:
    from session_recall.search import search

    q = "error handling and retry with backoff"
    a = [r["session_id"] for r in search(conn, q, k=10)]
    b = [r["session_id"] for r in search(conn, q, k=10)]
    return _c("determinism: same query → same order", a == b, f"{len(a)} results stable")


def inv_dedup_soundness(conn) -> dict:
    """Every `also_in` entry must truly share the winner's content_hash (only identical
    content is ever collapsed — no false merge)."""
    from session_recall.search import search

    row = conn.execute(
        """SELECT content_hash, count(DISTINCT session_id) ns FROM chunks
           GROUP BY content_hash HAVING ns >= 2 ORDER BY ns DESC LIMIT 1"""
    ).fetchone()
    if not row:
        return _c("dedup: also_in shares content_hash", True, "no cross-session dups present")
    chash = row[0]
    probe = conn.execute(
        "SELECT user_prompt FROM chunks WHERE content_hash=? LIMIT 1", (chash,)
    ).fetchone()[0]
    res = search(conn, (probe or "")[:60], k=10)
    bad = 0
    checked = 0
    for r in res:
        for a in r.get("also_in", []):
            checked += 1
            hit = conn.execute(
                "SELECT content_hash FROM chunks WHERE session_id=? AND round_index=? LIMIT 1",
                (a["session_id"], a["round_index"]),
            ).fetchone()
            win = conn.execute(
                "SELECT content_hash FROM chunks WHERE session_id=? AND round_index=? LIMIT 1",
                (r["session_id"], r["round_index"]),
            ).fetchone()
            if not (hit and win and hit[0] == win[0]):
                bad += 1
    return _c("dedup: also_in shares content_hash", bad == 0,
              f"{checked} collapsed entries checked, {bad} mismatched")


def inv_subagent_attribution(conn) -> dict:
    """Subagent-only content surfaces, flagged + attributed to a real parent that `show` reads."""
    from session_recall.search import search, show_session

    row = conn.execute(
        """SELECT c.embed_text, c.session_id FROM chunks c
           WHERE c.is_sidechain=1 AND c.parent_session_id IS NOT NULL
             AND length(c.embed_text) BETWEEN 200 AND 1500
             AND NOT EXISTS (SELECT 1 FROM chunks m WHERE m.is_sidechain=0
                             AND m.content_hash=c.content_hash)
           ORDER BY c.round_index DESC LIMIT 1"""
    ).fetchone()
    if not row:
        return _c("subagent: attributed + readable", True, "no subagent-only content present")
    probe = " ".join((row[0] or "").split()[:14])
    res = search(conn, probe, k=10)
    sub = next((r for r in res if r.get("is_sidechain")), None)
    if not sub:
        return _c("subagent: attributed + readable", False, "subagent content did not surface")
    _sid, items = show_session(conn, sub["session_id"][:12])
    ok = bool(sub.get("parent_session_id")) and len(items) > 0
    return _c("subagent: attributed + readable", ok,
              f"surfaced, parent={sub['parent_session_id'][:8]}, show→{len(items)} rounds")


def inv_empty_not_error(conn) -> dict:
    """Scoped search on a bogus session id → empty results + unresolved, never an exception."""
    from session_recall.search import resolve_sessions, search_scoped

    try:
        ids, missing = resolve_sessions(conn, ["deadbeefdeadbeef"])
        res = search_scoped(conn, "anything", ids, k=5)
        ok = ids == [] and missing == ["deadbeefdeadbeef"] and res == []
        return _c("scope: bogus id → empty, not error", ok,
                  f"unresolved={missing}, results={len(res)}")
    except Exception as e:
        return _c("scope: bogus id → empty, not error", False, f"raised {type(e).__name__}: {e}")


def inv_filter_soundness(conn) -> dict:
    """A discriminative id: filtering by its OWN project keeps it (completeness); filtering by
    a bogus project drops it and every returned row is in-filter (soundness). Catches the
    classic post-filter-truncation trap in filtered vector search."""
    from session_recall.search import search

    rows = conn.execute(
        "SELECT lexical_text, cwd FROM chunks WHERE cwd IS NOT NULL "
        "AND lexical_text LIKE '%-%-%-%-%' LIMIT 3000"
    ).fetchall()
    for lex, cwd in rows:
        m = _UUID.search(lex or "")
        proj = os.path.basename(cwd) if cwd else ""
        if not m or not proj:
            continue
        uid = m.group(0)
        if len(_tri_sessions(conn, uid)) != 1:
            continue
        g = search(conn, uid, k=10)
        gold = _tri_sessions(conn, uid)
        if not any(gold & ({r["session_id"]} | {r.get("parent_session_id") or ""}) for r in g):
            continue  # global didn't find it; not a valid probe
        kept = search(conn, uid, k=10, project=proj)
        complete = any(
            gold & ({r["session_id"]} | {r.get("parent_session_id") or ""}) for r in kept
        )
        in_filter = all(proj.lower() in (r["project"] or "").lower() for r in kept)
        bogus = search(conn, uid, k=10, project="zzz_nonexistent_project_xyz")
        ok = complete and in_filter and bogus == []
        return _c("filter: soundness + completeness", ok,
                  f"proj={proj}, kept={complete}, in-filter={in_filter}, bogus-empty={bogus == []}")
    return _c("filter: soundness + completeness", True, "no discriminative id with a project")


# ---- operational oracles (pipeline correctness) ----


def inv_cascade_integrity(conn) -> dict:
    """fts_word, fts_tri and vec_chunks each hold exactly one row per chunk — no orphaned
    derived rows. This is the property that makes `DELETE FROM chunks` a COMPLETE cascade
    (via the chunks_ad trigger), which both upsert and the deleted-session prune rely on."""
    n = {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
         for t in ("chunks", "fts_word", "fts_tri", "vec_chunks")}
    ok = n["chunks"] == n["fts_word"] == n["fts_tri"] == n["vec_chunks"]
    return _c("cascade: fts+vec rows == chunks", ok,
              f"chunks={n['chunks']} word={n['fts_word']} tri={n['fts_tri']} vec={n['vec_chunks']}")


def op_prune_deleted(conn) -> dict:
    """Deleted-session prune oracle: ingest a real session into a throwaway DB, delete its
    file, prune → chunks + files + vec all return to zero, and a second prune is a no-op
    (idempotent). Proves the index can reconcile files removed from disk."""
    import shutil

    from session_recall.ingest import run_ingest

    row = conn.execute(
        """SELECT source_path, count(*) n FROM chunks WHERE is_sidechain=0
           GROUP BY source_path HAVING n BETWEEN 2 AND 20 ORDER BY n LIMIT 1"""
    ).fetchone()
    if not row or not Path(row[0]).exists():
        return _c("prune: deleted file → rows gone", True, "no suitable session")
    src = Path(row[0])
    with tempfile.TemporaryDirectory() as d:
        tmpfile = Path(d) / src.name
        shutil.copy(src, tmpfile)
        tmpdb = Path(d) / "r.db"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            run_ingest(tmpdb, [tmpfile])       # explicit file list → no corpus-wide prune here
        c = S.connect(tmpdb)
        before = c.execute("SELECT count(*) FROM chunks").fetchone()[0]
        tmpfile.unlink()                       # the session vanishes from disk
        r1 = S.prune_deleted(c)                # prunes it
        r2 = S.prune_deleted(c)                # idempotent: nothing left
        after = c.execute("SELECT count(*) FROM chunks").fetchone()[0]
        nf = c.execute("SELECT count(*) FROM files").fetchone()[0]
        nv = c.execute("SELECT count(*) FROM vec_chunks").fetchone()[0]
    ok = (before > 0 and after == 0 and nf == 0 and nv == 0
          and r1["chunks_removed"] == before and r2["files_removed"] == 0)
    return _c("prune: deleted file → rows gone", ok,
              f"before={before} after={after} files={nf} vec={nv} idempotent={r2['files_removed'] == 0}")


def op_migration_fresh(conn) -> dict:
    mem = S.connect(":memory:")
    uv = mem.execute("PRAGMA user_version").fetchone()[0]
    fp = S.get_meta(mem, "model_fingerprint")
    ok = uv == S.SCHEMA_VERSION and bool(fp)
    return _c("migration: fresh DB at latest schema", ok,
              f"user_version={uv}, fingerprint set={bool(fp)}")


def op_provenance_present(conn) -> dict:
    keys = ["chunker_version", "parser_version"]
    vals = {k: S.get_meta(conn, k) for k in keys}
    ok = all(vals.values())
    return _c("provenance: versions stamped", ok, ", ".join(f"{k}={v}" for k, v in vals.items()))


def op_content_hash_stable(conn) -> dict:
    """Re-chunking the same session twice yields identical content_hashes (determinism)."""
    from session_recall.chunk import round_to_chunks
    from session_recall.ingest import discover
    from session_recall.parse import parse_session

    files = discover(include_subagents=False)
    if not files:
        return _c("chunk: content_hash stable", True, "no files")
    f = files[0]
    h1 = [c.content_hash for r in parse_session(f) for c in round_to_chunks(r, str(f))]
    h2 = [c.content_hash for r in parse_session(f) for c in round_to_chunks(r, str(f))]
    return _c("chunk: content_hash stable", h1 == h2, f"{len(h1)} chunks, identical={h1 == h2}")


def op_parse_monotonic(conn) -> dict:
    from session_recall.ingest import discover
    from session_recall.parse import parse_session

    files = discover(include_subagents=False)
    if not files:
        return _c("parse: round_index monotonic from 1", True, "no files")
    rounds = parse_session(files[0])
    idxs = [r.round_index for r in rounds]
    ok = idxs == list(range(1, len(idxs) + 1)) and all(r.user_prompt.strip() for r in rounds)
    return _c("parse: round_index monotonic from 1", ok, f"{len(idxs)} rounds")


def op_incremental_equals_batch(conn) -> dict:
    """The core append-only promise: ingesting files all-at-once vs one-then-the-next yields
    the identical searchable state (same chunks). Builds two throwaway DBs from the 2 smallest
    sessions and compares chunk identity. (Embeds a few chunks; logs suppressed.)"""
    from session_recall.ingest import run_ingest

    # pick 2 SMALL BUT NON-EMPTY sessions (fewest chunks ≥2) from the live index, by source path
    rows = conn.execute(
        """SELECT source_path, count(*) n FROM chunks WHERE is_sidechain=0
           GROUP BY source_path HAVING n BETWEEN 2 AND 20 ORDER BY n LIMIT 2"""
    ).fetchall()
    files = [Path(r[0]) for r in rows if Path(r[0]).exists()]
    if len(files) < 2:
        return _c("incremental ≡ batch", True, "need ≥2 non-empty files")
    q = ("SELECT session_id, round_index, sub_index, content_hash FROM chunks "
         "ORDER BY session_id, round_index, sub_index")
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.db", Path(d) / "b.db"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            run_ingest(a, files)            # batch: both at once
            run_ingest(b, [files[0]])       # incremental: one…
            run_ingest(b, [files[1]])       # …then the next
        rows_a = S.connect(a).execute(q).fetchall()
        rows_b = S.connect(b).execute(q).fetchall()
    ok = rows_a == rows_b and len(rows_a) > 0
    return _c("incremental ≡ batch", ok, f"{len(rows_a)} chunks, identical={rows_a == rows_b}")


def op_no_external_egress(conn) -> dict:
    """Privacy guarantee, executable: block every non-localhost socket, run a real search, and
    assert it still works — proving the corpus only ever talks to local ollama + SQLite, so
    nothing leaves the machine. Any outbound to a non-local host is recorded as a breach."""
    import socket

    from session_recall.search import search

    real_connect = socket.socket.connect
    breaches: list[str] = []

    def guard(self, address):
        host = str(address[0]) if isinstance(address, tuple) else str(address)
        if host in ("localhost", "::1") or host.startswith("127."):
            return real_connect(self, address)
        breaches.append(host)
        raise OSError(f"egress blocked to {host}")

    socket.socket.connect = guard  # type: ignore[method-assign]
    try:
        search(conn, "egress guard probe", k=3)  # embeds via local ollama + queries SQLite
        ok = not breaches
    except Exception as e:  # a blocked external connection, or any other failure
        ok = False
        breaches.append(f"{type(e).__name__}: {e}")
    finally:
        socket.socket.connect = real_connect  # type: ignore[method-assign]
    return _c("egress: localhost-only (nothing leaves the box)", ok,
              "no external connections" if ok else f"breaches={breaches}")


CHECKS = [
    inv_pin_rank1, inv_determinism, inv_dedup_soundness, inv_subagent_attribution,
    inv_empty_not_error, inv_filter_soundness, inv_cascade_integrity, op_migration_fresh,
    op_provenance_present, op_content_hash_stable, op_parse_monotonic,
    op_incremental_equals_batch, op_prune_deleted, op_no_external_egress,
]


def run_checks(db: Path) -> dict:
    conn = S.connect(db)
    checks = []
    for fn in CHECKS:
        try:
            checks.append(fn(conn))
        except Exception as e:
            checks.append(_c(fn.__name__, False, f"raised {type(e).__name__}: {e}"))
    worst = "fail" if any(c["status"] == "fail" for c in checks) else "ok"
    return {"overall": worst, "checks": checks}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=settings.db_path)
    a = ap.parse_args()
    rep = run_checks(a.db)
    for c in rep["checks"]:
        glyph = "✓" if c["status"] == "ok" else "✗"
        print(f"  {glyph} {c['name']}  —  {c['detail']}")
    print(f"\noverall: {rep['overall']}")
    raise SystemExit(0 if rep["overall"] == "ok" else 1)


if __name__ == "__main__":
    main()
