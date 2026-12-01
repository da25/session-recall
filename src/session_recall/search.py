"""Retrieval core: ID-router -> 3 lanes -> own RRF (+ exact-match pin) -> MaxP session.

- ID router: detect UUID/hex/path/PR#/CamelCase/snake_case in the query. If present, use
  the `code retrieval` query prefix AND pin chunks that contain the literal token above
  fusion (a dense reranker must never demote an exact identifier hit).
- Three lanes: dense (sqlite-vec), word-BM25 (FTS5 unicode61), trigram substring (FTS5).
- Own RRF, then exact-match pin.
- MaxP session roll-up: a session scores by its best chunk; results are grouped by session
  with the winning round and a ready-to-run resume command.

The CLI (`session_recall.cli`) owns the user-facing surface; this module is the library.
"""

from __future__ import annotations

import math
import os
import re
from array import array

import sqlite_vec

from .config import settings
from .index import embed as E

_ID_PATTERNS = [
    re.compile(r"[0-9a-f]{6,}", re.I),  # UUID fragment / SHA / hex
    re.compile(r"#\d+"),  # PR / issue number
    re.compile(r"\b[a-z]+_[a-z_]+\b", re.I),  # snake_case
    re.compile(r"\b[a-z]+[A-Z][a-zA-Z]+\b"),  # camelCase / PascalCase
    re.compile(r"[\w./-]+/[\w./-]+\.\w+"),  # path/with/file.ext
]


def route(query: str) -> tuple[bool, list[str]]:
    """Return (is_code_or_id, exact_terms_to_pin)."""
    terms: list[str] = []
    for pat in _ID_PATTERNS:
        terms += pat.findall(query)
    # also treat any token >=6 chars with a digit or underscore/dot as literal
    for tok in query.split():
        if len(tok) >= 6 and re.search(r"[\d._/-]", tok):
            terms.append(tok)
    uniq = sorted({t.strip("\"'.,") for t in terms if len(t.strip("\"'.,")) >= 3})
    return (bool(uniq), uniq)


def _fts(conn, table: str, query: str, k: int) -> list[int]:
    match = " OR ".join(f'"{t}"' for t in query.split() if t.strip())
    if not match:
        return []
    try:
        rows = conn.execute(
            f"SELECT rowid FROM {table} WHERE {table} MATCH ? ORDER BY rank LIMIT ?",
            (match, k),
        ).fetchall()
    except Exception:
        return []
    return [r[0] for r in rows]


def _dense(conn, query: str, *, code: bool, k: int) -> list[int]:
    vec = sqlite_vec.serialize_float32(E.embed(E.query_input(query, code=code)))
    rows = conn.execute(
        "SELECT rowid FROM vec_chunks WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
        (vec, k),
    ).fetchall()
    return [r[0] for r in rows]


def _fuzzy_tri(conn, query: str, k: int) -> list[int]:
    """Opt-in fuzzy lane: match on TRIGRAM OVERLAP, not contiguous substring. Decompose each
    query token into overlapping 3-grams and OR them, so FTS5 bm25 ranks docs by how many of
    the query's trigrams they contain — a one-char typo only perturbs ~3 trigrams, so the right
    doc still scores highly. Noisy by design → de-ranked (fuzzy_weight) + default off."""
    grams: set[str] = set()
    for w in query.split():
        for i in range(len(w) - 2):
            grams.add(w[i : i + 3])
    if not grams:
        return []
    match = " OR ".join('"' + g.replace('"', '""') + '"' for g in grams)
    try:
        rows = conn.execute(
            "SELECT rowid FROM fts_tri WHERE fts_tri MATCH ? ORDER BY rank LIMIT ?",
            (match, k),
        ).fetchall()
    except Exception:
        return []
    return [r[0] for r in rows]


def lane_signals(conn, query: str, *, pool: int | None = None) -> dict:
    """Raw PRE-FUSION per-lane evidence + derived confidence features, from a SINGLE embed.
    This is the substrate for (a) abstention calibration — RRF is score-blind, so confidence
    must come from these raw signals — and (b) offline fusion sweeps (cache these once, re-fuse
    many ways). Returns the raw rowid lists plus features; it does not fuse/roll-up."""
    pool = pool or settings.pool
    is_code, pins = route(query)
    qvec = sqlite_vec.serialize_float32(E.embed(E.query_input(query, code=is_code)))
    dense = conn.execute(
        "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
        (qvec, pool),
    ).fetchall()
    word = _fts(conn, "fts_word", query, pool)
    tri = _fts(conn, "fts_tri", query, pool)
    dense_ids = [r[0] for r in dense]
    cand = set(dense_ids) | set(word) | set(tri)

    pin_fired = False
    if pins and cand:
        qm = ",".join("?" * len(cand))
        rows = conn.execute(
            f"SELECT lower(lexical_text) FROM chunks WHERE id IN ({qm})", list(cand)
        ).fetchall()
        pin_fired = any(any(p.lower() in (lex or "") for p in pins) for (lex,) in rows)

    top5 = [set(dense_ids[:5]), set(word[:5]), set(tri[:5])]
    agree: dict[int, int] = {}
    for s in top5:
        for d in s:
            agree[d] = agree.get(d, 0) + 1
    lane_agreement = max(agree.values()) if agree else 0

    # a quick fused-top (RRF over the 3 exact lanes + pin), for comparison with raw features
    fused: dict[int, float] = {}
    for lst in (dense_ids, word, tri):
        for rank, rid in enumerate(lst, start=1):
            fused[rid] = fused.get(rid, 0.0) + 1.0 / (settings.rrf_k + rank)
    if pin_fired:
        fused[max(fused, key=lambda i: fused[i])] += settings.pin_bonus if fused else 0.0
    fused_top = max(fused.values()) if fused else 0.0

    return {
        "is_code": is_code,
        "pin_fired": int(pin_fired),
        "dense_top": (1.0 / (1.0 + dense[0][1])) if dense else 0.0,
        "dense_margin": (dense[1][1] - dense[0][1]) if len(dense) >= 2 else 0.0,
        "lane_agreement": lane_agreement,
        "n_results": len(cand),
        "fused_top": fused_top,
        "dense_ids": dense_ids,
        "word_ids": word,
        "tri_ids": tri,
    }


def search(
    conn,
    query: str,
    *,
    k: int = 10,
    pool: int | None = None,
    since: str | None = None,
    project: str | None = None,
    exclude: list[str] | None = None,
    dedup: bool = True,
    fuzzy: bool = False,
    min_score: float = 0.0,
    _lanes: tuple[list[int], list[int], list[int]] | None = None,
) -> list[dict]:
    pool = pool or settings.pool
    # widen the pool when filtering so matches aren't lost before the filter applies
    retrieve = pool * 3 if (since or project) else pool
    is_code, pin_terms = route(query)
    # `_lanes` lets a sweep cache the (embed-dependent) lane lists once and re-fuse many ways
    # offline — same fusion code, no re-embedding (see .playground/sweep_fuzzy_weight.py).
    if _lanes is not None:
        lanes = [list(_lanes[0]), list(_lanes[1]), list(_lanes[2])]
    else:
        lanes = [
            _dense(conn, query, code=is_code, k=retrieve),
            _fts(conn, "fts_word", query, retrieve),
            _fts(conn, "fts_tri", query, retrieve),
        ]
    fused: dict[int, float] = {}
    exact_ids: set[int] = set()
    lane_count: dict[int, int] = {}  # how many exact lanes corroborate each chunk (confidence)
    for lst in lanes:
        for rank, rowid in enumerate(lst, start=1):
            fused[rowid] = fused.get(rowid, 0.0) + 1.0 / (settings.rrf_k + rank)
            exact_ids.add(rowid)
            lane_count[rowid] = lane_count.get(rowid, 0) + 1
    # opt-in fuzzy lane: de-ranked so an exact hit (pin + full-weight lanes) always dominates;
    # it only lifts results when the exact lanes found little (e.g. a mistyped identifier).
    fuzzy_ids: set[int] = set()
    if fuzzy:
        w = settings.fuzzy_weight
        for rank, rowid in enumerate(_fuzzy_tri(conn, query, retrieve), start=1):
            fused[rowid] = fused.get(rowid, 0.0) + w * 1.0 / (settings.rrf_k + rank)
            fuzzy_ids.add(rowid)
    if not fused:
        return []

    # exact-match pin: any chunk whose lexical_text literally contains a routed term
    if pin_terms:
        ids = list(fused)
        qmarks = ",".join("?" * len(ids))
        rows = conn.execute(
            f"SELECT id, lower(lexical_text) FROM chunks WHERE id IN ({qmarks})", ids
        ).fetchall()
        for cid, lex in rows:
            if any(t.lower() in lex for t in pin_terms):
                fused[cid] += settings.pin_bonus

    # hydrate chunk rows
    ids = sorted(fused, key=lambda i: fused[i], reverse=True)
    qmarks = ",".join("?" * len(ids))
    meta = {
        row[0]: row
        for row in conn.execute(
            f"""SELECT id, session_id, project, round_index, user_prompt, first_ts,
                       cwd, source_path, content_hash, parent_session_id, is_sidechain
                FROM chunks WHERE id IN ({qmarks})""",
            ids,
        ).fetchall()
    }

    # MaxP roll-up, grouped by PARENT session (§6): a subagent chunk rolls up under its parent
    # session_id, so it reinforces an already-plausible session instead of appearing as a
    # separate one — and is de-ranked (sidechain_weight) so it only wins when clearly more
    # relevant. The stored session_id stays the winning chunk's OWN id so `show` reads it.
    best: dict[str, dict] = {}
    for cid in ids:
        _, sess, proj, rnd, prompt, ts, cwd, src, chash, parent, side = meta[cid]
        if project and project.lower() not in (proj or "").lower():
            continue
        if since and (ts or "") < since:
            continue
        score = fused[cid] * (settings.sidechain_weight if side else 1.0)
        gkey = parent or sess
        # --exclude: skip if the session (or its parent, for subagents) matches any prefix.
        # Applied before `best` is updated so excluded sessions never influence scores or
        # appear in the `also_in` dedup list.
        if exclude and any(gkey.startswith(p) or sess.startswith(p) for p in exclude):
            continue
        if gkey not in best or score > best[gkey]["score"]:
            best[gkey] = dict(
                session_id=sess,
                parent_session_id=parent,
                is_sidechain=bool(side),
                cid=cid,
                project=proj,
                round_index=rnd,
                score=score,
                prompt=(prompt or "")[:140].replace("\n", " "),
                first_ts=ts,
                cwd=cwd,
                source_path=src,
                content_hash=chash,
            )

    # Cross-session dedup (§27): resumed/forked sessions replay the SAME exchange into a new
    # session file, so the identical winning chunk can roll up under several session_ids and
    # flood the pool. Collapse sessions whose best chunk shares a content_hash, keeping the
    # top-scored one and recording the rest as `also_in` provenance. Precision-safe: distinct
    # content has a distinct hash (never collapsed), and non-duplicate order is untouched.
    ordered = sorted(best.values(), key=lambda d: d["score"], reverse=True)
    deduped: list[dict] = []
    seen: dict[str, dict] = {}
    for r in ordered:
        keep = seen.get(r["content_hash"]) if dedup else None
        if keep is None:
            r["also_in"] = []
            seen[r["content_hash"]] = r
            deduped.append(r)
        else:
            keep["also_in"].append(
                {"session_id": r["session_id"], "round_index": r["round_index"],
                 "first_ts": r["first_ts"]}
            )
    ranked = deduped[:k]
    for r in ranked:
        r.pop("content_hash", None)  # internal dedup key; not part of the result contract
        # a hit is "fuzzy" if its winning chunk came ONLY from the fuzzy lane (approximate
        # match) — so the reasoner knows not to treat it as an exact identifier hit.
        cid = r.pop("cid", None)
        r["fuzzy"] = bool(fuzzy and cid in fuzzy_ids and cid not in exact_ids)
        # confidence = how many of the 3 exact lanes corroborate this hit (0-3). Multi-lane
        # agreement was the strongest answerability signal in the abstention study (§32); a
        # lone-lane hit is weaker. Surfaced so the reasoner can weight corroboration.
        r["lane_agreement"] = lane_count.get(cid, 0)
        # label by the PARENT session when the hit is a subagent (its own cwd/size are the
        # subagent's, not the conversation's); the project basename + round count come from
        # the parent so the row reads as "conversation P, matched in its subagent".
        label_sid = r.get("parent_session_id") or r["session_id"]
        cwd_row = conn.execute(
            "SELECT cwd FROM chunks WHERE session_id=? ORDER BY round_index LIMIT 1",
            (label_sid,),
        ).fetchone()
        if cwd_row and cwd_row[0]:
            r["project"] = os.path.basename(cwd_row[0])
        size_row = conn.execute(
            "SELECT max(round_index) FROM chunks WHERE session_id=?", (label_sid,)
        ).fetchone()
        r["session_rounds"] = size_row[0] if size_row else None
    if min_score:  # post-filter: drop the low-confidence tail (abstention control, §30)
        ranked = [r for r in ranked if r["score"] >= min_score]
    return ranked


def resolve_session(conn, prefix: str) -> str:
    """Resolve a session-id prefix (e.g. the 8-char form shown in results) to the full id."""
    ids = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT session_id FROM chunks WHERE session_id LIKE ? || '%'",
            (prefix,),
        ).fetchall()
    ]
    if not ids:
        raise ValueError(f"no indexed session matches {prefix!r}")
    if len(ids) > 1:
        raise ValueError(f"prefix {prefix!r} is ambiguous: {[i[:8] for i in ids]}")
    return ids[0]


def show_session(
    conn, session_prefix: str, *, round: int | None = None, rounds: tuple[int, int] | None = None
) -> tuple[str, list[dict]]:
    """Read a session's clean rounds (user prompt + assistant text + tool digests) straight
    from the index — no re-parsing, no touching the raw .jsonl. This is the 'read' step of
    search → read → reason."""
    sid = resolve_session(conn, session_prefix)
    q = (
        "SELECT round_index, sub_index, user_prompt, embed_text, first_ts, cwd "
        "FROM chunks WHERE session_id = ?"
    )
    params: list = [sid]
    if round is not None:
        q += " AND round_index = ?"
        params.append(round)
    elif rounds is not None:
        q += " AND round_index BETWEEN ? AND ?"
        params += [rounds[0], rounds[1]]
    q += " ORDER BY round_index, sub_index"
    items = [
        {
            "round_index": r[0],
            "sub_index": r[1],
            "user_prompt": r[2],
            "embed_text": r[3],
            "first_ts": r[4],
            "cwd": r[5],
        }
        for r in conn.execute(q, params).fetchall()
    ]
    return sid, items


def _cos(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb + 1e-9)


def resolve_sessions(conn, prefixes: list[str]) -> tuple[list[str], list[str]]:
    """Resolve a set of session-id prefixes to full ids (tolerant: a prefix may match
    several sessions; all are included). Returns (resolved_ids, unresolved_prefixes)."""
    ids: set[str] = set()
    missing: list[str] = []
    for p in prefixes:
        matched = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT session_id FROM chunks WHERE session_id LIKE ? || '%'",
                (p,),
            ).fetchall()
        ]
        if matched:
            ids.update(matched)
        else:
            missing.append(p)
    return sorted(ids), missing


def search_scoped(
    conn, query: str, session_ids: list[str], *, k: int = 10, min_score: float = 0.0
) -> list[dict]:
    """Search WITHIN a given set of sessions, returning ROUND-level results ranked by
    relevance (brute-force dense cosine over the set's chunks + exact-identifier pin). This
    is the drill-down end of the scope spectrum (one session → collection → global)."""
    if not session_ids:
        return []
    is_code, pins = route(query)
    qmarks = ",".join("?" * len(session_ids))
    rows = conn.execute(
        f"""SELECT c.id, c.session_id, c.round_index, c.embed_text, c.lexical_text,
                   c.first_ts, c.cwd, v.embedding
            FROM chunks c JOIN vec_chunks v ON v.rowid = c.id
            WHERE c.session_id IN ({qmarks})""",
        session_ids,
    ).fetchall()
    if not rows:
        return []
    qvec = E.embed(E.query_input(query, code=is_code))
    best: dict[tuple[str, int], dict] = {}
    for _cid, sid, rnd, et, lex, ts, cwd, blob in rows:
        v = array("f")
        v.frombytes(blob)
        score = _cos(qvec, v)
        if pins and any(p.lower() in (lex or "").lower() for p in pins):
            score += settings.pin_bonus
        key = (sid, rnd)
        if key not in best or score > best[key]["score"]:
            best[key] = {
                "session_id": sid,
                "round_index": rnd,
                "score": score,
                "text": (et or "")[:200].replace("\n", " "),
                "first_ts": ts,
                "cwd": cwd,
                "project": os.path.basename(cwd) if cwd else "?",
            }
    ranked = sorted(best.values(), key=lambda d: d["score"], reverse=True)[:k]
    if min_score:
        ranked = [r for r in ranked if r["score"] >= min_score]
    for r in ranked:
        r["show"] = f"session-recall show {r['session_id'][:8]} --round {r['round_index']}"
    return ranked


def attach_context(conn, results: list[dict], n: int) -> list[dict]:
    """Small-to-big, presentation-only: attach the ±n neighbour rounds of each hit as a
    `context` field. This runs AFTER ranking and never changes what matches or how anything
    ranks — it only enriches the already-chosen results so a reasoner sees surrounding turns.
    """
    if n <= 0:
        return results
    for r in results:
        rnd = r["round_index"]
        rows = conn.execute(
            "SELECT round_index, sub_index, embed_text FROM chunks "
            "WHERE session_id = ? AND round_index BETWEEN ? AND ? AND round_index != ? "
            "ORDER BY round_index, sub_index",
            (r["session_id"], rnd - n, rnd + n, rnd),
        ).fetchall()
        grouped: dict[int, list[str]] = {}
        for ri, _si, et in rows:
            grouped.setdefault(ri, []).append(et or "")
        r["context"] = [
            {"round_index": ri, "text": " ".join(parts)[:300].replace("\n", " ")}
            for ri, parts in sorted(grouped.items())
        ]
    return results
