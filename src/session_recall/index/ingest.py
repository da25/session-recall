"""Incremental ingest: corpus walk -> parse -> chunk -> batch-embed (cached) -> store.

Incremental at two granularities:
- file: skip files whose (size, mtime, inode) are unchanged since last index.
- chunk: skip chunks whose content_hash is unchanged; reuse cached vectors for identical
  text (even across sessions); only embed genuinely new/changed text — in batches.

Library module; the CLI (`session_recall.cli`) owns the user-facing surface.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path

import sqlite_vec

from ..config import settings
from ..log import get_logger
from . import embed as E
from . import store as S
from .chunk import CHUNKER_VERSION, Chunk, round_to_chunks
from .parse import PARSER_VERSION, parse_session

log = get_logger("ingest")


def record_provenance(conn) -> list[str]:
    """Stamp the index with the pipeline provenance that the text-only model_fingerprint
    can't capture: chunker/parser versions and the live ollama model digest. Warns (and
    returns the warnings) when any of them drifted from what built the existing index —
    a signal to re-ingest. Purely additive metadata; never blocks (§27)."""
    warnings: list[str] = []
    checks = [("chunker_version", CHUNKER_VERSION), ("parser_version", PARSER_VERSION)]
    digest = E.model_digest()
    if digest:
        checks.append(("embed_model_digest", digest))
    has_chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0] > 0
    for key, val in checks:
        prior = S.get_meta(conn, key)
        if prior is not None and prior != val and has_chunks:
            msg = f"{key} changed {prior!r} → {val!r}; existing chunks predate it — re-ingest"
            warnings.append(msg)
            log.warning("ingest.provenance_drift", key=key, old=prior, new=val)
        S.set_meta(conn, key, val)
    conn.commit()
    return warnings


def discover(
    projects_dir: Path | None = None, *, include_subagents: bool | None = None
) -> list[Path]:
    root = projects_dir or settings.projects_dir
    inc = settings.include_subagents if include_subagents is None else include_subagents
    main = [
        p
        for p in root.glob("*/*.jsonl")
        if "/subagents/" not in str(p) and "/tool-results/" not in str(p)
    ]
    if not inc:
        return sorted(main)
    # subagent transcripts can nest deeper than one level, so rglob + path filter
    subs = [
        p
        for p in root.rglob("*.jsonl")
        if "/subagents/" in str(p) and "/tool-results/" not in str(p)
    ]
    return sorted(main + subs)


def scan_status(conn, projects_dir: Path | None = None) -> dict:
    """The index 'cursor' vs Claude Code's current state: what's new / changed / removed
    since the last ingest, so the user (and the skill) can decide to refresh."""
    disk = discover(projects_dir)
    indexed = {
        row[0]: (row[1], row[2], row[3])
        for row in conn.execute("SELECT path, size, mtime, inode FROM files")
    }
    new: list[str] = []
    changed: list[str] = []
    unchanged = 0
    for p in disk:
        key = str(p)
        st = p.stat()
        if key not in indexed:
            new.append(key)
        elif (st.st_size, st.st_mtime, st.st_ino) != indexed[key]:
            changed.append(key)
        else:
            unchanged += 1
    removed = [k for k in indexed if not Path(k).exists()]
    model = conn.execute("SELECT value FROM meta WHERE key='model_fingerprint'").fetchone()
    return {
        "disk_files": len(disk),
        "indexed_files": len(indexed),
        "new": len(new),
        "changed": len(changed),
        "unchanged": unchanged,
        "removed": len(removed),
        "pending": len(new) + len(changed),
        "fresh": (len(new) + len(changed) + len(removed)) == 0,
        "total_chunks": conn.execute("SELECT count(*) FROM chunks").fetchone()[0],
        "sessions": conn.execute("SELECT count(DISTINCT session_id) FROM chunks").fetchone()[0],
        "last_indexed": conn.execute("SELECT max(last_indexed) FROM files").fetchone()[0],
        "model": model[0] if model else None,
        "new_sample": [Path(p).stem[:8] for p in new[:6]],
        "changed_sample": [Path(p).stem[:8] for p in changed[:6]],
    }


def _batches(seq: list[Chunk], n: int) -> Iterator[list[Chunk]]:
    it = iter(seq)
    while batch := list(islice(it, n)):
        yield batch


def ingest_file(conn, path: Path, *, stats: dict, batch_size: int) -> None:
    st = path.stat()
    key = str(path)
    if S.file_unchanged(conn, key, st.st_size, st.st_mtime, st.st_ino):
        stats["files_skipped"] += 1
        return

    chunks = [c for r in parse_session(path) for c in round_to_chunks(r, key)]
    ready: list[tuple[Chunk, bytes]] = []
    pending: list[Chunk] = []
    for c in chunks:
        prior = S.existing_hash(conn, c.session_id, c.round_index, c.sub_index)
        if prior is not None and prior[1] == c.content_hash:
            stats["chunks_unchanged"] += 1
            continue
        blob = S.get_cached_vec(conn, c.content_hash)
        if blob is not None:
            ready.append((c, blob))
            stats["cache_hits"] += 1
        else:
            pending.append(c)

    for batch in _batches(pending, batch_size):
        vecs = E.embed_many([c.doc_input for c in batch])
        for c, vec in zip(batch, vecs, strict=True):
            blob = sqlite_vec.serialize_float32(vec)
            S.set_cached_vec(conn, c.content_hash, blob)
            ready.append((c, blob))
            stats["embedded"] += 1

    for c, blob in ready:
        S.upsert_chunk(conn, c, blob)
        stats["chunks_written"] += 1
    S.record_file(conn, key, st.st_size, st.st_mtime, st.st_ino, len(chunks))
    conn.commit()
    stats["files_indexed"] += 1


def run_ingest(
    db_path: Path, files: Iterable[Path] | None = None, *, batch_size: int | None = None
) -> dict:
    batch_size = batch_size or settings.embed_batch_size
    conn = S.connect(db_path)
    targets = list(files) if files else discover()
    prov_warnings = record_provenance(conn)
    stats = dict(
        files_indexed=0,
        files_skipped=0,
        chunks_written=0,
        chunks_unchanged=0,
        embedded=0,
        cache_hits=0,
        files_removed=0,
        chunks_removed=0,
    )
    log.info("ingest.start", files=len(targets), db=str(db_path), batch_size=batch_size)
    for i, path in enumerate(targets, start=1):
        try:
            ingest_file(conn, path, stats=stats, batch_size=batch_size)
        except Exception as e:
            log.error("ingest.file_failed", path=str(path), error=str(e))
        if i % 25 == 0:
            log.info("ingest.progress", done=i, total=len(targets), **stats)
    # Prune sessions deleted from disk — only on a FULL-corpus ingest (not a targeted subset,
    # which would otherwise prune everything outside the subset). Reconciles the index so
    # `status`/`doctor` can reach `fresh` instead of being stuck on a permanent "removed".
    if not files:
        pruned = S.prune_deleted(conn)
        stats["files_removed"] = pruned["files_removed"]
        stats["chunks_removed"] = pruned["chunks_removed"]
    total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    log.info("ingest.done", total_chunks=total, **stats)
    return {**stats, "total_chunks": total, "provenance_warnings": prov_warnings}
