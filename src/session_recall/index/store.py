"""SQLite store: hardened schema + PRAGMA user_version migrations, one DB file.

Design choices (robustness):
- A `PRAGMA user_version` migration runner executed on OUR connection — which has the
  sqlite-vec extension loaded, so `vec0`/`fts5` DDL works (Alembic/yoyo can't easily load
  the extension on their own connections; the index is rebuildable so a heavy framework
  earns no keep).
- Real constraints: NOT NULL on required columns, CHECK on enumerations/ranges, a
  length(embedding)=dim*4 guard on cached float32 vectors, UNIQUE chunk identity.
- FTS5 external-content tables (`content='chunks'`) + triggers keep the word and trigram
  lanes in lockstep with `chunks` (no text triplication, automatic orphan cleanup). The
  dense lane (`vec0`) is app-inserted (the vector isn't a column) and trigger-deleted.
- Upsert = DELETE + INSERT, so the triggers do all lexical/vector cleanup in one place.
"""

from __future__ import annotations

import datetime as _dt
import sqlite3
from pathlib import Path

import sqlite_vec

from . import embed as E

# ---- migrations: (version, SQL script). Append new ones; never edit shipped ones. ----

_MIGRATION_0001 = f"""
CREATE TABLE meta(
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE files(
    path         TEXT PRIMARY KEY,
    size         INTEGER NOT NULL CHECK(size >= 0),
    mtime        REAL    NOT NULL,
    inode        INTEGER NOT NULL,
    chunk_count  INTEGER NOT NULL DEFAULT 0 CHECK(chunk_count >= 0),
    last_indexed TEXT    NOT NULL
);

CREATE TABLE chunks(
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT    NOT NULL,
    project      TEXT    NOT NULL,
    round_index  INTEGER NOT NULL CHECK(round_index >= 1),
    sub_index    INTEGER NOT NULL CHECK(sub_index >= 0),
    content_hash TEXT    NOT NULL,
    title        TEXT    NOT NULL,
    embed_text   TEXT    NOT NULL,
    lexical_text TEXT    NOT NULL,
    user_prompt  TEXT    NOT NULL,
    first_ts     TEXT,
    last_ts      TEXT,
    git_branch   TEXT,
    cwd          TEXT,
    is_sidechain INTEGER NOT NULL DEFAULT 0 CHECK(is_sidechain IN (0, 1)),
    source_path  TEXT    NOT NULL,
    UNIQUE(session_id, round_index, sub_index)
);
CREATE INDEX idx_chunks_session ON chunks(session_id);
CREATE INDEX idx_chunks_hash    ON chunks(content_hash);
CREATE INDEX idx_chunks_ts      ON chunks(first_ts);

CREATE TABLE embed_cache(
    model_fp     TEXT    NOT NULL,
    content_hash TEXT    NOT NULL,
    dim          INTEGER NOT NULL CHECK(dim > 0),
    embedding    BLOB    NOT NULL CHECK(length(embedding) = dim * 4),
    created_at   TEXT    NOT NULL,
    PRIMARY KEY(model_fp, content_hash)
) WITHOUT ROWID;

CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[{E.DIM}]);

CREATE VIRTUAL TABLE fts_word USING fts5(
    lexical_text, content='chunks', content_rowid='id', tokenize='unicode61'
);
CREATE VIRTUAL TABLE fts_tri USING fts5(
    lexical_text, content='chunks', content_rowid='id', tokenize='trigram'
);

-- keep FTS lanes + dense lane in lockstep with chunks
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO fts_word(rowid, lexical_text) VALUES (new.id, new.lexical_text);
    INSERT INTO fts_tri (rowid, lexical_text) VALUES (new.id, new.lexical_text);
END;
CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO fts_word(fts_word, rowid, lexical_text) VALUES('delete', old.id, old.lexical_text);
    INSERT INTO fts_tri (fts_tri,  rowid, lexical_text) VALUES('delete', old.id, old.lexical_text);
    DELETE FROM vec_chunks WHERE rowid = old.id;
END;
CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO fts_word(fts_word, rowid, lexical_text) VALUES('delete', old.id, old.lexical_text);
    INSERT INTO fts_tri (fts_tri,  rowid, lexical_text) VALUES('delete', old.id, old.lexical_text);
    INSERT INTO fts_word(rowid, lexical_text) VALUES (new.id, new.lexical_text);
    INSERT INTO fts_tri (rowid, lexical_text) VALUES (new.id, new.lexical_text);
END;
"""

# 0002: subagent attribution (§28/§6). Subagent chunks keep their own session_id (no identity
# collision with the parent's rounds) but carry the parent session id for roll-up. Nullable,
# so existing rows migrate untouched and default behaviour is unchanged.
_MIGRATION_0002 = """
ALTER TABLE chunks ADD COLUMN parent_session_id TEXT;
CREATE INDEX idx_chunks_parent ON chunks(parent_session_id);
"""

MIGRATIONS: list[tuple[int, str]] = [(1, _MIGRATION_0001), (2, _MIGRATION_0002)]
SCHEMA_VERSION = MIGRATIONS[-1][0]


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat()


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (key, str(value)))


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def connect(db_path: str | Path) -> sqlite3.Connection:
    if str(db_path) != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)  # create the app home if new
    conn = sqlite3.connect(str(db_path))
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    _migrate(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    for version, script in MIGRATIONS:
        if current < version:
            conn.executescript(script)
            conn.execute(f"PRAGMA user_version = {version}")
            conn.commit()
    # guard: never mix vectors from different models in one index
    fp = E.model_fingerprint()
    row = conn.execute("SELECT value FROM meta WHERE key='model_fingerprint'").fetchone()
    if row is not None and row[0] != fp:
        n = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        if n > 0:
            raise RuntimeError(
                f"index was built with model {row[0]!r} but current config is {fp!r}; "
                f"use a different --db (e.g. for the bake-off) or re-index — mixing "
                f"vectors from different models is never valid"
            )
    conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('model_fingerprint',?)", (fp,))
    conn.execute(
        "INSERT OR REPLACE INTO meta(key,value) VALUES('schema_version',?)",
        (str(SCHEMA_VERSION),),
    )
    conn.commit()


# ---- file watermark ----


def file_unchanged(conn, path: str, size: int, mtime: float, inode: int) -> bool:
    row = conn.execute("SELECT size, mtime, inode FROM files WHERE path=?", (path,)).fetchone()
    return row is not None and row[0] == size and row[1] == mtime and row[2] == inode


def record_file(conn, path: str, size: int, mtime: float, inode: int, chunk_count: int) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO files(path,size,mtime,inode,chunk_count,last_indexed)
           VALUES(?,?,?,?,?,?)""",
        (path, size, mtime, inode, chunk_count, _now()),
    )


def prune_deleted(conn) -> dict:
    """Prune index rows for session files that no longer exist on disk.

    The `files` table is the authoritative registry — exactly one row per ingested file
    (PRIMARY KEY path, always written by record_file), so every indexed path is listed here,
    including empty sessions that produced no chunks. Any row whose path is gone is an orphan.
    Deleting its chunks cascades to fts_word/fts_tri/vec_chunks through the chunks_ad trigger
    (the same mechanism upsert_chunk uses), so no manual lexical/dense cleanup is needed.

    Precision-safe + deterministic: it only ever removes rows for paths that are provably
    absent from disk; given a fixed DB and filesystem the result is identical every run, and a
    second run is a no-op (idempotent). Returns the counts removed.
    """
    gone = [row[0] for row in conn.execute("SELECT path FROM files") if not Path(row[0]).exists()]
    chunks_removed = 0
    for path in gone:
        chunks_removed += conn.execute(
            "DELETE FROM chunks WHERE source_path=?", (path,)
        ).rowcount
        conn.execute("DELETE FROM files WHERE path=?", (path,))
    if gone:
        conn.commit()
    return {"files_removed": len(gone), "chunks_removed": chunks_removed}


# ---- embed cache (content-addressed by model fingerprint) ----


def get_cached_vec(conn, content_hash: str) -> bytes | None:
    row = conn.execute(
        "SELECT embedding FROM embed_cache WHERE model_fp=? AND content_hash=?",
        (E.model_fingerprint(), content_hash),
    ).fetchone()
    return row[0] if row else None


def set_cached_vec(conn, content_hash: str, blob: bytes) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO embed_cache(model_fp,content_hash,dim,embedding,created_at)
           VALUES(?,?,?,?,?)""",
        (E.model_fingerprint(), content_hash, E.DIM, blob, _now()),
    )


# ---- chunk upsert (DELETE + INSERT; triggers maintain the lexical/dense lanes) ----


def existing_hash(conn, session_id: str, round_index: int, sub_index: int):
    return conn.execute(
        "SELECT id, content_hash FROM chunks WHERE session_id=? AND round_index=? AND sub_index=?",
        (session_id, round_index, sub_index),
    ).fetchone()


def upsert_chunk(conn, chunk, vec_blob: bytes) -> None:
    prior = existing_hash(conn, chunk.session_id, chunk.round_index, chunk.sub_index)
    if prior is not None:
        conn.execute("DELETE FROM chunks WHERE id=?", (prior[0],))  # triggers clean fts+vec
    cur = conn.execute(
        """INSERT INTO chunks(session_id,project,round_index,sub_index,content_hash,title,
             embed_text,lexical_text,user_prompt,first_ts,last_ts,git_branch,cwd,
             is_sidechain,source_path,parent_session_id)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            chunk.session_id,
            chunk.project,
            chunk.round_index,
            chunk.sub_index,
            chunk.content_hash,
            chunk.title,
            chunk.embed_text,
            chunk.lexical_text,
            chunk.user_prompt,
            chunk.first_ts,
            chunk.last_ts,
            chunk.git_branch,
            chunk.cwd,
            int(chunk.is_sidechain),
            chunk.source_path,
            chunk.parent_session_id,
        ),
    )
    conn.execute("INSERT INTO vec_chunks(rowid, embedding) VALUES(?,?)", (cur.lastrowid, vec_blob))
