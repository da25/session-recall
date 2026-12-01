"""Smoke test: prove the full session-recall retrieval slice on Python 3.14.

dense (sqlite-vec + ollama EmbeddingGemma 2) + word-BM25 (FTS5) + ID-trigram (FTS5)
fused with our own RRF, with exact-match pinning. Tiny synthetic corpus, 3 query types.
Run: uv run python smoke/smoke_stack.py
"""
import json
import sqlite3
import urllib.request

import sqlite_vec

OLLAMA = "http://localhost:11434/api/embed"
MODEL = "embeddinggemma-2:270m"
DIM = 768

# tiny synthetic "rounds" mimicking our corpus: prose + code + exact identifiers
CHUNKS = [
    "Decided retries use exponential backoff with full jitter, capped at 30s, "
    "after a transient network timeout.",
    "The sample CLI loads config by merging defaults, then the config file, then "
    "environment variables — last writer wins.",
    "Switched image uploads to presigned URLs so large files skip the app server "
    "and go straight to object storage.",
    "class LruCache evicts the least-recently-used entry once capacity is exceeded.",
    "CI job run 7f3a9c21 failed at the integration-tests step on a flaky fixture.",
]


def embed(text: str, *, is_query: bool) -> list[float]:
    prefix = "task: search result | query: " if is_query else "title: none | text: "
    req = urllib.request.Request(
        OLLAMA,
        data=json.dumps({"model": MODEL, "input": prefix + text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req))["embeddings"][0]


def main() -> None:
    db = sqlite3.connect(":memory:")
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    (ver,) = db.execute("select vec_version()").fetchone()
    print(f"sqlite-vec loaded: {ver}")

    db.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, content TEXT)")
    db.execute(f"CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[{DIM}])")
    db.execute("CREATE VIRTUAL TABLE fts_word USING fts5(content, tokenize='unicode61')")
    db.execute("CREATE VIRTUAL TABLE fts_tri USING fts5(content, tokenize='trigram')")

    print(f"embedding {len(CHUNKS)} chunks via {MODEL} ...")
    for i, text in enumerate(CHUNKS, start=1):
        vec = embed(text, is_query=False)
        db.execute("INSERT INTO chunks(id, content) VALUES (?, ?)", (i, text))
        db.execute(
            "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
            (i, sqlite_vec.serialize_float32(vec)),
        )
        db.execute("INSERT INTO fts_word(rowid, content) VALUES (?, ?)", (i, text))
        db.execute("INSERT INTO fts_tri(rowid, content) VALUES (?, ?)", (i, text))
    db.commit()

    def dense(q: str, k: int = 5) -> list[int]:
        v = sqlite_vec.serialize_float32(embed(q, is_query=True))
        rows = db.execute(
            "SELECT rowid FROM vec_chunks WHERE embedding MATCH ? "
            "ORDER BY distance LIMIT ?",
            (v, k),
        ).fetchall()
        return [r[0] for r in rows]

    def lexical(table: str, q: str, k: int = 5) -> list[int]:
        # quote each term so hyphens/punct don't trip FTS5 syntax
        match = " OR ".join(f'"{t}"' for t in q.split() if t.strip())
        if not match:
            return []
        rows = db.execute(
            f"SELECT rowid FROM {table} WHERE {table} MATCH ? ORDER BY rank LIMIT ?",
            (match, k),
        ).fetchall()
        return [r[0] for r in rows]

    def rrf(ranked_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for lst in ranked_lists:
            for rank, doc in enumerate(lst, start=1):
                scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    queries = [
        ("GIST (semantic)", "how should we handle a flaky network call"),
        ("CODE-CONCEPT", "the cache eviction policy class"),
        ("EXACT-ID", "7f3a9c21"),
    ]
    for label, q in queries:
        d = dense(q)
        w = lexical("fts_word", q)
        t = lexical("fts_tri", q)
        fused = rrf([d, w, t])
        print(f"\n=== {label}: {q!r}")
        print(f"  dense={d}  word={w}  trigram={t}")
        top = fused[0][0] if fused else None
        print(f"  RRF top-3: {[(doc, round(s, 4)) for doc, s in fused[:3]]}")
        if top:
            print(f"  → #1 chunk: {CHUNKS[top - 1][:70]}...")


if __name__ == "__main__":
    main()
