"""`session-recall doctor` — read-only health/preflight checks (§27).

Turns the confusing cold-install failure modes (ollama not running, model not pulled, a
Python whose sqlite can't load extensions, a stale index) into one actionable report.
Every check is defensive: it reports, it never raises. Modeled on `cass doctor` /
`haiku-rag doctor`.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ..config import settings
from . import embed as E
from . import store as S
from .chunk import CHUNKER_VERSION
from .parse import PARSER_VERSION

_MAC_SQLITE_HINT = (
    "this Python's sqlite3 can't load extensions (common with macOS system Python); "
    "install Homebrew Python + `brew install sqlite` and reinstall into that interpreter"
)


def _check(name: str, status: str, detail: str, hint: str = "") -> dict:
    return {"name": name, "status": status, "detail": detail, "hint": hint}


def _check_ollama() -> dict:
    ok, detail = E.ollama_reachable()
    if ok:
        return _check("ollama", "ok", f"reachable at {settings.ollama_url} (v{detail})")
    return _check(
        "ollama", "fail", f"unreachable at {settings.ollama_url} ({detail})",
        "start it with `ollama serve`",
    )


def _check_model() -> dict:
    models = E.list_models()
    if models is None:
        return _check("embed model", "warn", "can't check — ollama unreachable", "")
    want = settings.embed_model
    digest = E.model_digest()
    if digest:
        return _check("embed model", "ok", f"{want} present (digest {digest[:19]}…)")
    have = ", ".join(m.get("name", "?") for m in models) or "none"
    return _check(
        "embed model", "fail", f"{want} not pulled (have: {have})",
        f"run `ollama pull {want}`",
    )


def _check_sqlite_vec() -> dict:
    try:
        c = sqlite3.connect(":memory:")
    except Exception as e:
        return _check("sqlite-vec", "fail", f"cannot open sqlite: {e}", "")
    if not hasattr(c, "enable_load_extension"):
        return _check(
            "sqlite-vec", "fail", "sqlite3 built without extension support", _MAC_SQLITE_HINT
        )
    try:
        import sqlite_vec

        c.enable_load_extension(True)
        sqlite_vec.load(c)
        ver = c.execute("SELECT vec_version()").fetchone()[0]
        return _check("sqlite-vec", "ok", f"loads cleanly (vec {ver})")
    except Exception as e:
        return _check("sqlite-vec", "fail", f"failed to load: {e}", _MAC_SQLITE_HINT)
    finally:
        c.close()


def _check_index(db_path: Path) -> list[dict]:
    if not Path(db_path).exists():
        return [
            _check("index", "warn", f"no index yet at {db_path}", "run `session-recall ingest`")
        ]
    try:
        conn = S.connect(db_path)
    except Exception as e:
        return [_check("index", "fail", str(e), "re-index, or point --db elsewhere")]

    out: list[dict] = []
    qc = conn.execute("PRAGMA quick_check").fetchone()[0]
    out.append(
        _check("db integrity", "ok" if qc == "ok" else "fail", qc,
               "" if qc == "ok" else "restore from backup or re-ingest")
    )
    nchunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    nsess = conn.execute("SELECT count(DISTINCT session_id) FROM chunks").fetchone()[0]
    out.append(_check("index size", "ok", f"{nchunks} chunks · {nsess} sessions"))

    # provenance drift (what built the index vs current pipeline/model)
    live_digest = E.model_digest()
    for key, cur in [
        ("model_fingerprint", E.model_fingerprint()),
        ("chunker_version", CHUNKER_VERSION),
        ("parser_version", PARSER_VERSION),
        ("embed_model_digest", live_digest),
    ]:
        stored = S.get_meta(conn, key)
        if cur is None:
            continue  # live digest unknown (ollama down) — skip the comparison
        if stored is None:
            out.append(_check(f"provenance:{key}", "warn", f"not recorded (current {cur[:24]})",
                              "re-ingest to stamp provenance"))
        elif stored == cur:
            out.append(_check(f"provenance:{key}", "ok", cur if len(cur) < 40 else cur[:37] + "…"))
        else:
            out.append(_check(f"provenance:{key}", "warn", f"index {stored[:24]} ≠ now {cur[:24]}",
                              "re-ingest to refresh"))

    from .ingest import scan_status

    st = scan_status(conn)
    pend = st["pending"]
    fresh_detail = (
        "up to date" if st["fresh"]
        else f"{pend} pending ({st['new']} new, {st['changed']} changed)"
    )
    out.append(
        _check("freshness", "ok" if st["fresh"] else "warn", fresh_detail,
               "" if st["fresh"] else "run `session-recall ingest`")
    )
    return out


def run_doctor(db_path: Path) -> dict:
    checks = [_check_ollama(), _check_model(), _check_sqlite_vec(), *_check_index(db_path)]
    worst = "ok"
    for c in checks:
        if c["status"] == "fail":
            worst = "fail"
            break
        if c["status"] == "warn":
            worst = "warn"
    return {"overall": worst, "checks": checks}
