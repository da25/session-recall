"""ollama + EmbeddingGemma 2 embedding client (httpx, batched).

Wires the EmbeddingGemma learnings:
- asymmetric task prefixes: documents use `title: … | text: …`; queries use a task prefix.
- per-query-type prefix: NL/gist queries use `search result`, code/identifier queries use
  `code retrieval` (chosen by the retrieval-side ID router).
- batched `/api/embed` (list input → N vectors) for fast ingest.
The model fingerprint lives in config so the embed-cache invalidates on model/dim/prompt
changes (re-embed is a first-class migration; mixed-model vectors are never allowed).
"""

from __future__ import annotations

import httpx

from ..config import settings

DIM = settings.embed_dim

_QUERY_NL = "task: search result | query: "
_QUERY_CODE = "task: code retrieval | query: "

_client = httpx.Client(base_url=settings.ollama_url, timeout=settings.embed_timeout)


def model_fingerprint() -> str:
    return settings.model_fingerprint()


def ollama_reachable() -> tuple[bool, str]:
    """(ok, detail) — is the ollama daemon answering? Used by `doctor` (never raises)."""
    try:
        resp = _client.get("/api/version", timeout=5.0)
        resp.raise_for_status()
        return True, resp.json().get("version", "ok")
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def list_models() -> list[dict] | None:
    """All models ollama has pulled (name + digest + size), or None if unreachable."""
    try:
        resp = _client.get("/api/tags", timeout=5.0)
        resp.raise_for_status()
        return resp.json().get("models", [])
    except Exception:
        return None


def model_digest() -> str | None:
    """Immutable content digest of the configured embed model as ollama currently has it.
    Lets us detect "weights changed under the same tag" — the one staleness the text-only
    fingerprint can't see (§27). Returns None if ollama is down or the model isn't pulled."""
    models = list_models()
    if models is None:
        return None
    want = settings.embed_model
    for m in models:
        name = m.get("name", "")
        if name == want or name.split(":")[0] == want.split(":")[0]:
            return m.get("digest")
    return None


def doc_input(title: str, text: str) -> str:
    """Document encoding; the structural `title:` header (project · branch · date) is the
    high-ROI zero-LLM contextualization."""
    return f"title: {title} | text: {text}"


def query_input(query: str, *, code: bool = False) -> str:
    return (_QUERY_CODE if code else _QUERY_NL) + query


def embed_many(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    try:
        resp = _client.post("/api/embed", json={"model": settings.embed_model, "input": texts})
        resp.raise_for_status()
    except httpx.ConnectError as e:
        raise RuntimeError(
            f"cannot reach ollama at {settings.ollama_url} — is it running? "
            f"(start it with `ollama serve`)"
        ) from e
    except httpx.HTTPStatusError as e:
        body = e.response.text
        if "not found" in body.lower() or e.response.status_code == 404:
            raise RuntimeError(
                f"embedding model '{settings.embed_model}' is not available in ollama — "
                f"run: `ollama pull {settings.embed_model}`"
            ) from e
        raise RuntimeError(f"ollama embed request failed ({e.response.status_code}): {body}") from e
    vecs = resp.json()["embeddings"]
    # Sanity guard (EmbeddingGemma model-card warning): a float16 build returns NaN / garbage
    # embeddings silently; also catch a dim mismatch after a model swap. Fail loud, not quiet.
    for v in vecs:
        if len(v) != settings.embed_dim:
            raise RuntimeError(
                f"embedding dim {len(v)} != configured embed_dim={settings.embed_dim} — "
                f"model/config mismatch; set SESSION_RECALL_EMBED_DIM to the model's true dim"
            )
        if sum(v) != sum(v):  # NaN propagates through sum
            raise RuntimeError(
                f"'{settings.embed_model}' returned NaN embeddings — EmbeddingGemma must NOT "
                f"run in float16; use a bfloat16/float32 model build"
            )
    return vecs


def embed(text: str) -> list[float]:
    return embed_many([text])[0]
