"""Round -> embeddable Chunk(s).

Applies the two embedding learnings the user flagged:
1. Structural `title:` context header (project · branch · date) on every document.
2. Oversized-round splitting at ~1,024 tokens (~4,096 chars), the EmbeddingGemma sliding-
   window ceiling, splitting on line boundaries and repeating the user-prompt header onto
   continuation sub-chunks so each stays self-contained.

The content hash is over the EXACT doc input sent to the embedder (title + text), so the
embed-cache invalidates correctly if the header or body changes.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from ..config import settings
from . import embed as E
from .parse import Round

# Provenance: bump when the chunking contract changes (round→chunk mapping, split threshold,
# the `title:` header, or what lands in embed_text vs lexical_text). Recorded per-index in
# `meta` so a later change is detectable and can prompt a re-ingest (§27). NOTE: this does
# not gate the embed-cache — that is handled precisely by each chunk's content_hash over the
# exact doc_input, so identical text is still reused across chunker versions.
CHUNKER_VERSION = "1"


@dataclass
class Chunk:
    session_id: str
    project: str
    round_index: int
    sub_index: int
    title: str
    embed_text: str  # the body (post-split); goes inside title|text
    lexical_text: str  # word + trigram lanes (includes raw tool results)
    doc_input: str  # exact string embedded: "title: … | text: …"
    content_hash: str  # sha256(doc_input)
    user_prompt: str
    first_ts: str | None
    last_ts: str | None
    git_branch: str | None
    cwd: str | None
    is_sidechain: bool
    source_path: str
    parent_session_id: str | None = None


def _title(r: Round) -> str:
    project = os.path.basename(r.cwd) if r.cwd else "?"
    date = (r.first_ts or "")[:10]
    branch = r.git_branch or "?"
    return f"{project} · {branch} · {date}"


def _split(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    out: list[str] = []
    cur = ""
    for line in text.split("\n"):
        if cur and len(cur) + len(line) + 1 > max_chars:
            out.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        out.append(cur)
    return out or [""]


def round_to_chunks(r: Round, source_path: str) -> list[Chunk]:
    title = _title(r)
    body = r.embed_text()
    header = r.user_prompt.strip()[:120]
    parts = _split(body, settings.max_embed_chars)
    chunks: list[Chunk] = []
    for i, part in enumerate(parts):
        et = part if i == 0 else f"{header}\n{part}"  # self-contained continuations
        di = E.doc_input(title, et)
        h = hashlib.sha256(di.encode("utf-8")).hexdigest()
        # tool results (lexical-only lane) attach to the first sub-chunk
        lex = r.lexical_text() if i == 0 else et
        chunks.append(
            Chunk(
                session_id=r.session_id,
                project=os.path.basename(r.cwd) if r.cwd else "?",
                round_index=r.round_index,
                sub_index=i,
                title=title,
                embed_text=et,
                lexical_text=lex,
                doc_input=di,
                content_hash=h,
                user_prompt=r.user_prompt,
                first_ts=r.first_ts,
                last_ts=r.last_ts,
                git_branch=r.git_branch,
                cwd=r.cwd,
                is_sidechain=r.is_sidechain,
                source_path=source_path,
                parent_session_id=r.parent_session_id,
            )
        )
    return chunks
