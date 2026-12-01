"""Parse a Claude Code session .jsonl into round/exchange chunks.

A "round" = one real user prompt + all assistant text / tool activity until the next
real user prompt. Design follows the deep-research findings (docs/RESEARCH-AND-DECISIONS
Part II §9.4):

- Physical line order is authoritative (NOT timestamps).
- `type:"user"` records whose content is only tool_result are NOT prompts — they are tool
  output and belong to the current round's lexical-only lane.
- Assistant fragments sharing one message.id are one logical message; keep in file order.
- `thinking` blocks are dropped from the embedded text.
- `tool_use` becomes a one-line digest (name + key path/arg); raw `tool_result` text is
  kept separately for the lexical lane, never embedded.
- Non-conversation record types and isCompactSummary records are skipped.

Run (verify): uv run python src/session_recall/parse.py <session.jsonl>
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

CONVO_TYPES = {"user", "assistant"}

# Provenance: bump when the parse contract changes (what becomes a round / what text is
# kept vs dropped). Recorded per-index in `meta` so a later change is detectable (§27).
PARSER_VERSION = "1"


@dataclass
class Round:
    session_id: str
    round_index: int
    user_prompt: str = ""
    assistant_text: str = ""
    tool_digests: list[str] = field(default_factory=list)
    tool_results: list[str] = field(default_factory=list)  # lexical-only lane
    first_ts: str | None = None
    last_ts: str | None = None
    cwd: str | None = None
    git_branch: str | None = None
    is_sidechain: bool = False
    start_uuid: str | None = None
    parent_session_id: str | None = None

    def embed_text(self) -> str:
        """The text that goes to the embedder: prompt + assistant text + tool digests.
        Tool RESULTS are deliberately excluded (lexical lane only)."""
        parts = [self.user_prompt.strip()]
        if self.assistant_text.strip():
            parts.append(self.assistant_text.strip())
        if self.tool_digests:
            parts.append("tools: " + " ; ".join(self.tool_digests))
        return "\n".join(p for p in parts if p)

    def lexical_text(self) -> str:
        """Everything, including raw tool results — for the BM25/trigram lanes."""
        return "\n".join([self.embed_text(), *self.tool_results])


def _content_blocks(msg: dict) -> list:
    c = msg.get("content")
    if isinstance(c, str):
        return [{"type": "text", "text": c}]
    if isinstance(c, list):
        return c
    return []


def _is_real_user_prompt(rec: dict) -> tuple[bool, str]:
    """A real prompt is a user record with actual text (string or text blocks),
    not one whose content is solely tool_result."""
    if rec.get("type") != "user":
        return False, ""
    blocks = _content_blocks(rec.get("message", {}))
    texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
    has_tool_result = any(b.get("type") == "tool_result" for b in blocks)
    joined = "\n".join(t for t in texts if t).strip()
    if joined and not (has_tool_result and not joined):
        return True, joined
    return False, ""


def _tool_result_text(rec: dict) -> list[str]:
    out = []
    for b in _content_blocks(rec.get("message", {})):
        if b.get("type") == "tool_result":
            content = b.get("content")
            if isinstance(content, str):
                out.append(content)
            elif isinstance(content, list):
                out.extend(x.get("text", "") for x in content if isinstance(x, dict))
    return [t for t in out if t]


def _digest_tool_use(block: dict) -> str:
    name = block.get("name", "tool")
    inp = block.get("input", {}) or {}
    for key in ("file_path", "path", "command", "pattern", "url", "query"):
        if key in inp:
            val = str(inp[key])
            return f"{name}({key}={val[:120]})"
    return name


def parse_session(path: Path) -> list[Round]:
    session_id = path.stem
    # A subagent transcript (…/<parent-uuid>/subagents/agent-*.jsonl) keeps its OWN session_id
    # (the agent filename — so chunk identity never collides with the parent's rounds), but is
    # attributed to its PARENT session for roll-up. The parent id is each record's sessionId.
    is_subagent = "/subagents/" in str(path)
    parent_sid: str | None = None
    rounds: list[Round] = []
    cur: Round | None = None
    idx = 0

    with path.open(encoding="utf-8") as fh:
        for line in fh:  # physical order is authoritative
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # partial trailing line / corruption — skip
            if is_subagent and parent_sid is None:
                parent_sid = rec.get("sessionId") or rec.get("parentSessionId")
            if rec.get("type") not in CONVO_TYPES:
                continue
            if rec.get("isCompactSummary"):
                continue

            is_prompt, prompt_text = _is_real_user_prompt(rec)
            if is_prompt:
                idx += 1
                cur = Round(
                    session_id=session_id,
                    round_index=idx,
                    user_prompt=prompt_text,
                    first_ts=rec.get("timestamp"),
                    last_ts=rec.get("timestamp"),
                    cwd=rec.get("cwd"),
                    git_branch=rec.get("gitBranch"),
                    # subagent records are always sidechains; identify by PATH (the record
                    # flag is unreliable per research), else honour the record's own flag.
                    is_sidechain=is_subagent or bool(rec.get("isSidechain")),
                    start_uuid=rec.get("uuid"),
                    parent_session_id=parent_sid if is_subagent else None,
                )
                rounds.append(cur)
                continue

            if cur is None:
                continue  # content before the first real prompt — ignore

            if rec.get("timestamp"):
                cur.last_ts = rec["timestamp"]

            if rec.get("type") == "assistant":
                for b in _content_blocks(rec.get("message", {})):
                    bt = b.get("type")
                    if bt == "text":
                        cur.assistant_text += b.get("text", "")
                    elif bt == "tool_use":
                        cur.tool_digests.append(_digest_tool_use(b))
                    # thinking blocks are intentionally dropped
            elif rec.get("type") == "user":
                cur.tool_results.extend(_tool_result_text(rec))

    if is_subagent and parent_sid:  # backfill in case the id first appeared after round 1
        for r in rounds:
            if r.parent_session_id is None:
                r.parent_session_id = parent_sid
    return rounds


def _main(argv: list[str]) -> int:
    if not argv:
        print("usage: parse.py <session.jsonl>", file=sys.stderr)
        return 2
    path = Path(argv[0])
    rounds = parse_session(path)
    print(f"session {path.stem}: {len(rounds)} rounds\n")
    for r in rounds:
        et = r.embed_text()
        print(
            f"[round {r.round_index}] ts={r.first_ts} sidechain={r.is_sidechain} "
            f"tools={len(r.tool_digests)} tool_results={len(r.tool_results)} "
            f"embed_chars={len(et)}"
        )
        print(f"  prompt: {r.user_prompt[:90].replace(chr(10), ' ')!r}")
        if r.tool_digests:
            print(f"  tools:  {r.tool_digests[:4]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
