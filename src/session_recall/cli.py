"""session-recall CLI (Typer + Rich)."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from . import log as _log
from .config import settings

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
    help="Local hybrid (semantic + lexical) search over Claude Code session transcripts. "
    "Run `session-recall guide` for a holistic overview.",
)
console = Console()

GUIDE = """[bold]session-recall[/] — local, private hybrid search over your Claude Code sessions.

[bold cyan]What it does[/]
  Finds a past session by MEANING or EXACT identifier (UUID, ClassName, path, PR#) across
  ~/.claude/projects. Fully local (ollama embeddings — nothing leaves the box).
  Hybrid: dense vectors + BM25 word + trigram substring, fused via RRF, exact matches pinned.

[bold cyan]The levels[/]
  index / match : round-chunk  (one user prompt + its assistant & tool reply, split if long)
  output        : session   (global search)   or   round   (scoped --session search)
  read          : rounds, via `show`

[bold cyan]The scope spectrum[/]  (one repeatable --session option)
  global              session-recall search "..."                  -> which SESSION
  one / a collection  session-recall search "..." -s ID [-s ID2]   -> which EXCHANGE (rounds)

[bold cyan]Typical workflow[/]  find -> read -> reason
  1  session-recall search "a vague memory of the thing" --json
  2  session-recall show <session> --round N          # read the matched exchange
  3  reason over it  (or drill in: session-recall search "subtopic" -s <session>)

[bold cyan]Commands[/]
  search   hybrid search — global, or round-level when scoped with --session
  show     read a session's clean rounds (--round N / --rounds N-M)
  status   how stale the index is vs Claude Code (the cursor)
  doctor   preflight: ollama, model, sqlite-vec, index integrity + freshness
  ingest   (re)index — incremental, only new/changed sessions
  eval     retrieval quality on the golden query set
  check    invariant + operational suites (properties that must always hold)
  guide    this overview

[bold cyan]Config[/]  (sane defaults; override via env SESSION_RECALL_* or a config.toml)
  embed_model, projects_dir, db_path, and per-call -k / --since / --project / --json.
  Data lives in ~/.session-recall/ (index.db + config.toml); relocate with SESSION_RECALL_HOME.

Run any command with --help for its full options.
"""


def _clean_errors(fn):
    """Render setup errors (ollama down, model not pulled, index fingerprint mismatch) as a
    one-line message + nonzero exit, instead of a traceback."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except RuntimeError as e:
            console.print(f"[red]error:[/] {e}")
            raise typer.Exit(1) from None

    return wrapper


def _print_context(results: list[dict], n: int) -> None:
    """Render the ±n neighbour-round context attached to each hit (human mode)."""
    if not n:
        return
    console.print(f"\n[dim]context (±{n} rounds):[/]")
    for i, r in enumerate(results, start=1):
        for cx in r.get("context", []):
            console.print(f"  {i}. r{cx['round_index']}: {cx['text'][:120]}")


@app.command()
def version() -> None:
    """Print the session-recall version."""
    from importlib.metadata import version as _pkg_version

    console.print(f"session-recall {_pkg_version('session-recall')}")


@app.command()
def guide() -> None:
    """Holistic overview — what it is, the levels, the workflow, config, examples."""
    console.print(GUIDE)


@app.command()
@_clean_errors
def ingest(
    files: Annotated[
        list[Path] | None, typer.Argument(help="Specific .jsonl files (default: whole corpus).")
    ] = None,
    db: Annotated[Path, typer.Option(help="Index DB path.")] = settings.db_path,
    batch_size: Annotated[
        int, typer.Option(help="Embedding batch size.")
    ] = settings.embed_batch_size,
    log_level: Annotated[str, typer.Option(help="Log level.")] = "INFO",
) -> None:
    """Index sessions incrementally (new/changed only)."""
    _log.configure(level=log_level)
    from .ingest import run_ingest

    stats = run_ingest(db, files or None, batch_size=batch_size)
    for w in stats.get("provenance_warnings", []):
        console.print(f"[yellow]provenance:[/] {w}")
    pruned = ""
    if stats.get("files_removed") or stats.get("chunks_removed"):
        pruned = (
            f", pruned {stats['files_removed']} deleted session(s)/"
            f"{stats['chunks_removed']} chunks"
        )
    console.print(
        f"[bold green]done[/] — {stats['total_chunks']} chunks "
        f"(indexed {stats['files_indexed']}, skipped {stats['files_skipped']}, "
        f"embedded {stats['embedded']}, cache-hits {stats['cache_hits']}{pruned})"
    )


@app.command()
@_clean_errors
def search(
    query: Annotated[str, typer.Argument(help="What you're looking for.")],
    db: Annotated[Path, typer.Option(help="Index DB path.")] = settings.db_path,
    k: Annotated[int, typer.Option("-k", help="Number of results to return.")] = 10,
    session: Annotated[
        list[str] | None,
        typer.Option(
            "--session",
            "-s",
            help="Scope to these session ids/prefixes (repeatable). Omit = global.",
        ),
    ] = None,
    since: Annotated[
        str | None, typer.Option(help="Only sessions on/after this date (YYYY-MM-DD).")
    ] = None,
    project: Annotated[
        str | None, typer.Option(help="Restrict to projects matching this substring.")
    ] = None,
    context: Annotated[
        int,
        typer.Option(
            "--context",
            "-C",
            help="Attach ±N neighbour rounds to each hit (context only; no ranking change).",
        ),
    ] = 0,
    fuzzy: Annotated[
        bool,
        typer.Option(
            "--fuzzy",
            help="Add a typo-tolerant fuzzy lane (opt-in; recovers mistyped identifiers, "
            "de-ranked so exact hits still win). Off by default.",
        ),
    ] = False,
    exclude: Annotated[
        list[str] | None,
        typer.Option(
            "--exclude",
            "-x",
            help="Exclude sessions matching these id/prefixes (repeatable). "
            "Useful to hide the current session or noise sessions from results.",
        ),
    ] = None,
    json_out: Annotated[
        bool, typer.Option("--json", help="Emit JSON (for scripts / skill / MCP).")
    ] = False,
) -> None:
    """Hybrid search. Global by default (returns which SESSION); pass --session (repeatable)
    to scope to a set and get round-level results (which EXCHANGE in those sessions)."""
    import json as _json

    from . import store as S
    from .search import attach_context, resolve_sessions, route, search_scoped
    from .search import search as do_search

    conn = S.connect(db)
    is_code, pins = route(query)
    route_label = "CODE/ID" if is_code else "NL"

    # Uniform, self-complete response envelope (same keys every time). Resolution outcome
    # is carried IN the response (requested/resolved/unresolved), not a side-channel warning;
    # an empty match is a valid empty result (exit 0), never an error.
    envelope: dict = {
        "query": query,
        "route": "code" if is_code else "nl",
        "pins": pins,
        "mode": "scoped" if session else "global",
        "granularity": "round" if session else "session",
        "fuzzy": fuzzy,
        "requested": session,  # the --session prefixes, or None for global
        "excluded": exclude or [],
        "resolved": None,
        "unresolved": [],
        "results": [],
    }
    ids: list[str] = []
    missing: list[str] = []
    if session:
        ids, missing = resolve_sessions(conn, session)
        envelope["resolved"] = [i[:8] for i in ids]
        envelope["unresolved"] = missing
        envelope["results"] = search_scoped(conn, query, ids, k=k) if ids else []
    else:
        envelope["results"] = do_search(
            conn, query, k=k, since=since, project=project, fuzzy=fuzzy,
            exclude=exclude or None,
        )

    if context:
        attach_context(conn, envelope["results"], context)

    if json_out:
        typer.echo(_json.dumps(envelope, indent=2))
        return

    # --- human render ---
    results = envelope["results"]
    if session:
        if missing:
            console.print(f"[yellow]unresolved (skipped):[/] {missing}")
        console.print(
            f"[dim]query[/] {query!r}  [dim]scope[/] {len(ids)} session(s)  "
            f"[dim]route[/] {route_label}" + (f"  [dim]pins[/] {pins}" if pins else "")
        )
        if not results:
            console.print("[yellow]no matching exchanges in scope[/]")
            return
        table = Table(show_lines=False, pad_edge=False, expand=True)
        table.add_column("#", justify="right", style="cyan", no_wrap=True)
        table.add_column("score", justify="right", no_wrap=True)
        table.add_column("session · round · date", no_wrap=True)
        table.add_column("exchange", overflow="fold")
        for i, r in enumerate(results, start=1):
            table.add_row(
                str(i),
                f"{r['score']:.4f}",
                f"{r['session_id'][:8]} · r{r['round_index']} · {(r['first_ts'] or '')[:10]}",
                r["text"],
            )
        console.print(table)
        console.print("\n[dim]read:[/]")
        for i, r in enumerate(results, start=1):
            console.print(f"  {i}. {r['show']}")
        _print_context(results, context)
        return

    console.print(
        f"[dim]query[/] {query!r}  [dim]route[/] {route_label}"
        + (f"  [dim]pins[/] {pins}" if pins else "")
    )
    if not results:
        console.print("[yellow]no matches[/]")
        return
    table = Table(show_lines=False, pad_edge=False, expand=True)
    table.add_column("#", justify="right", style="cyan", no_wrap=True)
    table.add_column("score", justify="right", no_wrap=True)
    table.add_column("project · round/of · date", no_wrap=True)
    table.add_column("prompt", overflow="fold")
    for i, r in enumerate(results, start=1):
        rounds = r.get("session_rounds") or "?"
        dup = r.get("also_in") or []
        marks = ""
        if r.get("is_sidechain"):
            marks += "  [dim](subagent)[/]"
        if r.get("fuzzy"):
            marks += "  [dim](fuzzy)[/]"
        if dup:
            marks += f"  [dim](+{len(dup)} forked copy/ies)[/]"
        table.add_row(
            str(i),
            f"{r['score']:.4f}",
            f"{r['project']} · r{r['round_index']}/{rounds} · {(r['first_ts'] or '')[:10]}",
            r["prompt"] + marks,
        )
    console.print(table)
    _print_context(results, context)


@app.command("eval")
@_clean_errors
def eval_cmd(
    sets: Annotated[
        list[Path] | None,
        typer.Option("--set", help="Query TOML(s) to run (repeatable). Default: golden.toml."),
    ] = None,
    corpus: Annotated[
        bool, typer.Option("--corpus", help="Also run every eval/corpus/*.toml.")
    ] = False,
    db: Annotated[Path, typer.Option(help="Index DB path.")] = settings.db_path,
    split: Annotated[
        str, typer.Option(help="Which frozen split: dev (tuning) | test (release gate) | all.")
    ] = "dev",
    misses: Annotated[
        int, typer.Option(help="How many miss rows to print per cohort (0 = none).")
    ] = 8,
) -> None:
    """Retrieval eval: Recall@k / MRR / nDCG / Pool@k + abstention AUROC, with bootstrap CIs.
    Runs the curated golden set by default; add --corpus for the generated suites. Tune on
    --split dev; gate releases on --split test (the frozen lockbox you never tune against)."""
    from . import store as S
    from .evaluate import aggregate, run_eval

    paths = list(sets) if sets else [Path("eval/golden.toml")]
    if corpus:
        paths += sorted(Path("eval/corpus").glob("*.toml"))
    paths = [p for p in paths if p.exists()]
    if not paths:
        raise typer.Exit(1)

    conn = S.connect(db)
    agg = aggregate(run_eval(conn, paths, split=split)["rows"])

    table = Table(title=f"retrieval eval ({len(paths)} set(s) · split={split})", show_lines=False)
    table.add_column("cohort", style="cyan")
    for col in ("n", "R@1", "R@5", "R@10", "R@20", "MRR@10", "nDCG@10", "Pool@50"):
        table.add_column(col, justify="right")
    for name in ["overall", *[c for c in agg if not c.startswith("_") and c != "overall"]]:
        m = agg[name]
        if not m:
            continue
        table.add_row(
            name, str(m["n"]),
            f"{m['recall@1']:.2f}", f"{m['recall@5']:.2f}", f"{m['recall@10']:.2f}",
            f"{m['recall@20']:.2f}", f"{m['mrr@10']:.3f}", f"{m['ndcg@10']:.3f}",
            f"{m['pool_recall@50']:.2f}",
        )
    console.print(table)

    ci = agg.get("_ci", {})
    if ci:
        r1, mrr, p50 = ci["recall@1"], ci["mrr@10"], ci["pool_recall@50"]
        console.print(
            f"[dim]95% CI (family-clustered) — R@1 [{r1[0]:.2f}, {r1[1]:.2f}]  ·  "
            f"MRR@10 [{mrr[0]:.3f}, {mrr[1]:.3f}]  ·  Pool@50 [{p50[0]:.2f}, {p50[1]:.2f}][/]"
        )
    ab = agg["_abstention"]
    if ab["auroc"] is not None:
        verdict = "[green]good[/]" if ab["auroc"] >= 0.90 else "[yellow]weak[/]"
        console.print(
            f"abstention AUROC = {ab['auroc']:.3f} ({verdict}; answerable vs {ab['n_negative']} "
            f"negatives — pos̄ {ab['pos_top_score_mean']:.3f} vs neḡ {ab['neg_top_score_mean']:.3f})"
        )

    if misses:
        shown: dict[str, int] = {}
        printed = False
        for r in agg["_rows"]:
            if r.get("is_negative") or (r["rank"] and r["rank"] <= 5):
                continue
            c = r["cohort"]
            if shown.get(c, 0) >= misses:
                continue
            shown[c] = shown.get(c, 0) + 1
            if not printed:
                console.print("[dim]misses (rank > 5 or not found; capped per cohort):[/]")
                printed = True
            rk = str(r["rank"]) if r["rank"] else "·"
            console.print(f"  [yellow]{rk:>4}[/]  [{c}] {r['text'][:64]}")

    pr = agg["overall"]["pool_recall@50"]
    lo = agg.get("_ci", {}).get("pool_recall@50", (pr, pr))[0]
    gate = "[green]PASS[/]" if lo >= 0.90 else "[red]BELOW GATE[/]"
    console.print(
        f"\nPool Recall@50 = {pr:.2f} (95% CI lower {lo:.2f})  "
        f"(gate: lower-bound ≥ 0.90 → {gate})"
    )
    if split != "test":
        console.print(
            f"[dim]split={split} (tuning view). The release gate is `--split test` — the "
            f"frozen lockbox you never tune against.[/]"
        )


@app.command()
@_clean_errors
def status(
    db: Annotated[Path, typer.Option(help="Index DB path.")] = settings.db_path,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """Show the index 'cursor' vs Claude Code's current sessions (how stale / what's pending)."""
    import json as _json

    from . import store as S
    from .ingest import scan_status

    conn = S.connect(db)
    st = scan_status(conn)

    if json_out:
        typer.echo(_json.dumps(st, indent=2))
        return

    freshness = "[green]up to date[/]" if st["fresh"] else f"[yellow]{st['pending']} pending[/]"
    console.print(
        f"index: [bold]{st['sessions']}[/] sessions · {st['total_chunks']} chunks · "
        f"model {st['model']}\nlast indexed: {st['last_indexed']}\n"
        f"disk: {st['disk_files']} session files · indexed: {st['indexed_files']}\n"
        f"status: {freshness}  "
        f"([green]{st['unchanged']} unchanged[/], [yellow]{st['new']} new[/], "
        f"[yellow]{st['changed']} changed[/], [red]{st['removed']} removed[/])"
    )
    if not st["fresh"]:
        if st["new_sample"]:
            console.print(f"  new: {st['new_sample']}")
        if st["changed_sample"]:
            console.print(f"  changed: {st['changed_sample']}")
        console.print("  → run [bold]session-recall ingest[/] to refresh")


@app.command()
def doctor(
    db: Annotated[Path, typer.Option(help="Index DB path.")] = settings.db_path,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """Preflight health check: ollama, embed model, sqlite-vec, index integrity + freshness."""
    import json as _json

    from .doctor import run_doctor

    report = run_doctor(db)
    if json_out:
        typer.echo(_json.dumps(report, indent=2))
        raise typer.Exit(0 if report["overall"] != "fail" else 1)

    glyph = {"ok": "[green]✓[/]", "warn": "[yellow]⚠[/]", "fail": "[red]✗[/]"}
    for c in report["checks"]:
        line = f"  {glyph[c['status']]} [bold]{c['name']}[/]  {c['detail']}"
        if c["hint"] and c["status"] != "ok":
            line += f"\n      [dim]→ {c['hint']}[/]"
        console.print(line)
    overall = {"ok": "[green]healthy[/]", "warn": "[yellow]usable, with warnings[/]",
               "fail": "[red]needs attention[/]"}[report["overall"]]
    console.print(f"\noverall: {overall}")
    raise typer.Exit(0 if report["overall"] != "fail" else 1)


@app.command()
def check(
    db: Annotated[Path, typer.Option(help="Index DB path.")] = settings.db_path,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """Run the invariant + operational suites (pin/determinism/dedup/subagent/migration/parse)."""
    import json as _json

    from .checks import run_checks

    rep = run_checks(db)
    if json_out:
        typer.echo(_json.dumps(rep, indent=2))
        raise typer.Exit(0 if rep["overall"] == "ok" else 1)
    glyph = {"ok": "[green]✓[/]", "fail": "[red]✗[/]"}
    for c in rep["checks"]:
        console.print(f"  {glyph[c['status']]} [bold]{c['name']}[/]  [dim]{c['detail']}[/]")
    verdict = "[green]all invariants hold[/]" if rep["overall"] == "ok" else "[red]FAILURES[/]"
    console.print(f"\noverall: {verdict}")
    raise typer.Exit(0 if rep["overall"] == "ok" else 1)


@app.command()
@_clean_errors
def show(
    session: Annotated[str, typer.Argument(help="Session id or prefix (e.g. from search).")],
    round: Annotated[int | None, typer.Option("--round", help="Show a single round.")] = None,
    rounds: Annotated[str | None, typer.Option(help="Round range 'N-M'.")] = None,
    db: Annotated[Path, typer.Option(help="Index DB path.")] = settings.db_path,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """Read a found session's clean rounds (the 'read' step: search → show → reason)."""
    import json as _json

    from . import store as S
    from .search import show_session

    conn = S.connect(db)
    rng = None
    if rounds:
        lo, _, hi = rounds.partition("-")
        rng = (int(lo), int(hi))
    sid, items = show_session(conn, session, round=round, rounds=rng)

    if json_out:
        typer.echo(_json.dumps({"session_id": sid, "rounds": items}, indent=2))
        return

    console.print(f"[bold]{sid}[/]  ({len(items)} chunk(s))")
    for it in items:
        ts = (it["first_ts"] or "")[:19]
        console.print(f"\n[cyan]── round {it['round_index']}.{it['sub_index']} · {ts} ──[/]")
        console.print(it["embed_text"])


def main() -> None:
    app()


if __name__ == "__main__":
    main()
