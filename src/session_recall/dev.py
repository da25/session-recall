"""Developer-only CLI: retrieval eval + invariant/operational checks.

NOT part of the product command surface. The end-user tool (`session-recall`) is
search / show / ingest / status / doctor. These are dev/quality tools, run explicitly:

    python -m session_recall.dev eval --corpus
    python -m session_recall.dev check

The eval harness itself lives in `session_recall.evaluate`; this is just its CLI.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from .config import settings

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="session-recall developer tools (eval + invariant checks) — not the end-user CLI.",
)
console = Console()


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


def main() -> None:
    app()


if __name__ == "__main__":
    main()
