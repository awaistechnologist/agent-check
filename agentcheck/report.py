"""Terminal rendering. Plain ANSI, no dependencies, respects NO_COLOR."""

import os
import sys
import textwrap

from .diagnose import FIXES, NOT_READY, READY, VERDICT_LABEL

_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


def green(t): return _c("32", t)
def red(t): return _c("31", t)
def yellow(t): return _c("33", t)
def bold(t): return _c("1", t)
def dim(t): return _c("2", t)


STATUS_ICON = {
    "pass": green("✓"),
    "flaky": yellow("~"),
    "fail": red("✗"),
    "skipped": dim("–"),
}

VERDICT_STYLE = {
    READY: lambda t: green(bold(t)),
    FIXES: lambda t: yellow(bold(t)),
    NOT_READY: lambda t: red(bold(t)),
}

VERDICT_ICON = {READY: "✅", FIXES: "⚠️ ", NOT_READY: "❌"}


def header(rt, n_models: int, version: str):
    print(bold(f"agentcheck v{version}"))
    print(dim(f"endpoint {rt.endpoint} · {rt.label} · {n_models} model(s)\n"))


def model_header(meta):
    line = bold(meta.name)
    if meta.summary:
        line += dim(f"  ({meta.summary})")
    print(line)


def check_line(result):
    icon = STATUS_ICON[result.status]
    counts = f"{result.passes}/{result.total}" if result.trials else "skipped"
    line = f"  {icon} {result.label:<32} {counts:>5}"
    if result.status in ("fail", "flaky") and result.failure_note:
        line += dim(f"   {result.failure_note[:70]}")
    print(line)


def verdict_block(verdict: str, score: int, profile: str, fixes: list, notes: list):
    style = VERDICT_STYLE[verdict]
    print(f"\n  → {VERDICT_ICON[verdict]} {style(VERDICT_LABEL[verdict])} · {bold(f'{score}/100')}")
    if profile:
        print(dim(f"     {profile}"))
    for fix in fixes:
        print(_wrap(fix, marker="•"))
    for note in notes:
        print(dim(_wrap(note, marker="ℹ")))
    print()


def _wrap(text: str, marker: str) -> str:
    return textwrap.fill(
        text, width=96, initial_indent=f"     {marker} ", subsequent_indent="       "
    )


def summary(rows: list):
    """rows: [(model_name, verdict, score)], best first."""
    if len(rows) < 2:
        return
    print(bold("Summary"))
    for name, verdict, score in sorted(rows, key=lambda r: -r[2]):
        style = VERDICT_STYLE[verdict]
        label = style(f"{VERDICT_LABEL[verdict]:<17}")
        print(f"  {VERDICT_ICON[verdict]} {score:>3}/100  {label} {name}")
    print()
