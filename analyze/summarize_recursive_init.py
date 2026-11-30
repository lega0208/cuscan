#!/usr/bin/env python3
"""Summarize recursive-initialization stages, memory reclaims, and optimization time per run.

Reads a Chrome trace written by the profile harness. A span belongs to an `initialization` run
only when it lies fully inside that run. A `umap::memory_admission` instant event belongs to a run
when its timestamp lies inside the run (closed interval). Optimization time is the single
`optimization` span of the `fit` that encloses the run. A reclaim figure is `n/a` when no
memory-admission event falls inside the run, which is the case for HEAD traces.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

MEMORY_TARGET = "umap::memory_admission"
ENTRY_STAGE = "recursive entry"
PROLONGATION = "recursive_prolongation"
LAYOUT_MARKS = ("recursive_base", "recursive_procrustes", PROLONGATION)
UPLOAD_COMPLETION = "modern_source_upload_completion"
_NONNEGATIVE_INT = re.compile(r"[0-9]+")


class TraceError(ValueError):
    """Raised when a trace cannot be read or violates the recursive-init event contract."""


@dataclass(frozen=True)
class Span:
    name: str
    start: float
    end: float
    args: dict[str, Any]

    @property
    def duration(self) -> float:
        return self.end - self.start

    def contains(self, other: Span) -> bool:
        return self.start <= other.start and other.end <= self.end


@dataclass(frozen=True)
class MemoryEvent:
    ts: float
    stage: str
    lazy_reclaims: int
    ok: bool


@dataclass(frozen=True)
class LayoutWindow:
    rows: str | None
    epochs: int
    setup: float
    epoch_seconds: float
    tail: float
    total: float


@dataclass(frozen=True)
class RunSummary:
    index: int
    init_seconds: float
    pre_anchor_gap: float | None
    stage_seconds: dict[str, float]
    layouts: tuple[LayoutWindow, ...]
    post_procrustes_tail: float | None
    optimization_seconds: float | None
    lazy_reclaims: int | None
    entry_cleanups: int | None

    @property
    def layout_total(self) -> float:
        return sum(layout.total for layout in self.layouts)


def load_trace_events(path: str | Path) -> list[dict[str, Any]]:
    try:
        with Path(path).open(encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise TraceError(f"cannot read trace {path}: {exc}") from exc
    if isinstance(value, dict):
        value = value.get("traceEvents")
    if not isinstance(value, list) or not all(isinstance(event, dict) for event in value):
        raise TraceError(f"trace {path} must be a Chrome trace event array")
    return value


def pair_spans(events: list[dict[str, Any]]) -> list[Span]:
    """Pair B/E events per (pid, tid, name) in file order. Every span must close."""
    open_spans: dict[tuple[str, str, str], list[tuple[float, dict[str, Any]]]] = defaultdict(list)
    spans: list[Span] = []
    for event in events:
        phase = event.get("ph")
        if phase not in ("B", "E"):
            continue
        name = _name(event.get("name"))
        key = (str(event.get("pid")), str(event.get("tid")), name)
        ts = _seconds(event.get("ts"), f"span {name} timestamp")
        if phase == "B":
            open_spans[key].append((ts, _args(event.get("args"), f"span {name}")))
            continue
        if not open_spans[key]:
            raise TraceError(f"span {name} ends at {ts:.6f}s without a begin event")
        start, args = open_spans[key].pop()
        if ts < start:
            raise TraceError(f"span {name} ends before it begins at {start:.6f}s")
        spans.append(Span(name, start, ts, args))
    for (_, _, name), stack in open_spans.items():
        if stack:
            raise TraceError(f"span {name} is never closed")
    spans.sort(key=lambda span: (span.start, span.end, span.name))
    return spans


def memory_events(events: list[dict[str, Any]]) -> list[MemoryEvent]:
    found: list[MemoryEvent] = []
    for event in events:
        if event.get("cat") != MEMORY_TARGET or event.get("ph") not in ("i", "I"):
            continue
        ts = _seconds(event.get("ts"), "memory event timestamp")
        where = f"memory event at {ts:.6f}s"
        args = _args(event.get("args"), where)
        found.append(
            MemoryEvent(
                ts=ts,
                stage=_stage(args.get("stage"), where),
                lazy_reclaims=_count(args.get("lazy_reclaims"), f"{where} lazy_reclaims"),
                ok=_flag(args.get("ok"), f"{where} ok"),
            )
        )
    return found


def summarize_events(events: list[dict[str, Any]]) -> list[RunSummary]:
    spans = pair_spans(events)
    memory = memory_events(events)
    runs = [span for span in spans if span.name == "initialization"]
    if not runs:
        raise TraceError("trace has no initialization span")
    fits = [span for span in spans if span.name == "fit"]
    optimizations = [span for span in spans if span.name == "optimization"]
    return [
        _summarize_run(index, run, spans, memory, fits, optimizations)
        for index, run in enumerate(runs)
    ]


def _summarize_run(
    index: int,
    run: Span,
    spans: list[Span],
    memory: list[MemoryEvent],
    fits: list[Span],
    optimizations: list[Span],
) -> RunSummary:
    inner = [span for span in spans if span.name != "initialization" and run.contains(span)]
    recursive = [span for span in inner if span.name.startswith("recursive")]
    stage_seconds: dict[str, float] = defaultdict(float)
    for span in recursive:
        stage_seconds[span.name] += span.duration
    uploads = [span for span in inner if span.name == UPLOAD_COMPLETION]
    run_events = [event for event in memory if run.start <= event.ts <= run.end]
    return RunSummary(
        index=index,
        init_seconds=run.duration,
        pre_anchor_gap=recursive[0].start - run.start if recursive else None,
        stage_seconds=dict(sorted(stage_seconds.items(), key=lambda item: -item[1])),
        layouts=_layout_windows(recursive, uploads),
        post_procrustes_tail=(run.end - max(span.end for span in recursive) if recursive else None),
        optimization_seconds=_optimization_seconds(run, fits, optimizations),
        lazy_reclaims=sum(event.lazy_reclaims for event in run_events) if run_events else None,
        entry_cleanups=(
            sum(1 for event in run_events if event.stage == ENTRY_STAGE) if run_events else None
        ),
    )


def _layout_windows(recursive: list[Span], uploads: list[Span]) -> tuple[LayoutWindow, ...]:
    """Windows run from a layout mark to the next prolongation; uploads must lie fully inside."""
    marks = [span for span in recursive if span.name in LAYOUT_MARKS]
    windows: list[LayoutWindow] = []
    for before, after in pairwise(marks):
        if after.name != PROLONGATION or before.name == PROLONGATION:
            continue
        window = [up for up in uploads if before.end <= up.start and up.end <= after.start]
        if not window:
            continue
        last_end = max(up.end for up in window)
        windows.append(
            LayoutWindow(
                rows=_text(after.args.get("rows")),
                epochs=len(window),
                setup=window[0].start - before.end,
                epoch_seconds=last_end - window[0].start,
                tail=after.start - last_end,
                total=after.start - before.end,
            )
        )
    return tuple(windows)


def _optimization_seconds(run: Span, fits: list[Span], optimizations: list[Span]) -> float | None:
    owners = [fit for fit in fits if fit.contains(run)]
    if not owners:
        return None
    if len(owners) > 1:
        raise TraceError(f"initialization at {run.start:.6f}s lies inside {len(owners)} fits")
    owned = [span for span in optimizations if owners[0].contains(span)]
    if not owned:
        return None
    if len(owned) > 1:
        raise TraceError(f"fit at {owners[0].start:.6f}s contains {len(owned)} optimization spans")
    return owned[0].duration


def render(runs: list[RunSummary]) -> str:
    lines: list[str] = []
    for run in runs:
        lines.append(f"run {run.index}: init {run.init_seconds:.2f}s")
        lines.append(f"  pre-anchor gap {_seconds_text(run.pre_anchor_gap)}")
        for name, seconds in run.stage_seconds.items():
            lines.append(f"  {name:28s} {seconds:6.2f}")
        for layout in run.layouts:
            lines.append(
                f"  layout rows={layout.rows}->coarse epochs={layout.epochs:3d} "
                f"setup={layout.setup:.2f} epochs={layout.epoch_seconds:.2f} "
                f"tail={layout.tail:.2f} total={layout.total:.2f}"
            )
        lines.append(
            f"  layout total {run.layout_total:.2f}; "
            f"post-procrustes tail {_seconds_text(run.post_procrustes_tail)}"
        )
        lines.append(f"  optimization {_seconds_text(run.optimization_seconds)}")
        lines.append(f"  lazy reclaims {_count_text(run.lazy_reclaims)}")
        lines.append(f"  recursive entry cleanups {_count_text(run.entry_cleanups)}")
    return "\n".join(lines)


def summarize_path(path: str | Path) -> str:
    return render(summarize_events(load_trace_events(path)))


def _name(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise TraceError("span event must have a nonempty name")
    return value


def _seconds(value: Any, where: str) -> float:
    """Chrome trace timestamps are microseconds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TraceError(f"{where} must be a number")
    if not math.isfinite(value):
        raise TraceError(f"{where} must be finite")
    return float(value) / 1e6


def _args(value: Any, where: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TraceError(f"{where} args must be a JSON object")
    return value


def _stage(value: Any, where: str) -> str:
    """The profile harness records string fields Debug-formatted, so stages arrive quoted."""
    if not isinstance(value, str) or not value:
        raise TraceError(f"{where} stage must be a nonempty string")
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def _count(value: Any, where: str) -> int:
    if isinstance(value, str) and _NONNEGATIVE_INT.fullmatch(value):
        return int(value)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    raise TraceError(f"{where} must be a nonnegative integer")


def _flag(value: Any, where: str) -> bool:
    if isinstance(value, bool):
        return value
    if value in ("true", "false"):
        return value == "true"
    raise TraceError(f"{where} must be a boolean")


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def _seconds_text(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}s"


def _count_text(value: int | None) -> str:
    return "n/a" if value is None else str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="Chrome trace JSON written by the profile harness")
    args = parser.parse_args(argv)
    try:
        print(summarize_path(args.trace))
    except TraceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
