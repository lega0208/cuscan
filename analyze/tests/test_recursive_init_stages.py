from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
tools = importlib.import_module("analyze.summarize_recursive_init")
TraceError = tools.TraceError
ENTRY = "recursive entry"
COARSE = "recursive coarse layout"


def _span(name: str, start: float, end: float, *, tid: int = 0, **args: object) -> list[dict]:
    category = "umap_core::recursive_init"
    begin = {
        "name": name,
        "cat": category,
        "ph": "B",
        "pid": 1,
        "tid": tid,
        "ts": start * 1e6,
        "args": {key: str(value) for key, value in args.items()},
    }
    finish = {"name": name, "cat": category, "ph": "E", "pid": 1, "tid": tid, "ts": end * 1e6}
    return [begin, finish]


def _memory(
    ts: float, stage: str, *, lazy: int, ok: bool = True, policy: str = "Lazy", quoted: bool = True
) -> list[dict]:
    shown = f'"{stage}"' if quoted else stage
    return [
        {
            "name": "event crates/cuscan-common/src/memory.rs:1",
            "cat": tools.MEMORY_TARGET,
            "ph": "i",
            "s": "t",
            "pid": 1,
            "tid": 0,
            "ts": ts * 1e6,
            "args": {
                "stage": shown,
                "policy": policy,
                "lazy_reclaims": str(lazy),
                "ok": "true" if ok else "false",
            },
        }
    ]


def _trace(*groups: list[dict]) -> list[dict]:
    events = [event for group in groups for event in group]
    # Chrome traces are time ordered; an end that shares a timestamp with a begin comes first.
    events.sort(key=lambda event: (event["ts"], 0 if event.get("ph") == "E" else 1))
    return events


def _base() -> list[dict]:
    """One fit with one run: init 1..11 (10 s), optimization 12..25 (13 s).

    Layout window: base 2.0..3.0 -> prolongation 4.5..5.0 (rows 1547). Two uploads lie inside
    the window (3.2..3.5, 3.5..4.0). The upload 4.4..4.6 straddles the prolongation start and is
    excluded by full containment.
    """
    return (
        _span("fit", 0, 30)
        + _span("initialization", 1, 11)
        + _span("recursive_anchor", 1.0, 2.0)
        + _span("recursive_base", 2.0, 3.0)
        + _span("modern_source_upload_completion", 3.2, 3.5)
        + _span("modern_source_upload_completion", 3.5, 4.0)
        + _span("modern_source_upload_completion", 4.4, 4.6)
        + _span("recursive_prolongation", 4.5, 5.0, rows=1547, depth=6)
        + _span("recursive_propagation", 5.0, 6.0)
        + _span("optimization", 12, 25)
    )


def _summary(events: list[dict]) -> Any:
    runs = tools.summarize_events(events)
    assert len(runs) == 1
    return runs[0]


def test_head_trace_without_memory_events_reports_na():
    run = _summary(_trace(_base()))

    assert run.lazy_reclaims is None
    assert run.entry_cleanups is None
    rendered = tools.render([run])
    assert "  lazy reclaims n/a" in rendered
    assert "  recursive entry cleanups n/a" in rendered


def test_stage_layout_tail_and_optimization_figures():
    run = _summary(_trace(_base()))

    assert run.init_seconds == pytest.approx(10.0)
    assert run.pre_anchor_gap == pytest.approx(0.0)
    assert run.stage_seconds == pytest.approx(
        {
            "recursive_anchor": 1.0,
            "recursive_base": 1.0,
            "recursive_propagation": 1.0,
            "recursive_prolongation": 0.5,
        }
    )
    assert len(run.layouts) == 1
    layout = run.layouts[0]
    assert layout.rows == "1547"
    assert layout.epochs == 2
    assert layout.setup == pytest.approx(0.2)
    assert layout.epoch_seconds == pytest.approx(0.8)
    assert layout.tail == pytest.approx(0.5)
    assert layout.total == pytest.approx(1.5)
    assert run.layout_total == pytest.approx(1.5)
    assert run.post_procrustes_tail == pytest.approx(5.0)
    assert run.optimization_seconds == pytest.approx(13.0)


def test_zero_reclaims_are_counted_not_na():
    run = _summary(_trace(_base(), _memory(3.0, COARSE, lazy=0)))

    assert run.lazy_reclaims == 0
    assert run.entry_cleanups == 0
    assert "  lazy reclaims 0" in tools.render([run])


def test_lazy_retry_counts_one_reclaim():
    run = _summary(_trace(_base(), _memory(4.2, COARSE, lazy=1)))

    assert run.lazy_reclaims == 1
    assert run.entry_cleanups == 0


def test_failed_retry_observation_still_counts_its_reclaim():
    run = _summary(
        _trace(
            _base(),
            _memory(3.0, COARSE, lazy=0),
            _memory(4.2, COARSE, lazy=1, ok=False),
        )
    )

    assert run.lazy_reclaims == 1
    assert run.entry_cleanups == 0


def test_entry_cleanup_is_reported_separately_from_lazy_sum():
    run = _summary(
        _trace(
            _base(),
            _memory(1.5, ENTRY, lazy=0, policy="Eager"),
            _memory(4.2, COARSE, lazy=1),
        )
    )

    assert run.lazy_reclaims == 1
    assert run.entry_cleanups == 1


def test_entry_cleanup_alone_has_zero_lazy_reclaims():
    run = _summary(_trace(_base(), _memory(1.5, "recursive entry", lazy=0, quoted=False)))

    assert run.lazy_reclaims == 0
    assert run.entry_cleanups == 1


def test_memory_events_outside_run_are_excluded():
    run = _summary(
        _trace(
            _base(),
            _memory(0.5, ENTRY, lazy=1, policy="Eager"),
            _memory(3.0, COARSE, lazy=0),
            _memory(11.5, COARSE, lazy=1),
        )
    )

    assert run.lazy_reclaims == 0
    assert run.entry_cleanups == 0


def test_non_memory_events_with_stage_field_are_ignored():
    stage_admission = [
        {
            "name": "event crates/umap-core/src/recursive_init/mod.rs:109",
            "cat": "umap_core::recursive_init",
            "ph": "i",
            "s": "t",
            "pid": 1,
            "tid": 0,
            "ts": 3.0e6,
            "args": {"stage": '"recursive labels"', "incremental_host_bytes": "28522890"},
        }
    ]
    run = _summary(_trace(_base(), stage_admission))

    assert run.lazy_reclaims is None
    assert run.entry_cleanups is None


def test_spans_must_be_fully_contained_in_run():
    run = _summary(
        _trace(
            _base(),
            _span("recursive_count", 0.5, 1.2),
            _span("recursive_outliers", 10.5, 12.0),
        )
    )

    assert "recursive_count" not in run.stage_seconds
    assert "recursive_outliers" not in run.stage_seconds
    assert run.pre_anchor_gap == pytest.approx(0.0)
    assert run.post_procrustes_tail == pytest.approx(5.0)


def test_optimization_is_associated_with_its_own_fit():
    events = _trace(
        _span("fit", 0, 30),
        _span("initialization", 1, 11),
        _span("recursive_base", 2, 3),
        _span("optimization", 12, 25),
        _span("fit", 40, 70),
        _span("initialization", 41, 51),
        _span("recursive_base", 42, 43),
        _span("optimization", 52, 70),
    )

    runs = tools.summarize_events(events)

    assert [run.optimization_seconds for run in runs] == pytest.approx([13.0, 18.0])


@pytest.mark.parametrize(
    "events",
    [
        _span("initialization", 1, 11) + _span("optimization", 12, 25),
        _span("fit", 0, 30) + _span("initialization", 1, 11),
    ],
    ids=["no-enclosing-fit", "fit-without-optimization"],
)
def test_missing_optimization_association_is_na(events):
    run = _summary(_trace(events))

    assert run.optimization_seconds is None
    assert "  optimization n/a" in tools.render([run])


def test_fit_with_two_optimization_spans_is_rejected():
    events = _trace(
        _span("fit", 0, 30),
        _span("initialization", 1, 11),
        _span("optimization", 12, 15),
        _span("optimization", 16, 25),
    )

    with pytest.raises(TraceError, match="2 optimization spans"):
        tools.summarize_events(events)


def test_end_without_begin_is_rejected():
    stray_end = [{"name": "recursive_base", "ph": "E", "pid": 1, "tid": 0, "ts": 0.5e6}]

    with pytest.raises(TraceError, match="without a begin"):
        tools.summarize_events(_trace(_span("initialization", 1, 11), stray_end))


def test_unclosed_span_is_rejected():
    unclosed = [{"name": "recursive_base", "ph": "B", "pid": 1, "tid": 0, "ts": 2e6, "args": {}}]

    with pytest.raises(TraceError, match="never closed"):
        tools.summarize_events(_trace(_span("initialization", 1, 11), unclosed))


def test_memory_event_without_lazy_reclaims_is_rejected():
    event = _memory(3.0, COARSE, lazy=0)
    del event[0]["args"]["lazy_reclaims"]

    with pytest.raises(TraceError, match="lazy_reclaims"):
        tools.summarize_events(_trace(_base(), event))


def test_trace_without_initialization_is_rejected():
    with pytest.raises(TraceError, match="no initialization span"):
        tools.summarize_events(_trace(_span("fit", 0, 30)))


def test_cli_prints_summary_for_trace_file(tmp_path, capsys):
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(_trace(_base(), _memory(4.2, COARSE, lazy=1))))

    assert tools.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("run 0: init 10.00s")
    assert "  lazy reclaims 1" in out
    assert "  recursive entry cleanups 0" in out


def test_cli_rejects_malformed_trace_with_exit_2(tmp_path, capsys):
    path = tmp_path / "trace.json"
    unclosed = [{"name": "recursive_base", "ph": "B", "pid": 1, "tid": 0, "ts": 2e6, "args": {}}]
    path.write_text(json.dumps(_trace(_span("initialization", 1, 11), unclosed)))

    assert tools.main([str(path)]) == 2
    assert "never closed" in capsys.readouterr().err


def test_cli_rejects_unreadable_trace_with_exit_2(tmp_path, capsys):
    assert tools.main([str(tmp_path / "missing.json")]) == 2
    assert "cannot read trace" in capsys.readouterr().err
