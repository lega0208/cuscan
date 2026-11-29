from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import faer_replacement_gates as gates
from check_spectral import invoke_probe
from check_spectral_runtime import _invoke_runtime
from faer_replacement_harness import runtime_attempt
from faer_replacement_policy import (
    Attempt,
    Disposition,
    classify,
    evaluate,
    p0_attempts,
    p0_dispositions,
    require_coverage,
    validate_receipt,
)


@pytest.fixture
def gate_runner() -> Path:
    value = os.environ.get("CUSCAN_GATES_RUNNER")
    if value is None:
        pytest.skip("CUSCAN_GATES_RUNNER is not set")
    runner = Path(value).resolve()
    assert runner.is_file(), f"missing gate runner: {runner}"
    return runner


@pytest.fixture
def path48():
    heads = np.arange(47, dtype=np.int64)
    return {"n": 48, "heads": heads, "tails": heads + 1, "weights": np.ones(47, np.float32)}


def test_accuracy_transport(gate_runner, path48):
    result = invoke_probe(path48, 2, 42, gate_runner, 30)
    assert result["production_dense"] is True
    assert result["dimensions"] == 2
    assert result["n_converged"] >= result["dimensions"]


def test_runtime_transport(gate_runner, path48):
    result = _invoke_runtime(path48, 2, gate_runner)
    assert result["response"]["n"] == 48
    assert len(result["seconds"]) == 5


@pytest.mark.parametrize("observed", [[], [("path", 42), ("extra", 42)], [("path", 42)] * 2])
def test_receipt_requires_exact_distinct_items(observed):
    with pytest.raises(ValueError, match="infrastructure"):
        validate_receipt(0, [("path", 42)], [(key, Attempt("pass")) for key in observed])


def test_disposition_applies_only_to_named_gate():
    key = ("path", 42)
    disposition = Disposition("probe", "path", None, "D5")
    assert evaluate("probe", {key: Attempt("pass")}, [disposition])[key] == (
        "excluded-pass",
        disposition,
    )
    assert evaluate("accuracy", {key: Attempt("pass")}, [disposition])[key] == ("pass", None)
    timeout = Attempt("timeout", "wall clock expired")
    assert evaluate("probe", {key: timeout}, [disposition])[key][0] == "excluded-fail"
    assert evaluate("accuracy", {key: timeout}, [disposition])[key][0] == "fail"
    with pytest.raises(ValueError, match="infrastructure"):
        evaluate("probe", {key: Attempt("infrastructure", "child panicked")}, [disposition])
    with pytest.raises(ValueError, match="harness exited 1"):
        validate_receipt(1, [key], [(key, timeout)])
    with pytest.raises(ValueError, match="required route coverage lost: dense-small"):
        require_coverage("probe", {key: ["dense-small"]}, [disposition])


def test_p0_retry_classification():
    good = Attempt("pass")
    timeout = Attempt("timeout", "first timeout")
    failure = Attempt("solver_failure", "Numerical: one")
    assert classify(good, good) == "pass"
    assert classify(good, good, bitwise_equal=False) == "non-reproducing"
    assert classify(timeout, failure) == "non-reproducing"
    assert classify(failure, failure) == "reproducible failure"
    assert classify(failure, Attempt("solver_failure", "Numerical: two")) == "non-reproducing"
    assert classify(timeout, Attempt("infrastructure", "no response")) == "infrastructure"


@pytest.mark.parametrize(
    ("kinds", "determinism", "count"),
    [
        (["pass", "pass"], True, 2),
        (["timeout", "solver_failure"], True, 2),
        (["infrastructure"], True, 1),
        (["timeout", "infrastructure"], True, 2),
        (["pass"], False, 1),
    ],
)
def test_p0_attempt_budget(kinds, determinism, count):
    attempts = iter(Attempt(kind, kind) for kind in kinds)
    assert len(p0_attempts(lambda: next(attempts), determinism=determinism)) == count


def test_p0_missing_probe_payload_does_not_exclude_accuracy():
    case = "path"
    key = (case, 42)
    dispositions = p0_dispositions(
        {"probe": {key: "reproducible failure"}, "compare": {key: "not evaluable"}}, [], [key]
    )
    assert {(entry.gate, entry.case, entry.seed) for entry in dispositions} == {
        ("probe", case, None),
        ("compare", case, None),
    }
    assert evaluate("compare", {key: None}, dispositions)[key][0] == "excluded-no-payload"
    assert evaluate("accuracy", {key: Attempt("pass")}, dispositions)[key] == ("pass", None)


def test_tie_prone_exclusion_leaves_probe_required():
    dispositions = p0_dispositions({}, ["path"], [])
    assert {entry.gate for entry in dispositions} == {"accuracy", "compare"}


def test_probe_index_accepts_only_complete_frozen_matrices(tmp_path):
    case = "path48-d2"
    core = {(case, seed) for seed in gates.SEEDS["core"]}
    expanded = {(case, seed) for seed in gates.SEEDS["expanded"]}

    def index(keys, name):
        path = tmp_path / name
        gates.save(path, [{"case": case, "seed": seed, "kind": "pass"} for case, seed in keys])
        return gates._probe_index(path, core, expanded)

    assert index(core, "core.json").keys() == core
    assert index(expanded, "expanded.json").keys() == expanded
    with pytest.raises(ValueError, match="probe item set mismatch"):
        index(core | {(case, 11)}, "partial.json")


@pytest.mark.parametrize("exit_code", [1, 3])
def test_runtime_attempt_requires_persisted_receipts(monkeypatch, tmp_path, exit_code):
    graph = tmp_path / "case.npz"
    row = {"name": str(graph), "status": "failed"}
    failure = {"kind": "runtime_ratio", "first_line": "median ratio exceeded limit"}

    def fake_run(command, **kwargs):
        assert command[command.index("--graph") + 1] == str(graph)
        output = Path(command[command.index("--output") + 1])
        failures = Path(command[command.index("--failures") + 1])
        output.write_text(json.dumps({"graphs": [row], "status": "failed", "failures": [failure]}))
        if exit_code == 3:
            failures.write_text(
                json.dumps({"completed_graphs": [row], "status": "failed", "failures": [failure]})
            )
        return subprocess.CompletedProcess(command, exit_code, b"", b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    if exit_code == 3:
        assert runtime_attempt(tmp_path / "runner", graph, tmp_path / "run").kind == "runtime_ratio"
    else:
        with pytest.raises(ValueError, match=r"infrastructure.*exited 1"):
            runtime_attempt(tmp_path / "runner", graph, tmp_path / "run")


@pytest.mark.parametrize("second_kind", ["pass", "solver_failure"])
def test_p0_missing_payload_classification(monkeypatch, tmp_path, second_kind):
    case = "path48-d2"
    key = (case, 42)
    other = ("alternative", 42)
    cases = [(case, {}, 2), (other[0], {}, 2)]
    monkeypatch.setattr(gates, "SEEDS", {"core": (42,), "expanded": (42,)})
    monkeypatch.setattr(gates, "RUNTIME_CASES", ())
    monkeypatch.setattr(gates, "REQUIRED_ROUTES", {"dense-small"})
    monkeypatch.setattr(gates, "fixture_routes", lambda *args: ["dense-small"])
    monkeypatch.setattr(gates, "tie_screen", lambda *args: {case: {"tie_prone": False}})
    runs = []

    def probe(*args):
        runs.append(args[-1])
        kind = "solver_failure" if len(runs) == 1 else second_kind
        row = {"case": case, "seed": 42, "kind": kind}
        if kind == "solver_failure":
            row["first_line"] = "Numerical: mock solver failure"
        else:
            row["response"] = {"mock": "payload"}
        return [row, {"case": other[0], "seed": 42, "kind": "pass", "response": {}}]

    monkeypatch.setattr(gates, "probe_cases", probe)
    monkeypatch.setattr(
        gates, "comparison_attempts", lambda *args: ({key: None, other: Attempt("pass")}, [])
    )
    monkeypatch.setattr(
        gates, "accuracy_attempt", lambda *args: {key: Attempt("pass"), other: Attempt("pass")}
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess([], 0, "", "")
    )
    assert gates.qualify_p0(tmp_path, tmp_path / "runner", tmp_path / "manifest", cases, 1) == 0
    qualification = gates.load(tmp_path / "p0/qualification.json")["items"]
    assert len(runs) == 2
    assert qualification["probe"][0]["classification"] == (
        "non-reproducing" if second_kind == "pass" else "reproducible failure"
    )
    assert qualification["compare"][0]["classification"] == "not evaluable"
    assert qualification["compare"][0]["disposition"]["gate"] == "compare"
    assert qualification["accuracy"][0]["disposition"] is None
