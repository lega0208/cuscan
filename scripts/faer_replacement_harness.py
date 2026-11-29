"""Run the independent spectral harnesses and reconcile both persisted receipts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from faer_replacement_policy import Attempt, Item, validate_receipt

SCRIPTS = Path(__file__).resolve().parent


def _invoke(script, args, out):
    out.mkdir(parents=True, exist_ok=False)
    results = out / "results.json"
    failures = out / "failures.json"
    command = [
        sys.executable,
        str(SCRIPTS / script),
        *map(str, args),
        "--output",
        str(results),
        "--failures",
        str(failures),
    ]
    child = subprocess.run(command, capture_output=True, check=False)
    (out / "stdout.txt").write_bytes(child.stdout)
    (out / "stderr.txt").write_bytes(child.stderr)
    if child.returncode not in (0, 3):
        raise ValueError(f"infrastructure: {script} exited {child.returncode}; see {out}")
    report, records = [json.loads(path.read_text(encoding="utf-8")) for path in (results, failures)]
    if report["failures"] != records["failures"]:
        raise ValueError(f"infrastructure: failure receipts disagree in {out}")
    return child.returncode, report, records


def accuracy_attempt(
    runner: Path,
    manifest: Path,
    seed: int,
    expected: set[str],
    out: Path,
) -> dict[Item, Attempt]:
    code, report, records = _invoke(
        "check_spectral.py",
        [
            "--synthetic-only",
            "--synthetic-manifest",
            manifest,
            "--test-runner",
            runner,
            "--timeout",
            900,
            "--seed",
            seed,
        ],
        out,
    )
    if report["results"] != records["completed"]:
        raise ValueError(f"infrastructure: accuracy result receipts disagree in {out}")
    observed = [((record["case"], seed), Attempt("pass")) for record in records["completed"]]
    observed.extend(
        ((record["case"], seed), Attempt(record["kind"], record["first_line"]))
        for record in records["failures"]
    )
    return validate_receipt(code, ((name, seed) for name in expected), observed)


def runtime_attempt(runner: Path, graph: Path, out: Path) -> Attempt:
    code, report, records = _invoke(
        "check_spectral_runtime.py", ["--graph", graph, "--test-runner", runner], out
    )
    rows = records["completed_graphs"]
    if report["graphs"] != rows or len(rows) != 1 or rows[0]["name"] != str(graph):
        raise ValueError(f"infrastructure: runtime receipt does not identify exactly {graph}")
    failures = [Attempt(record["kind"], record["first_line"]) for record in records["failures"]]
    if any(attempt.kind == "infrastructure" for attempt in failures):
        raise ValueError(f"infrastructure: runtime child failure in {out}")
    status = "passed" if not failures else "failed"
    if any(document["status"] != status for document in (report, records, rows[0])):
        raise ValueError(f"infrastructure: runtime status disagrees with failure receipt in {out}")
    item = (graph.stem, None)
    return validate_receipt(code, [item], [(item, failures[0] if failures else Attempt("pass"))])[
        item
    ]
