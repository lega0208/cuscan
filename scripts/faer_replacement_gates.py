#!/usr/bin/env python3
"""Command-line entry point for staged faer replacement receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np
from check_spectral import (
    EIGENGAP_CLUSTER,
    PROBE_OUTPUT,
    failure_record,
    invoke_probe,
    scipy_reference,
    synthetic_cases,
    write_evidence,
)
from faer_replacement_baseline import freeze_baseline
from faer_replacement_compare import assert_case
from faer_replacement_fixtures import write_fixtures
from faer_replacement_harness import accuracy_attempt, runtime_attempt
from faer_replacement_policy import (
    Attempt,
    Disposition,
    classify,
    evaluate,
    p0_dispositions,
    require_coverage,
)
from faer_replacement_timing import CONFIGURATIONS, input_path, measure

SEEDS = {"core": (42, 7), "expanded": (42, 7, 11, 2024, 99)}
RUNTIME_CASES = ("mix50k-d2", "curve20k-d2")
REQUIRED_ROUTES = {
    "dense-small",
    "dense-large",
    "sparse-64",
    "sparse-wide",
    "repeated",
    "near-degenerate",
    "real-data",
    "induced-component",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def fixture_routes(case, graph, dims):
    cutoff = max(64, 2 * (dims + 1))
    if graph["n"] <= cutoff:
        routes = ["dense-small" if graph["n"] <= 64 else "dense-large"]
    else:
        routes = ["sparse-64" if cutoff == 64 else "sparse-wide"]
    if case in {"cycle4096-d2", "cycle256-d2", "cycle48-d2"}:
        routes.append("repeated")
    elif case == "near-repeated-clique-blocks":
        routes.append("near-degenerate")
    elif case.startswith("blobs1k-k5-c"):
        routes.extend(("real-data", "induced-component"))
    elif case.startswith(("digits-", "curve20k-", "mix50k-")):
        routes.append("real-data")
    return routes


def acceptance_inventory(cases):
    routes = {case: fixture_routes(case, graph, dims) for case, graph, dims in cases}
    if len(routes) != len(cases):
        raise ValueError("duplicate acceptance fixture")
    missing = REQUIRED_ROUTES - {route for labels in routes.values() for route in labels}
    if missing:
        raise ValueError(f"missing acceptance routes: {sorted(missing)}")
    if not set(RUNTIME_CASES) <= routes.keys():
        raise ValueError("missing required runtime fixtures")
    return {
        "routes": routes,
        "seeds": {name: list(seeds) for name, seeds in SEEDS.items()},
        "runtime": list(RUNTIME_CASES),
    }


def tie_screen(cases, timeout):
    result = {}
    for case, graph, dims in cases:
        values, _, _ = scipy_reference(graph, dims, timeout)
        boundary = values[dims - 1]
        end = dims
        distances = abs(values - boundary) / max(1.0, abs(boundary))
        while end < len(values) and distances[end] <= EIGENGAP_CLUSTER:
            end += 1
        if end == len(values) and end != graph["n"] - 1:
            raise ValueError(f"{case}: incomplete reference cluster")
        inside = float(distances[end - 1])
        outside = float(distances[end]) if end < len(values) else None
        result[case] = {
            "cluster_end": end,
            "last_inside": inside,
            "first_outside": outside,
            "tie_prone": any(
                distance is not None and 0.5e-6 <= distance <= 2e-6
                for distance in (inside, outside)
            ),
        }
    return result


def probe_cases(cases, seeds, runner, timeout, out):
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for case, graph, dims in cases:
        for seed in seeds:
            PROBE_OUTPUT.clear()
            try:
                response = invoke_probe(graph, dims, seed, runner, timeout)
                if (
                    response.get("fallback") is not False
                    or "production_eigenvalues" not in response
                ):
                    raise ValueError("invalid strict probe response")
                record = {"case": case, "seed": seed, "kind": "pass", "response": response}
            except Exception as exc:
                record = {"seed": seed, **failure_record(case, exc)}
                record.update(write_evidence(out / "probe.json", case, seed, PROBE_OUTPUT))
            records.append(record)
            if record["kind"] == "infrastructure":
                save(out / "probe.json", records)
                raise ValueError(f"infrastructure: {case}/{seed}: {record['first_line']}")
    save(out / "probe.json", records)
    return records


def _probe_index(path, required, expanded):
    entries = load(path)
    index = {}
    for record in entries:
        key = (record["case"], record["seed"])
        if key in index or record["kind"] == "infrastructure":
            raise ValueError(f"infrastructure: invalid probe record for {key!r} in {path}")
        index[key] = record
    if index.keys() != required and index.keys() != expanded:
        raise ValueError(f"infrastructure: probe item set mismatch in {path}")
    return index


def comparison_attempts(cases, seeds, mode, before, after, timeout, *, only=None):
    required = {(case, seed) for case, _, _ in cases for seed in seeds}
    expanded = {(case, seed) for case, _, _ in cases for seed in SEEDS["expanded"]}
    a, b = (_probe_index(path, required, expanded) for path in (before, after))
    attempts, metrics = {}, []
    for case, graph, dims in cases:
        values = None
        for seed in seeds:
            key = (case, seed)
            if only is not None and key not in only:
                continue
            if any(row[key]["kind"] != "pass" for row in (a, b)):
                attempts[key] = None
                continue
            if mode == "subspace" and values is None:
                values, _, _ = scipy_reference(graph, dims, timeout)
            try:
                metrics.append(
                    {
                        "case": case,
                        "seed": seed,
                        **assert_case(
                            mode, graph, dims, a[key]["response"], b[key]["response"], values
                        ),
                    }
                )
            except AssertionError as exc:
                attempts[key] = Attempt("assertion", str(exc).splitlines()[0])
            else:
                attempts[key] = Attempt("pass")
    return attempts, metrics


def _summary(gate, attempts, dispositions, out, **extra):
    result = evaluate(gate, attempts, dispositions)
    save(
        out,
        {
            **extra,
            "items": [
                {
                    "case": case,
                    "seed": seed,
                    "status": status,
                    "attempt": asdict(attempts[(case, seed)]) if attempts[(case, seed)] else None,
                    "disposition": asdict(disposition) if disposition else None,
                }
                for (case, seed), (status, disposition) in result.items()
            ],
        },
    )
    return 3 if any(status == "fail" for status, _ in result.values()) else 0


def quality_check(root, predecessor, candidate, data_root, out):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from comparison.umap06 import quality

    errors = quality.verify_cache(data_root, "mix_50k")
    if errors:
        raise ValueError(f"invalid mix_50k quality cache: {errors}")
    out.mkdir(parents=True, exist_ok=False)
    train_path = data_root / "mix_50k/train.f32"
    train = np.memmap(train_path, dtype="<f4", mode="r", shape=(50000, 32))
    with np.load(data_root / "mix_50k/eval.npz") as data:
        query_ids = data["query_ids"]
    scores = {}
    for label, stage in (("predecessor", predecessor), ("candidate", candidate)):
        directory = out / label
        directory.mkdir()
        profile = root / "bin" / stage / "profile"
        scores[label] = {}
        for seed in SEEDS["expanded"]:
            embedding = directory / str(seed)
            child = subprocess.run(
                [
                    str(profile),
                    str(train_path),
                    "50000",
                    "32",
                    "200",
                    "--backend",
                    "cpu",
                    "--init",
                    "spectral",
                    "--optimizer",
                    "compatibility",
                    "--runs",
                    "1",
                    "--seed",
                    str(seed),
                    "--embedding-out",
                    str(embedding),
                ],
                check=False,
                capture_output=True,
                timeout=1800,
            )
            embedding.with_suffix(".stdout").write_bytes(child.stdout)
            embedding.with_suffix(".stderr").write_bytes(child.stderr)
            if child.returncode or b"[cuscan] WARNING:" in child.stderr:
                raise ValueError(f"quality fit failed for {label}/{seed}; see {directory}")
            values = np.fromfile(embedding.with_suffix(".0"), dtype="<f4").reshape(50000, 2)
            score = quality.score_fit(train, values, query_ids=query_ids)
            scores[label][seed] = {
                "trustworthiness": float(score["trustworthiness"]),
                "pair_spearman": float(score["diagnostics"]["pair_spearman"]),
            }
    margins = {"trustworthiness": -0.002, "pair_spearman": -0.01}
    deltas = {
        seed: {
            metric: scores["candidate"][seed][metric] - scores["predecessor"][seed][metric]
            for metric in margins
        }
        for seed in SEEDS["expanded"]
    }
    averages = {metric: mean(row[metric] for row in deltas.values()) for metric in margins}
    passed = all(averages[metric] >= margin for metric, margin in margins.items())
    save(
        out / "quality.json",
        {
            "scores": scores,
            "seed_deltas": deltas,
            "mean_deltas": averages,
            "margins": margins,
            "passed": passed,
            "scope": "five-seed decision rule, not a statistical confidence claim",
        },
    )
    return 0 if passed else 3


def qualify_p0(root, runner, manifest, cases, timeout):
    p0 = root / "p0"
    inventory = acceptance_inventory(cases)
    save(p0 / "acceptance.json", inventory)
    screen = tie_screen(cases, timeout)
    save(p0 / "tie-screen.json", screen)
    seeds = SEEDS["expanded"]
    qualification = {gate: {} for gate in ("probe", "compare", "accuracy", "runtime")}
    classes = {gate: {} for gate in qualification}
    no_payload = []

    def record(gate, key, classification, attempts, **extra):
        classes[gate][key] = classification
        qualification[gate][key] = {
            "case": key[0],
            "seed": key[1],
            "classification": classification,
            "attempts": attempts,
            **extra,
        }

    def attempt(row):
        return Attempt(row["kind"], row.get("first_line", ""))

    probe_paths = [p0 / f"probe-{arm}" / "probe.json" for arm in ("a", "b")]
    first, second = [
        {
            (row["case"], row["seed"]): row
            for row in probe_cases(cases, seeds, runner, timeout, path.parent)
        }
        for path in probe_paths
    ]
    modes = {}
    for mode in ("bitwise", "subspace"):
        attempts, metrics = comparison_attempts(cases, seeds, mode, *probe_paths, timeout)
        modes[mode] = attempts
        save(p0 / f"comparison-{mode}.json", metrics)
    retries = {}
    for mode, attempts in modes.items():
        failed = {key for key, value in attempts.items() if value and value.kind != "pass"}
        if failed:
            retries[mode], metrics = comparison_attempts(
                cases, seeds, mode, *probe_paths, timeout, only=failed
            )
            save(p0 / f"comparison-{mode}-retry.json", metrics)
    for key in first:
        rows = (first[key], second[key])
        proof = []
        for row, path in zip(rows, probe_paths, strict=True):
            payload = row.get("response")
            proof.append(
                {
                    **{k: v for k, v in row.items() if k != "response"},
                    "receipt": str(path),
                    "response_sha256": hashlib.sha256(
                        json.dumps(payload, sort_keys=True).encode()
                    ).hexdigest()
                    if payload is not None
                    else None,
                }
            )
        bitwise = modes["bitwise"][key]
        record(
            "probe",
            key,
            classify(
                *map(attempt, rows), bitwise_equal=bitwise is not None and bitwise.kind == "pass"
            ),
            proof,
        )
        if bitwise is None:
            no_payload.append(key)
            record(
                "compare",
                key,
                "not evaluable",
                [],
                missing=[p["receipt"] for p in proof if p["response_sha256"] is None],
            )
            continue
        mode_records = {}
        for mode, results in modes.items():
            initial = results[key]
            repeat = retries.get(mode, {}).get(key)
            mode_records[mode] = {
                "initial": asdict(initial),
                "retry": asdict(repeat) if repeat else None,
                "classification": classify(initial, repeat) if repeat else "pass",
            }
        outcomes = {result["classification"] for result in mode_records.values()}
        classification = next(
            (x for x in ("non-reproducing", "reproducible failure") if x in outcomes), "pass"
        )
        record("compare", key, classification, mode_records)

    expected = {case for case, _, _ in cases}
    for seed in seeds:
        directory = p0 / "accuracy" / str(seed)
        a = accuracy_attempt(runner, manifest, seed, expected, directory / "initial")
        b = (
            accuracy_attempt(runner, manifest, seed, expected, directory / "retry")
            if any(value.kind != "pass" for value in a.values())
            else {}
        )
        for key, initial in a.items():
            repeat = b.get(key) if initial.kind != "pass" else None
            record(
                "accuracy",
                key,
                classify(initial, repeat) if repeat else "pass",
                [
                    {**asdict(value), "receipt": str(directory / arm / "results.json")}
                    for arm, value in (("initial", initial), ("retry", repeat))
                    if value
                ],
            )
    for case in RUNTIME_CASES:
        path = manifest.parent / f"{case}.npz"
        directory = p0 / "runtime" / case
        initial = runtime_attempt(runner, path, directory / "initial")
        repeat = (
            runtime_attempt(runner, path, directory / "retry") if initial.kind != "pass" else None
        )
        record(
            "runtime",
            (case, None),
            classify(initial, repeat) if repeat else "pass",
            [
                {**asdict(value), "receipt": str(directory / arm / "results.json")}
                for arm, value in (("initial", initial), ("retry", repeat))
                if value
            ],
        )
    dispositions = p0_dispositions(
        classes, [case for case, row in screen.items() if row["tie_prone"]], no_payload
    )
    save(p0 / "dispositions.json", [asdict(value) for value in dispositions])
    smoke = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "python/tests/test_faer_replacement_gates.py"],
        env={**os.environ, "CUSCAN_GATES_RUNNER": str(runner.resolve())},
        text=True,
        capture_output=True,
        check=False,
    )
    coverage_errors = []
    for gate, entries in qualification.items():
        routes = {key: inventory["routes"][key[0]] for key in entries}
        if gate == "runtime":
            continue  # Runtime's two graph-specific dispositions are explicitly allowed.
        try:
            qualify_routes = {
                key: value for key, value in routes.items() if key[1] in SEEDS["core"]
            }
            require_coverage(gate, qualify_routes, dispositions)
        except ValueError as exc:
            coverage_errors.append(str(exc))
    summary = {
        gate: [
            {
                **row,
                "disposition": next(
                    (asdict(d) for d in dispositions if d.gate == gate and d.case == key[0]), None
                ),
            }
            for key, row in entries.items()
        ]
        for gate, entries in qualification.items()
    }
    save(
        p0 / "qualification.json",
        {
            "items": summary,
            "tie_screen": screen,
            "coverage_errors": coverage_errors,
            "smoke": {
                "exit_code": smoke.returncode,
                "stdout": smoke.stdout,
                "stderr": smoke.stderr,
            },
        },
    )
    return 1 if smoke.returncode or coverage_errors else 0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("target/faer-replacement"))
    commands = parser.add_subparsers(dest="gate", required=True)
    commands.add_parser("fixtures").add_argument("--out", type=Path, required=True)
    commands.add_parser("freeze-p0").add_argument("--expected-head", default="b4754f0")
    commands.add_parser("qualify-p0")
    for name in ("probe", "accuracy", "runtime", "compare", "timing", "quality"):
        command = commands.add_parser(name)
        command.add_argument("--stage", required=True)
        command.add_argument("--out", type=Path)
        if name not in ("runtime", "timing", "quality"):
            command.add_argument("--seeds", choices=SEEDS, default="core")
        if name in ("probe", "compare"):
            command.add_argument("--timeout", type=int, default=900)
        if name == "compare":
            command.add_argument("--mode", choices=("bitwise", "subspace"), required=True)
            command.add_argument("--before", type=Path, required=True)
            command.add_argument("--after", type=Path, required=True)
        if name in ("timing", "quality"):
            command.add_argument("--predecessor", required=True)
            command.add_argument("--data-root", type=Path, default=Path("data/umap06"))
        if name == "timing":
            command.add_argument("--config", action="append", required=True, choices=CONFIGURATIONS)
    return parser.parse_args()


def main():
    args = parse_args()
    root, gate = args.root, args.gate
    if gate == "fixtures":
        write_fixtures(args.out)
        return 0
    if gate == "freeze-p0":
        freeze_baseline(root, args.expected_head)
        return 0
    if gate == "qualify-p0":
        provenance = load(root / "p0" / "provenance.json")
        runner = root / "bin" / "p0" / "runner"
        if hashlib.sha256(runner.read_bytes()).hexdigest() != provenance["binary_sha256"]["runner"]:
            raise ValueError("P0 runner differs from build provenance")
        manifest = root / "graphs" / "manifest.json"
        return qualify_p0(root, runner, manifest, synthetic_cases(manifest), 900)
    runner = root / "bin" / args.stage / "runner"
    stage = root / args.stage
    out = args.out or stage / f"{gate}-summary.json"
    manifest = root / "graphs" / "manifest.json"
    if gate == "quality":
        return quality_check(
            root, args.predecessor, args.stage, args.data_root, args.out or stage / "quality"
        )
    if gate == "timing":
        results = []
        for name in args.config:
            config = CONFIGURATIONS[name]
            results.append(
                measure(
                    config,
                    root / "bin" / args.predecessor / "profile",
                    runner.with_name("profile"),
                    input_path(config, args.data_root, manifest.parent),
                    (args.out or stage / "timing") / name,
                )
            )
        return 1 if any(result["status"] != "pass" for result in results) else 0
    frozen = root / "p0" / "dispositions.json"
    dispositions = [Disposition(**entry) for entry in load(frozen)]
    cases = synthetic_cases(manifest)
    if load(root / "p0" / "acceptance.json") != acceptance_inventory(cases):
        raise ValueError("infrastructure: current cases do not match frozen acceptance inventory")
    seeds = SEEDS[args.seeds] if gate != "runtime" else ()
    extra = {}
    if gate == "probe":
        records = probe_cases(cases, seeds, runner, args.timeout, out.with_suffix(""))
        attempts = {
            (record["case"], record["seed"]): Attempt(record["kind"], record.get("first_line", ""))
            for record in records
        }
    elif gate == "accuracy":
        attempts = {}
        for seed in seeds:
            attempts.update(
                accuracy_attempt(
                    runner,
                    manifest,
                    seed,
                    {case for case, _, _ in cases},
                    out.with_suffix("") / str(seed),
                )
            )
    elif gate == "runtime":
        attempts = {
            (case, None): runtime_attempt(
                runner, manifest.parent / f"{case}.npz", out.with_suffix("") / case
            )
            for case in RUNTIME_CASES
        }
    else:
        attempts, extra["metrics"] = comparison_attempts(
            cases, seeds, args.mode, args.before, args.after, args.timeout
        )
    return _summary(gate, attempts, dispositions, out, **extra)


if __name__ == "__main__":
    raise SystemExit(main())
