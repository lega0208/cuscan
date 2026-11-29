"""Execution and receipts for the faer replacement plan's §2.6 timing protocol.

This module does not run anything on import. Paths supplied to its public helpers
are resolved before launching children, so execution does not depend on cwd.
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TIMEOUT_SECONDS = 1800
WARNING = "[cuscan] WARNING:"
INITIAL_PAIRS = 9
RERUN_PAIRS = 15


@dataclass(frozen=True)
class Configuration:
    id: str
    data: str
    rows: int
    features: int
    init: str
    optimizer: str
    components: int
    epochs: int = 10

    @property
    def metrics(self) -> tuple[str, ...]:
        if self.init == "spectral":
            return ("spectral_graph_build", "spectral_embedding", "initialization")
        return ("initialization",)


CONFIGURATIONS = {
    c.id: c
    for c in (
        Configuration("T1", "mix_50k", 50000, 32, "spectral", "compatibility", 2),
        Configuration("T2", "mix_200k", 200000, 32, "spectral", "compatibility", 2),
        Configuration("T3", "mix_50k", 50000, 32, "spectral", "compatibility", 16),
        Configuration("T4", "mix_50k", 50000, 32, "spectral", "compatibility", 40),
        Configuration("T5", "mix_50k", 50000, 32, "recursive", "adam", 2),
        Configuration("T6", "mix_200k", 200000, 32, "recursive", "adam", 2),
        Configuration("T7", "wide50k", 50000, 784, "recursive", "adam", 16),
    )
}


def input_path(config: Configuration, data_root: Path, fixture_dir: Path) -> Path:
    """Resolve the standard dataset or P0-generated wide fixture."""
    if config.data == "wide50k":
        return (Path(fixture_dir) / "wide50k.f32").resolve()
    return (Path(data_root) / config.data / "train.f32").resolve()


def command(profile: Path, config: Configuration, data: Path, trace: Path) -> list[str]:
    """Build one fixed-seed, single-run CPU profile invocation."""
    return [
        str(Path(profile).resolve()),
        str(Path(data).resolve()),
        str(config.rows),
        str(config.features),
        str(config.epochs),
        "--backend",
        "cpu",
        "--init",
        config.init,
        "--optimizer",
        config.optimizer,
        "--n-components",
        str(config.components),
        "--runs",
        "1",
        "--seed",
        "42",
        "--trace",
        str(Path(trace).resolve()),
    ]


def parse_trace(path: Path, metrics: tuple[str, ...]) -> dict[str, float]:
    """Read inclusive Chrome B/E span durations, in seconds, for a single fit.

    A required span must occur exactly once; ambiguity or malformed pairing is
    rejected rather than silently summing nested or repeated work.
    """
    events = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(events, list):
        raise ValueError("trace is not an event array")
    starts: dict[tuple[Any, Any, str], list[float]] = {}
    durations: dict[str, list[float]] = {name: [] for name in metrics}
    for event in events:
        if not isinstance(event, dict) or event.get("name") not in durations:
            continue
        name = event["name"]
        phase = event.get("ph")
        if phase not in ("B", "E"):
            continue
        timestamp = event.get("ts")
        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not math.isfinite(timestamp)
        ):
            raise ValueError(f"invalid timestamp for span {name}")
        key = (event.get("pid"), event.get("tid"), name)
        if phase == "B":
            starts.setdefault(key, []).append(timestamp)
        else:
            stack = starts.get(key, [])
            if not stack:
                raise ValueError(f"unbalanced span {name}")
            duration = (timestamp - stack.pop()) / 1_000_000
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"invalid duration for span {name}")
            durations[name].append(duration)
    for key, stack in starts.items():
        if stack:
            raise ValueError(f"unbalanced span {key[2]}")
    for name, values in durations.items():
        if not values:
            raise ValueError(f"missing span {name}")
        if len(values) != 1:
            raise ValueError(f"expected one span {name}, found {len(values)}")
    return {name: values[0] for name, values in durations.items()}


def classify(
    predecessor: list[float], candidate: list[float], *, rerun: bool = False
) -> dict[str, Any]:
    """Classify one metric; inputs are paired observations in pair-index order."""
    count = RERUN_PAIRS if rerun else INITIAL_PAIRS
    if len(predecessor) != count or len(candidate) != count:
        raise ValueError(f"expected {count} paired observations")
    if any(not math.isfinite(x) or x <= 0 for x in predecessor + candidate):
        raise ValueError("timings must be finite and positive")
    ratio = statistics.median(candidate) / statistics.median(predecessor)
    slower = sum(c > p for p, c in zip(predecessor, candidate, strict=True))
    faster = sum(c < p for p, c in zip(predecessor, candidate, strict=True))
    if 0.95 <= ratio <= 1.05:
        classification = "no material change"
    elif ratio > 1.05 and (rerun or slower >= 7):
        classification = "regression"
    elif ratio < 0.95 and (rerun or faster >= 7):
        classification = "improvement"
    else:
        classification = "inconclusive"
    return {
        "ratio": ratio,
        "classification": classification,
        "slower_pairs": slower,
        "faster_pairs": faster,
        "predecessor_median_seconds": statistics.median(predecessor),
        "candidate_median_seconds": statistics.median(candidate),
        "pairs": count,
    }


def _save(directory: Path, receipt: dict[str, Any]) -> None:
    # Replace only this invocation's own receipt, never a previous measurement.
    temporary = directory / "receipt.json.tmp"
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(directory / "receipt.json")


def _batch(
    config: Configuration,
    predecessor: Path,
    candidate: Path,
    data: Path,
    directory: Path,
    pairs: int,
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=False)
    receipt: dict[str, Any] = {
        "configuration": config.id,
        "pairs_requested": pairs,
        "timeout_seconds": TIMEOUT_SECONDS,
        "status": "running",
        "observations": [],
        "metrics": {},
    }
    _save(directory, receipt)
    profiles = {"predecessor": predecessor, "candidate": candidate}
    schedule = [("predecessor", None), ("candidate", None)]
    for index in range(1, pairs + 1):
        order = ("predecessor", "candidate") if index % 2 else ("candidate", "predecessor")
        schedule.extend((arm, index) for arm in order)
    try:
        for arm, pair in schedule:
            label = f"warmup-{arm}" if pair is None else f"pair-{pair:02d}-{arm}"
            trace = directory / f"{label}.json"
            args = command(profiles[arm], config, data, trace)
            observation: dict[str, Any] = {
                "arm": arm,
                "pair_index": pair,
                "command": args,
                "trace": str(trace),
                "stdout": str(directory / f"{label}.stdout"),
                "stderr": str(directory / f"{label}.stderr"),
            }
            receipt["observations"].append(observation)
            with (
                (directory / f"{label}.stdout").open("wb") as out,
                (directory / f"{label}.stderr").open("wb") as err,
            ):
                try:
                    process = subprocess.run(
                        args, stdout=out, stderr=err, timeout=TIMEOUT_SECONDS, check=False
                    )
                    observation["exit_status"] = process.returncode
                except subprocess.TimeoutExpired:
                    observation["reason"] = f"timeout after {TIMEOUT_SECONDS} seconds"
                except OSError as exc:
                    observation["reason"] = f"process launch failed: {exc}"
            stderr = (directory / f"{label}.stderr").read_text(encoding="utf-8", errors="replace")
            warnings = [line for line in stderr.splitlines() if WARNING in line]
            if "reason" not in observation and observation["exit_status"] != 0:
                observation["reason"] = f"exit status {observation['exit_status']}"
            if warnings:
                observation["warnings"] = warnings
                observation.setdefault("reason", f"warning: {warnings[0]}")
            if "reason" not in observation:
                try:
                    observation["seconds"] = parse_trace(trace, config.metrics)
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    observation["reason"] = f"invalid or missing trace: {exc}"
            if "reason" in observation:
                receipt["status"] = (
                    "invalid comparison" if arm == "predecessor" else "candidate failed"
                )
                receipt["failure"] = {
                    "arm": arm,
                    "pair_index": pair,
                    "reason": observation["reason"],
                }
                _save(directory, receipt)
                return receipt
            _save(directory, receipt)
        for metric in config.metrics:
            values = {
                arm: [
                    o["seconds"][metric]
                    for o in receipt["observations"]
                    if o["arm"] == arm and o["pair_index"] is not None
                ]
                for arm in profiles
            }
            receipt["metrics"][metric] = classify(
                values["predecessor"], values["candidate"], rerun=pairs == RERUN_PAIRS
            )
        receipt["status"] = "pass"
        _save(directory, receipt)
        return receipt
    except Exception as exc:
        receipt["status"] = "tool error"
        receipt["failure"] = {"reason": f"{type(exc).__name__}: {exc}"}
        _save(directory, receipt)
        raise


def measure(
    config: Configuration, predecessor: Path, candidate: Path, data: Path, directory: Path
) -> dict[str, Any]:
    """Measure one configuration in a new directory; rerun inconclusive metrics once.

    The returned final metrics take their 15-pair result only for initially
    inconclusive metrics. Both complete batches and raw artifacts are retained.
    A non-pass status is blocking; timing regressions themselves are not.
    """
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = {"configuration": config.id, "status": "running", "metrics": {}}
    _save(directory, result)
    try:
        initial = _batch(config, predecessor, candidate, data, directory / "initial", INITIAL_PAIRS)
        result["initial_receipt"] = str(directory / "initial" / "receipt.json")
        if initial["status"] != "pass":
            result.update(status=initial["status"], failure=initial["failure"])
        else:
            result["metrics"] = initial["metrics"].copy()
            inconclusive = [
                name
                for name, metric in initial["metrics"].items()
                if metric["classification"] == "inconclusive"
            ]
            if inconclusive:
                rerun = _batch(
                    config, predecessor, candidate, data, directory / "rerun", RERUN_PAIRS
                )
                result["rerun_receipt"] = str(directory / "rerun" / "receipt.json")
                if rerun["status"] != "pass":
                    result.update(status=rerun["status"], failure=rerun["failure"])
                else:
                    for name in inconclusive:
                        result["metrics"][name] = rerun["metrics"][name]
            if result["status"] == "running":
                result["status"] = "pass"
        _save(directory, result)
        return result
    except Exception as exc:
        result.update(status="tool error", failure={"reason": f"{type(exc).__name__}: {exc}"})
        _save(directory, result)
        raise


def rank_candidates(
    candidates: list[dict[str, Any]], configurations: tuple[str, ...]
) -> list[dict[str, Any]]:
    """Rank correctness-qualified candidates with complete successful timings.

    Each input has name, correctness_passed, optional_optimizations (integer),
    and timings mapping configuration IDs to measure() results. Input order is
    the final tie-breaker. Returned entries retain all metrics and scores.
    """
    if not configurations or len(set(configurations)) != len(configurations):
        raise ValueError("configurations must be nonempty and unique")
    ranked = []
    for index, candidate in enumerate(candidates):
        if not candidate["correctness_passed"]:
            continue
        timings = candidate["timings"]
        if any(
            key not in CONFIGURATIONS or key not in timings or timings[key].get("status") != "pass"
            for key in configurations
        ):
            continue
        ratios = []
        initializations = []
        for key in configurations:
            metrics = timings[key].get("metrics", {})
            if any(
                name not in metrics or metrics[name].get("classification") == "inconclusive"
                for name in CONFIGURATIONS[key].metrics
            ):
                break
            values = [metrics[name]["ratio"] for name in CONFIGURATIONS[key].metrics]
            if any(not math.isfinite(value) or value <= 0 for value in values):
                break
            ratios.extend(values)
            initializations.append(metrics["initialization"]["ratio"])
        else:
            score = math.exp(
                sum(math.log(value) for value in initializations) / len(initializations)
            )
            ranked.append(
                {
                    "name": candidate["name"],
                    "score": score,
                    "worst_ratio": max(ratios),
                    "optional_optimizations": candidate["optional_optimizations"],
                    "stage_order": index,
                    "timings": timings,
                }
            )
    return sorted(
        ranked,
        key=lambda item: (
            item["score"],
            item["worst_ratio"],
            item["optional_optimizations"],
            item["stage_order"],
        ),
    )
