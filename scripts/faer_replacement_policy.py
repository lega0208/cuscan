"""Fail-closed receipt checks and P0 disposition policy."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

Item = tuple[str, int | None]
NUMERICAL = frozenset({"solver_failure", "assertion"})
FAILURES = NUMERICAL | {"timeout", "runtime_ratio", "infrastructure"}


@dataclass(frozen=True)
class Attempt:
    kind: str
    first_line: str = ""

    def __post_init__(self):
        if self.kind not in FAILURES | {"pass"}:
            raise ValueError(f"unknown attempt kind: {self.kind!r}")
        if self.kind != "pass" and not self.first_line:
            raise ValueError("failed attempt requires first_line")


@dataclass(frozen=True)
class Disposition:
    gate: str
    case: str
    seed: int | None
    reason: str
    decided_by: str = "user"


def classify(first: Attempt, second: Attempt, *, bitwise_equal: bool = True) -> str:
    if "infrastructure" in (first.kind, second.kind):
        return "infrastructure"
    if first.kind == second.kind == "pass" and bitwise_equal:
        return "pass"
    if first.kind == second.kind != "pass" and (
        first.kind not in NUMERICAL or first.first_line == second.first_line
    ):
        return "reproducible failure"
    return "non-reproducing"


def p0_attempts(run: Callable[[], Attempt], *, determinism: bool = False) -> tuple[Attempt, ...]:
    first = run()
    if first.kind == "infrastructure" or (first.kind == "pass" and not determinism):
        return (first,)
    return first, run()


def validate_receipt(
    exit_code: int, expected: Iterable[Item], observed: Iterable[tuple[Item, Attempt]]
) -> dict[Item, Attempt]:
    if exit_code not in (0, 3):
        raise ValueError(f"infrastructure: harness exited {exit_code}")
    items = {}
    for key, attempt in observed:
        if key in items:
            raise ValueError(f"infrastructure: duplicate item {key!r}")
        if attempt.kind == "infrastructure":
            raise ValueError(f"infrastructure: {key!r}: {attempt.first_line}")
        items[key] = attempt
    required = set(expected)
    if items.keys() != required:
        raise ValueError(
            f"infrastructure: missing items {required - items.keys()!r}; "
            f"extra items {items.keys() - required!r}"
        )
    any_failure = any(attempt.kind != "pass" for attempt in items.values())
    if (exit_code == 3) != any_failure:
        raise ValueError("infrastructure: harness exit code disagrees with the receipt")
    return items


def disposition_for(
    gate: str, item: Item, dispositions: Iterable[Disposition]
) -> Disposition | None:
    case, seed = item
    matches = [d for d in dispositions if d.gate == gate and d.case == case]
    return next((d for d in matches if d.seed == seed), None) or next(
        (d for d in matches if d.seed is None), None
    )


def evaluate(
    gate: str,
    items: Mapping[Item, Attempt | None],
    dispositions: Iterable[Disposition],
) -> dict[Item, tuple[str, Disposition | None]]:
    dispositions = tuple(dispositions)
    summary = {}
    for item, attempt in items.items():
        disposition = disposition_for(gate, item, dispositions)
        if attempt is None:
            if gate != "compare" or disposition is None:
                raise ValueError(f"infrastructure: no payload for {gate} item {item!r}")
            status = "no-payload"
        elif attempt.kind == "infrastructure":
            raise ValueError(f"infrastructure: {item!r}: {attempt.first_line}")
        else:
            status = "pass" if attempt.kind == "pass" else "fail"
        summary[item] = (f"excluded-{status}" if disposition else status, disposition)
    return summary


def require_coverage(
    gate: str,
    items: Mapping[Item, Iterable[str]],
    dispositions: Iterable[Disposition],
) -> None:
    dispositions = tuple(dispositions)
    expected = {route for routes in items.values() for route in routes}
    surviving = {
        route
        for item, routes in items.items()
        if disposition_for(gate, item, dispositions) is None
        for route in routes
    }
    if missing := expected - surviving:
        raise ValueError(f"{gate}: required route coverage lost: {', '.join(sorted(missing))}")


def p0_dispositions(
    classes: Mapping[str, Mapping[Item, str]],
    tie_prone: Iterable[str],
    compare_without_payload: Iterable[Item],
) -> tuple[Disposition, ...]:
    """Derive fixture-wide D5 decisions from finalized P0 attempt classes only."""
    reasons: dict[tuple[str, str], list[str]] = {}

    def exclude(gate: str, case: str, reason: str) -> None:
        reasons.setdefault((gate, case), []).append(reason)

    for gate, items in classes.items():
        for (case, seed), result in items.items():
            if result == "infrastructure":
                raise ValueError(f"infrastructure: {gate} {(case, seed)!r}")
            if result in {"reproducible failure", "non-reproducing"}:
                exclude(gate, case, f"seed {seed}: {result}" if seed is not None else result)
            elif result != "pass" and not (gate == "compare" and result == "not evaluable"):
                raise ValueError(f"unknown P0 classification: {result!r}")

    for case in tie_prone:
        exclude("accuracy", case, "tie-prone reference cluster boundary")
        exclude("compare", case, "tie-prone reference cluster boundary")

    for case, seed in compare_without_payload:
        if ("probe", case) not in reasons:
            raise ValueError(f"no probe disposition for compare item {(case, seed)!r}")
        exclude("compare", case, f"seed {seed}: missing P0 payload under probe disposition")

    return tuple(
        Disposition(gate, case, None, "; ".join(why))
        for (gate, case), why in sorted(reasons.items())
    )
