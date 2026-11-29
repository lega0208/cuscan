"""Per-case eigenpair comparisons for the faer replacement acceptance plan.

``assert_case(mode, graph, dims, baseline, candidate, reference_values=None)``
compares two successful probe responses and returns a report. ``graph`` is the
fixture graph accepted by ``check_spectral.symmetric_operator``; ``dims`` is
its requested embedding dimension. For ``subspace``, ``reference_values`` is
the descending, nontrivial SciPy spectrum returned by ``_reference_worker``,
extended past the boundary cluster or through the entire nontrivial spectrum.
``bitwise`` does not use the reference. Gate failures raise ``AssertionError``;
transport, dispositions, reference acquisition, and receipts belong to callers.
"""

import math

import numpy as np

if __package__:
    from .check_spectral import ANGLE_LIMIT, EIGENGAP_CLUSTER, symmetric_operator
else:
    from check_spectral import ANGLE_LIMIT, EIGENGAP_CLUSTER, symmetric_operator


_COUNTERS = (
    "cycles",
    "column_applies",
    "augmentations",
    "reorthogonalizations",
    "skipped_reorthogonalizations",
    "confirmation_failures",
    "basis_width",
    "keep",
    "cluster_end",
)
_PAIR_FIELDS = (
    "production_eigenvalues",
    "production_eigenvectors",
    "eigenvalues",
    "eigenvectors",
)


def _bitwise_array(value):
    array = np.asarray(value, dtype=np.float64)
    assert np.isfinite(array).all(), "non-finite eigenpair"
    return array.shape, array.tobytes()


def _bitwise(baseline, candidate):
    for field in _PAIR_FIELDS:
        assert _bitwise_array(baseline[field]) == _bitwise_array(candidate[field]), (
            f"bitwise mismatch: {field}"
        )
    for field in ("production_diagnostics", "diagnostic_diagnostics"):
        left, right = baseline[field], candidate[field]
        assert (left is None) == (right is None), f"bitwise mismatch: {field} presence"
        if left is not None:
            for counter in _COUNTERS:
                assert left[counter] == right[counter], f"bitwise mismatch: {field}.{counter}"
    return {"mode": "bitwise"}


def _pairs(response, n, dims, label):
    assert response["n"] == n, f"{label}: fixture/response n mismatch"
    assert response["requested"] == dims + 1, f"{label}: incorrect production request"
    values = np.asarray(response["production_eigenvalues"], dtype=np.float64)
    vectors = np.asarray(response["production_eigenvectors"], dtype=np.float64).T
    diagnostic_values = np.asarray(response["eigenvalues"], dtype=np.float64)
    diagnostic = np.asarray(response["eigenvectors"], dtype=np.float64).T
    count = response["n_converged"]
    expected = n if response["production_dense"] else dims + 1
    assert values.ndim == 1 and count == expected and len(values) == count, (
        f"{label}: production eigenvalue count mismatch"
    )
    assert vectors.shape == (n, count), f"{label}: production vector shape mismatch"
    assert diagnostic_values.ndim == 1 and len(diagnostic_values) == response["cluster_end"], (
        f"{label}: diagnostic eigenvalue count mismatch"
    )
    assert diagnostic.shape == (n, response["cluster_end"]), (
        f"{label}: diagnostic vector shape mismatch"
    )
    assert all(np.isfinite(x).all() for x in (values, vectors, diagnostic_values, diagnostic)), (
        f"{label}: non-finite eigenpairs"
    )
    return values, vectors, diagnostic_values, diagnostic


def _residual(operator, values, vectors):
    return float(np.linalg.norm(operator @ vectors - vectors * values, ord="fro"))


def _spectral_norm(matrix):
    return float(np.linalg.svd(matrix, compute_uv=False)[0])


def _bound(left_residual, right_residual, gap):
    return min(ANGLE_LIMIT, max(1e-10, 2 * (left_residual + right_residual) / gap))


def _report(response):
    return {
        "production_diagnostics": response["production_diagnostics"],
        "diagnostic_diagnostics": response["diagnostic_diagnostics"],
        "elapsed_seconds": response["elapsed_seconds"],
    }


def assert_case(mode, graph, dims, baseline, candidate, reference_values=None):
    """Assert one bitwise or subspace comparison and return its measurement report."""
    if mode == "bitwise":
        return _bitwise(baseline, candidate)
    if mode != "subspace":
        raise ValueError(f"unknown comparison mode: {mode!r}")

    n = graph["n"]
    assert 0 < dims < n, "invalid fixture dimensions"
    _, _, b_diag_values, b_diag = _pairs(baseline, n, dims, "baseline")
    c_values, c_vectors, c_diag_values, c_diag = _pairs(candidate, n, dims, "candidate")
    reference = np.asarray(reference_values, dtype=np.float64)
    assert reference.ndim == 1 and dims <= len(reference) <= n - 1, (
        "invalid reference spectrum length"
    )
    assert np.isfinite(reference).all() and np.all(reference[:-1] >= reference[1:]), (
        "reference spectrum must be finite and descending"
    )
    boundary = reference[dims - 1]
    end = dims
    while end < len(reference) and abs(reference[end] - boundary) <= (
        EIGENGAP_CLUSTER * max(1.0, abs(boundary))
    ):
        end += 1
    assert end < len(reference) or len(reference) == n - 1, (
        "reference spectrum did not close boundary cluster"
    )
    assert baseline["cluster_end"] == end and candidate["cluster_end"] == end, (
        "diagnostic/reference cluster counts differ"
    )
    gap = float(abs(reference[end - 1] - reference[end])) if end < len(reference) else math.inf
    assert gap > 0, "outside-cluster gap must be positive"

    operator, trivial = symmetric_operator(graph)
    trivial = trivial / np.linalg.norm(trivial)
    nontrivial = np.abs(c_vectors.T @ trivial) < 1 - 1e-6
    assert np.count_nonzero(nontrivial) >= dims, "candidate has too few nontrivial production pairs"
    production = c_vectors[:, nontrivial][:, :dims]
    production_values = c_values[nontrivial][:dims]
    r_b = _residual(operator, b_diag_values, b_diag)
    r_c = _residual(operator, c_diag_values, c_diag)
    r_p = _residual(operator, production_values, production)
    assert np.isfinite([r_b, r_c, r_p]).all(), "non-finite residual"
    q_b, _ = np.linalg.qr(b_diag, mode="reduced")
    q_c, _ = np.linalg.qr(c_diag, mode="reduced")
    sin_angle = _spectral_norm(q_c - q_b @ (q_b.T @ q_c))
    containment = _spectral_norm(production - q_b @ (q_b.T @ production))
    bound = _bound(r_b, r_c, gap)
    production_bound = _bound(r_b, r_p, gap)
    assert math.isfinite(sin_angle) and sin_angle <= bound, (
        f"subspace sin angle {sin_angle} exceeds {bound}"
    )
    assert math.isfinite(containment) and containment <= production_bound, (
        f"production containment {containment} exceeds {production_bound}"
    )
    eigenvalue_error = float(
        np.max(np.abs(np.sort(b_diag_values)[::-1] - np.sort(c_diag_values)[::-1]))
    )
    assert eigenvalue_error <= 1e-9, f"eigenvalue error {eigenvalue_error} exceeds 1e-9"
    return {
        "mode": "subspace",
        "cluster_end": end,
        "gap": gap,
        "baseline_residual": r_b,
        "candidate_residual": r_c,
        "production_residual": r_p,
        "sin_angle": sin_angle,
        "angle": math.asin(min(1.0, sin_angle)),
        "angle_bound": bound,
        "production_containment": containment,
        "production_bound": production_bound,
        "eigenvalue_error": eigenvalue_error,
        "baseline": _report(baseline),
        "candidate": _report(candidate),
    }
