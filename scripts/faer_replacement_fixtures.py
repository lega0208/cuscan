"""Generate the immutable graph and wide-data inputs for the faer replacement gates."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

_ROOT = Path(__file__).resolve().parent.parent
_DATA = _ROOT / "data" / "umap06"
_INPUTS = (
    ("mix_50k", 50000, 32, 15),
    ("curve_20k", 20000, 32, 15),
    ("digits", 1497, 64, 15),
    ("blobs_1k", 1000, 32, 5),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _components(graph):
    """Return canonical directed edges and components in deterministic order."""
    graph = graph.tocoo()
    if graph.shape[0] != graph.shape[1]:
        raise ValueError("graph must be square")
    keep = (graph.row != graph.col) & (graph.data != 0)
    rows, cols, weights = graph.row[keep], graph.col[keep], graph.data[keep]
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("graph weights must be finite and positive")
    weights = np.asarray(weights, dtype=np.float32)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("graph weights must remain finite and positive in f32")
    order = np.lexsort((cols, rows))
    rows, cols, weights = rows[order], cols[order], weights[order]
    adjacency = coo_matrix((weights, (rows, cols)), shape=graph.shape)
    count, labels = connected_components(adjacency, directed=False)
    vertices = [np.flatnonzero(labels == label) for label in range(count)]
    vertices.sort(key=lambda ids: (-len(ids), int(ids[0])))
    return rows, cols, weights, vertices


def _component_graph(graph, all_large=False):
    rows, cols, weights, components = _components(graph)
    selected = [ids for ids in components if len(ids) > 70] if all_large else components[:1]
    if not selected:
        raise ValueError("graph has no qualifying component")
    result = []
    for ids in selected:
        remap = np.full(graph.shape[0], -1, dtype=np.int64)
        remap[ids] = np.arange(len(ids), dtype=np.int64)
        mask = (remap[rows] >= 0) & (remap[cols] >= 0)
        result.append(
            {
                "n": len(ids),
                "heads": remap[rows[mask]],
                "tails": remap[cols[mask]],
                "weights": weights[mask],
                "retained_fraction": len(ids) / graph.shape[0],
                "min_vertex": int(ids[0]),
            }
        )
    return result


def _path(n, cycle=False):
    heads = np.arange(n if cycle else n - 1, dtype=np.int64)
    tails = (heads + 1) % n
    return coo_matrix((np.ones(len(heads), dtype=np.float32), (heads, tails)), shape=(n, n))


def _random_connected(n, seed):
    # A random weighted upper triangle plus a path guarantees connectivity.
    rng = np.random.default_rng(seed)
    rows, cols = np.triu_indices(n, 1)
    keep = (rng.random(len(rows)) < 0.1) | (cols == rows + 1)
    rows, cols = rows[keep], cols[keep]
    weights = rng.uniform(0.1, 1.0, size=len(rows)).astype(np.float32)
    return coo_matrix((weights, (rows, cols)), shape=(n, n))


def write_fixtures(out: Path) -> None:
    """Create a new fixture directory; never replace an existing receipt."""
    import umap.umap_

    out = Path(out)
    if not version("umap-learn").startswith("0.6."):
        raise ValueError("fixtures require umap-learn 0.6")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    source_manifest = _DATA / "manifest.json"
    with source_manifest.open(encoding="utf-8") as stream:
        source_records = json.load(stream)["fixtures"]
    provenance = {
        "versions": {
            name: version(name) for name in ("umap-learn", "pynndescent", "numpy", "scipy")
        },
        "inputs": {
            str(source_manifest): _sha256(source_manifest),
            str(Path(__file__).resolve()): _sha256(Path(__file__)),
        },
        "outputs": {},
        "graphs": {},
        "generation": {
            "fuzzy": {"random_state": 42, "metric": "euclidean", "compatibility_layout": True},
            "random_graphs": {
                "seed": 42,
                "edge_probability": 0.1,
                "weights": "uniform[0.1,1.0)",
                "connectivity": "path",
            },
            "wide50k": {
                "seed": 42,
                "clusters": 10,
                "center_stddev": 4,
                "point_stddev": 1,
                "cluster_assignment": "uniform random",
                "chunk_rows": 1000,
            },
        },
    }
    manifest = []

    def save(name, dims, graph, source):
        path = out / f"{name}.npz"
        with path.open("xb") as stream:
            np.savez(
                stream,
                n=graph["n"],
                heads=graph["heads"],
                tails=graph["tails"],
                weights=graph["weights"],
            )
        manifest.append({"name": name, "dims": dims})
        provenance["outputs"][path.name] = _sha256(path)
        provenance["graphs"][name] = {
            "n": graph["n"],
            "nnz": len(graph["weights"]),
            "retained_fraction": graph["retained_fraction"],
            "min_vertex": graph["min_vertex"],
            "source": source,
        }

    for name, rows, features, neighbors in _INPUTS:
        path = _DATA / name / "train.f32"
        record = source_records[name]["files"]["train.f32"]
        digest = _sha256(path)
        if (
            record["shape"] != [rows, features]
            or record["dtype"] != "<f4"
            or digest != record["sha256"]
        ):
            raise ValueError(f"input manifest mismatch: {path}")
        if path.stat().st_size != rows * features * 4:
            raise ValueError(f"input size mismatch: {path}")
        provenance["inputs"][str(path)] = digest
        data = np.memmap(path, dtype="<f4", mode="r", shape=(rows, features))
        graph, _, _ = umap.umap_.fuzzy_simplicial_set(
            data,
            n_neighbors=neighbors,
            random_state=42,
            metric="euclidean",
            compatibility_layout=True,
        )
        components = _component_graph(graph, all_large=name == "blobs_1k")
        if name == "blobs_1k":
            for index, component in enumerate(components):
                save(f"blobs1k-k5-c{index}", 2, component, str(path))
        else:
            prefix = {"mix_50k": "mix50k", "curve_20k": "curve20k", "digits": "digits"}[name]
            for dims in (2, 16, 40) if name == "mix_50k" else (2,):
                save(f"{prefix}-d{dims}", dims, components[0], str(path))

    for name, dims, graph in (
        ("cycle4096-d2", 2, _path(4096, cycle=True)),
        ("cycle256-d2", 2, _path(256, cycle=True)),
        ("cycle48-d2", 2, _path(48, cycle=True)),
        ("path48-d2", 2, _path(48)),
        ("dense140-d70", 70, _random_connected(140, 42)),
        ("sparse150-d70", 70, _random_connected(150, 42)),
    ):
        save(name, dims, _component_graph(graph)[0], "synthetic")

    rng = np.random.default_rng(42)
    centers = rng.normal(0, 4, size=(10, 784))
    wide = out / "wide50k.f32"
    with wide.open("xb") as stream:
        for _ in range(50):
            labels = rng.integers(0, 10, size=1000)
            points = centers[labels] + rng.normal(size=(1000, 784))
            np.asarray(points, dtype="<f4", order="C").tofile(stream)
    provenance["outputs"][wide.name] = _sha256(wide)
    manifest_path = out / "manifest.json"
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    provenance["outputs"][manifest_path.name] = _sha256(manifest_path)
    # The provenance file cannot include its own hash without a self-reference.
    with (out / "provenance.json").open("x", encoding="utf-8") as stream:
        json.dump(provenance, stream, indent=2, sort_keys=True)
        stream.write("\n")
