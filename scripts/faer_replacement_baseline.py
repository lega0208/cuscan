"""Build and freeze P0 binaries without altering the user's manifest or lock."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path


def _command(*args, env=None):
    return subprocess.check_output(args, text=True, env=env)


def _save(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, sort_keys=True)
        output.write("\n")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def exclusive_faer_packages(metadata):
    packages = {package["id"]: package["name"] for package in metadata["packages"]}
    nodes = {node["id"]: node["deps"] for node in metadata["resolve"]["nodes"]}
    members = metadata["workspace_members"]
    core = next(member for member in members if packages[member] == "umap-core")
    faer = {edge["pkg"] for edge in nodes[core] if packages[edge["pkg"]] == "faer"}
    if len(faer) != 1:
        raise ValueError("expected exactly one umap-core → faer dependency")

    def reachable(remove_faer):
        seen = set()
        pending = list(members)
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            pending.extend(
                edge["pkg"]
                for edge in nodes[node]
                if not (remove_faer and node == core and edge["pkg"] in faer)
            )
        return seen

    return sorted(reachable(False) - reachable(True))


def freeze_baseline(root, expected_head):
    head = _command("git", "rev-parse", "HEAD").strip()
    expected = _command("git", "rev-parse", expected_head).strip()
    if head != expected:
        raise ValueError(f"baseline HEAD {head} does not match authorized {expected}")
    manifest = Path("Cargo.toml").read_bytes()
    if (
        "linalg"
        in tomllib.loads(manifest.decode())["workspace"]["dependencies"]["burn"]["features"]
    ):
        raise ValueError("authorized baseline must not enable Burn linalg directly")
    receipts, binaries, cold = (root / "p0", root / "bin/p0", root / "build-cold-p0")
    if any(path.exists() for path in (receipts, binaries, cold)):
        raise FileExistsError("P0 receipts already exist; use a new root")
    receipts.mkdir(parents=True)
    binaries.mkdir(parents=True)
    lock_path = Path("Cargo.lock")
    lock = lock_path.read_bytes()
    (receipts / "Cargo.lock").write_bytes(lock)
    diff = _command("git", "diff", "--", "Cargo.toml")
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    provenance = {
        "head": head,
        "status": _command("git", "status", "--short"),
        "manifest_diff": diff,
        "manifest_diff_sha256": _sha(diff.encode()),
        "manifest_sha256": _sha(manifest),
        "lock_before_sha256": _sha(lock),
        "rustc": _command("rustc", "-Vv"),
        "cargo_config_sha256": _sha(Path(".cargo/config.toml").read_bytes()),
        "environment": {
            key: value
            for key, value in os.environ.items()
            if key == "RUSTFLAGS"
            or (
                key.startswith("CARGO_")
                and not any(
                    secret in key for secret in ("TOKEN", "PASSWORD", "CREDENTIAL", "SECRET")
                )
            )
        },
        "nproc": int(_command("nproc")),
        "cpu_model": cpu,
        "rayon_num_threads_unset": "RAYON_NUM_THREADS" not in os.environ,
    }

    def build(name, *command, env=None):
        with (
            (receipts / f"{name}.stdout").open("x") as stdout,
            (receipts / f"{name}.stderr").open("x") as stderr,
        ):
            subprocess.run(command, check=True, env=env, stdout=stdout, stderr=stderr)
        if lock_path.read_bytes() != lock or Path("Cargo.toml").read_bytes() != manifest:
            raise ValueError(f"protected Cargo.lock or Cargo.toml changed during {name}")
        return (receipts / f"{name}.stdout").read_text()

    runner_output = build(
        "runner-build",
        "cargo",
        "test",
        "--locked",
        "-p",
        "umap-core",
        "--release",
        "--no-default-features",
        "--features",
        "tracing",
        "--lib",
        "--no-run",
        "--message-format=json",
    )
    provenance["lock_after_first_build_sha256"] = _sha(lock_path.read_bytes())
    metadata = json.loads(
        build("metadata", "cargo", "metadata", "--locked", "--format-version", "1", "--offline")
    )
    _save(receipts / "metadata.json", metadata)
    _save(receipts / "faer_closure.json", exclusive_faer_packages(metadata))
    objects = [json.loads(line) for line in runner_output.splitlines()]
    (runner,) = [
        item["executable"]
        for item in objects
        if item.get("reason") == "compiler-artifact"
        and item["target"]["name"] == "umap_core"
        and item.get("executable")
    ]
    shutil.copy2(runner, binaries / "runner")
    build(
        "profile-build",
        "cargo",
        "build",
        "--locked",
        "--release",
        "-p",
        "umap",
        "--features",
        "tracing",
        "--example",
        "profile_standard_stages",
    )
    target = Path(metadata["target_directory"])
    shutil.copy2(target / "release/examples/profile_standard_stages", binaries / "profile")
    build(
        "cold-build",
        "cargo",
        "build",
        "--locked",
        "--release",
        "-p",
        "umap-core",
        "--timings",
        env={**os.environ, "CARGO_TARGET_DIR": str(cold.resolve())},
    )
    provenance["binary_sha256"] = {
        name: _sha((binaries / name).read_bytes()) for name in ("runner", "profile")
    }
    _save(receipts / "provenance.json", provenance)
