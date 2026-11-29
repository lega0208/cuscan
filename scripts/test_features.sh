#!/bin/bash
set -euo pipefail

echo '=== Runtime package build contracts ==='
for package in cuscan-common umap hdbscan cuscan-python; do
    cargo check -p "$package" --lib
    cargo check -p "$package" --lib --no-default-features
    cargo check -p "$package" --lib --no-default-features --features tracing
done

echo '=== Declared features, resolved backends, and dependency isolation ==='
python - <<'PY'
import json
import subprocess

def resolve(*features):
    metadata = json.loads(subprocess.check_output([
        'cargo', 'metadata', '--locked', '--format-version', '1', '--no-default-features', *features,
    ]))
    packages = {package['id']: package for package in metadata['packages']}
    members = {packages[id_]['name']: id_ for id_ in metadata['workspace_members']}
    nodes = {node['id']: node for node in metadata['resolve']['nodes']}
    return packages, members, nodes


def normal_dependencies(root, nodes):
    seen, pending = set(), [root]
    while pending:
        id_ = pending.pop()
        if id_ not in seen:
            seen.add(id_)
            pending.extend(
                dep['pkg'] for dep in nodes[id_]['deps']
                if any(kind['kind'] is None for kind in dep['dep_kinds'])
            )
    return seen - {root}


packages, members, nodes = resolve()
runtime = {'cuscan-common', 'umap', 'hdbscan', 'cuscan-python'}
for name in runtime:
    features = packages[members[name]]['features']
    assert not {'cpu', 'cuda'} & features.keys(), (name, features)
    deps = normal_dependencies(members[name], nodes)
    for dependency in ('burn', 'burn-cubecl', 'cubecl'):
        matches = [nodes[id_] for id_ in deps if packages[id_]['name'] == dependency]
        assert matches, (name, dependency)
        for node in matches:
            assert {'cpu', 'cuda'} <= set(node['features']), (name, dependency, node['features'])

for tracing in (False, True):
    if tracing:
        packages, members, nodes = resolve('--features', 'umap-core/tracing,hdbscan-core/tracing')
    for package in ('umap-core', 'hdbscan-core'):
        root = members[package]
        assert ('tracing' in nodes[root]['features']) == tracing, (package, tracing)
        deps = {packages[id_]['name'] for id_ in normal_dependencies(root, nodes)}
        forbidden = ('burn', 'cubecl', 'cudarc')
        if package == 'hdbscan-core':
            forbidden += ('faer', 'rand')
        else:
            forbidden += ('faer', 'gemm', 'pulp', 'nano-gemm')
        unexpected = {
            dep for dep in deps
            if any(dep == prefix or dep.startswith((prefix + '-', prefix + '_')) for prefix in forbidden)
        }
        assert not unexpected, (package, tracing, unexpected)

hdbscan_deps = {packages[id_]['name'] for id_ in normal_dependencies(members['hdbscan'], nodes)}
assert not {'umap', 'faer'} & hdbscan_deps, hdbscan_deps
PY

echo '=== Backend-free host crates ==='
for package in umap-core hdbscan-core; do
    cargo test -p "$package" --no-default-features
    cargo test -p "$package" --no-default-features --features tracing
done

echo '=== Standard CPU behavior ==='
for suite in test_standard_umap test_standard_dispatch test_standard_neighbors test_standard_serialization test_standard_ann test_standard_query test_standard_graph test_standard_layout test_standard_estimator test_standard_quality; do
    cargo test -p umap --test "$suite"
done

echo 'CUDA runtime lanes require usable hardware; run explicitly and report unavailable lanes as unverified.'
