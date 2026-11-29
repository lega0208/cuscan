use crate::dense::{self, ColMat};
use crate::{Init, Result, UMAPConfig, UmapError};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::collections::VecDeque;

const RESIDUAL_TOLERANCE: f64 = 1.0e-6;
const ORTHOGONALITY_TOLERANCE: f64 = 1.0e-8;

fn check_host_array(rows: usize, columns: usize, element: usize, name: &'static str) -> Result<()> {
    let bytes = rows
        .checked_mul(columns)
        .and_then(|n| n.checked_mul(element))
        .ok_or(UmapError::Overflow(name))?;
    if bytes > isize::MAX as usize {
        return Err(UmapError::Capacity(format!(
            "{name} allocation requires {bytes} bytes"
        )));
    }
    Ok(())
}

fn reserved_vec<T>(capacity: usize, name: &'static str) -> Result<Vec<T>> {
    check_host_array(capacity, 1, size_of::<T>(), name)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(capacity)
        .map_err(|error| UmapError::Memory(format!("{name}: {error}")))?;
    Ok(result)
}

fn push_checked<T>(values: &mut Vec<T>, value: T, name: &'static str) -> Result<()> {
    values
        .try_reserve(1)
        .map_err(|error| UmapError::Memory(format!("{name}: {error}")))?;
    values.push(value);
    Ok(())
}

/// Bounds the always-possible dense and block spectral solver matrices.
/// Graph-dependent component and sparse-graph allocations are checked at their sources.
pub fn spectral_solver_buffers(
    n: usize,
    dimensions: usize,
    features: usize,
    edge_capacity: usize,
) -> Result<Vec<crate::modern_layout::LiveBuffer>> {
    use crate::modern_layout::{BufferLifetime, BufferSpace, LiveBuffer};
    let k = dimensions
        .checked_add(1)
        .ok_or(UmapError::Overflow("spectral mode count"))?;
    let width = 64usize.max(
        k.checked_mul(2)
            .ok_or(UmapError::Overflow("spectral max dimension"))?,
    );
    let dense_n = n.min(width);
    let matrix = |rows: usize, columns: usize| -> Result<usize> {
        check_host_array(rows, columns, size_of::<f64>(), "spectral matrix")?;
        rows.checked_mul(columns)
            .and_then(|v| v.checked_mul(size_of::<f64>()))
            .ok_or(UmapError::Overflow("spectral matrix bytes"))
    };
    let dense_bytes = dense_n
        .checked_mul(dense_n)
        .and_then(|count| count.checked_mul(size_of::<f64>()))
        .ok_or(UmapError::Overflow("spectral dense matrix bytes"))?;
    check_host_array(dense_n, dense_n, size_of::<f64>(), "spectral dense matrix")?;
    let scratch = dense::sym_eig_bytes(dense_n)?;
    let dense_basis_scratch = dense_n
        .checked_mul(size_of::<f64>())
        .ok_or(UmapError::Overflow("spectral dense basis scratch"))?;
    let projected = if n > width {
        width.min(n.saturating_sub(3))
    } else {
        0
    };
    let projected_scratch = dense::sym_eig_bytes(projected)?;
    check_host_array(scratch, 1, 1, "dense EVD scratch")?;
    check_host_array(projected_scratch, 1, 1, "projected EVD scratch")?;
    let bytes = |count: usize, element: usize| -> Result<usize> {
        check_host_array(count, 1, element, "spectral graph allocation")?;
        count
            .checked_mul(element)
            .ok_or(UmapError::Overflow("spectral graph bytes"))
    };
    let graph_edges = edge_capacity
        .checked_mul(2)
        .ok_or(UmapError::Overflow("spectral graph edges"))?;
    let component_capacity = n
        .checked_next_power_of_two()
        .ok_or(UmapError::Overflow("spectral component capacity"))?
        .max(4);
    let mode_capacity = width
        .checked_next_power_of_two()
        .ok_or(UmapError::Overflow("spectral mode capacity"))?
        .max(4);
    let offsets = n
        .checked_add(1)
        .ok_or(UmapError::Overflow("spectral graph offsets"))?;
    let centroid_edges = n
        .checked_mul(n)
        .ok_or(UmapError::Overflow("centroid graph edges"))?;
    let mut buffers = Vec::new();
    buffers
        .try_reserve_exact(32)
        .map_err(|error| UmapError::Memory(format!("spectral plan: {error}")))?;
    for (name, bytes, count) in [
        ("spectral dense matrices", dense_bytes, 1),
        ("spectral dense EVD scratch", scratch, 1),
        ("spectral dense basis scratch", dense_basis_scratch, 2),
        (
            "spectral block bases and Ritz vectors",
            if n > width { matrix(n, width)? } else { 0 },
            if n > width { 12 } else { 0 },
        ),
        (
            "spectral packed application buffers",
            if n > width {
                bytes(
                    n.checked_mul(projected)
                        .ok_or(UmapError::Overflow("spectral packed application"))?,
                    size_of::<f64>(),
                )?
            } else {
                0
            },
            if n > width { 2 } else { 0 },
        ),
        (
            "spectral projected matrices",
            if n > width { matrix(width, width)? } else { 0 },
            if n > width { 8 } else { 0 },
        ),
        ("spectral projected EVD scratch", projected_scratch, 1),
        (
            "spectral graph build order",
            bytes(edge_capacity, size_of::<usize>())?,
            1,
        ),
        (
            "spectral graph build columns",
            bytes(edge_capacity, size_of::<usize>())?,
            2,
        ),
        (
            "spectral graph build weights",
            bytes(edge_capacity, size_of::<f64>())?,
            2,
        ),
        (
            "spectral graph build offsets",
            bytes(offsets, size_of::<usize>())?,
            3,
        ),
        (
            "spectral graph raw weights",
            bytes(graph_edges, size_of::<f64>())?,
            2,
        ),
        ("spectral graph degrees", bytes(n, size_of::<f64>())?, 3),
        (
            "spectral graph CSR offsets",
            bytes(offsets, size_of::<usize>())?,
            3,
        ),
        (
            "spectral graph CSR columns",
            bytes(graph_edges, size_of::<usize>())?,
            2,
        ),
        (
            "spectral graph CSR values",
            bytes(graph_edges, size_of::<f64>())?,
            2,
        ),
        (
            "centroid CSR columns",
            bytes(centroid_edges, size_of::<usize>())?,
            1,
        ),
        (
            "centroid CSR values",
            bytes(centroid_edges, size_of::<f64>())?,
            1,
        ),
        (
            "centroid feature rows",
            bytes(features, size_of::<f64>())?,
            n,
        ),
        (
            "component and centroid row metadata",
            bytes(component_capacity, size_of::<Vec<usize>>())?,
            4,
        ),
        (
            "component vertex rows",
            bytes(component_capacity, size_of::<usize>())?,
            n,
        ),
        (
            "component queue and index arrays",
            bytes(component_capacity, size_of::<usize>())?,
            3,
        ),
        ("component seen flags", bytes(n, size_of::<bool>())?, 1),
        (
            "component centers",
            bytes(dimensions, size_of::<f64>())?,
            n.checked_mul(2)
                .ok_or(UmapError::Overflow("spectral component centers"))?,
        ),
        (
            "spectral mode vectors",
            bytes(n, size_of::<f64>())?,
            width
                .checked_mul(4)
                .ok_or(UmapError::Overflow("spectral mode vectors"))?,
        ),
        (
            "spectral eigenpair metadata",
            bytes(mode_capacity, size_of::<(f64, Vec<f64>)>())?,
            4,
        ),
        (
            "spectral mode metadata",
            bytes(mode_capacity, size_of::<Vec<f64>>())?,
            4,
        ),
        (
            "spectral scalar work vectors",
            bytes(n.max(mode_capacity), size_of::<f64>())?,
            12,
        ),
        (
            "spectral embedding",
            bytes(
                n.checked_mul(dimensions)
                    .ok_or(UmapError::Overflow("spectral embedding"))?,
                size_of::<f32>(),
            )?,
            1,
        ),
    ] {
        buffers.push(LiveBuffer {
            name,
            space: BufferSpace::Host,
            lifetime: BufferLifetime::RepeatedBuild(count),
            bytes,
        });
    }
    Ok(buffers)
}

#[path = "block_spectral.rs"]
mod block_spectral;

/// Construct the initialization embedding in row-major order.
///
/// Pass an explicit [`Init::Random`] or [`Init::Spectral`] to this host helper.
/// Default-config fits go through `UMAP::fit`, which drives recursive initialization.
///
/// The sparse graph is interpreted as weighted undirected affinity. If an edge
/// is supplied in both directions, the larger accumulated directed weight is
/// used, matching the symmetric graph expected by spectral initialization.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(
        skip_all,
        fields(
            rows = data.len(),
            edges = heads.len(),
            components = config.n_components,
            method = ?config.init,
        )
    )
)]
pub fn initialize(
    data: &[Vec<f32>],
    heads: &[usize],
    tails: &[usize],
    weights: &[f32],
    config: &UMAPConfig,
    seed: u64,
) -> Result<Vec<f32>> {
    config.validate()?;
    let (n, features) = crate::validate_input(data, None)?;
    crate::init_rescale::check_extents(n, config.n_components, heads.len(), config.init_rescale)?;
    validate_edges(n, heads, tails, weights)?;
    if n == 1 {
        let output_size = n
            .checked_mul(config.n_components)
            .ok_or(UmapError::Overflow("embedding shape"))?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(output_size)
            .map_err(|e| UmapError::Memory(e.to_string()))?;
        output.resize(output_size, 0.0);
        return Ok(output);
    }
    let mut rng = StdRng::seed_from_u64(seed);

    let mut embedding = match config.init {
        Init::Random => random_embedding(n, config.n_components, &mut rng)?,
        Init::Spectral => {
            let _ = spectral_solver_buffers(n, config.n_components, features, heads.len())?;
            let graph = SparseGraph::from_edges(n, heads, tails, weights)?;
            spectral_embedding(data, &graph, config.n_components, &mut rng)?
        }
        Init::Recursive | Init::Auto => {
            return Err(UmapError::InvalidConfig(
                "recursive initialization requires the fit layout driver".into(),
            ));
        }
    };
    if config.init == Init::Spectral {
        modern_spectral_scale(&mut embedding, &mut rng)?;
    }
    crate::init_rescale::rescale(
        &mut embedding,
        n,
        config.n_components,
        heads,
        tails,
        weights,
        config,
    )?;
    Ok(embedding)
}

fn validate_edges(n: usize, heads: &[usize], tails: &[usize], weights: &[f32]) -> Result<()> {
    if heads.len() != tails.len() || heads.len() != weights.len() {
        return Err(UmapError::InvalidInput(
            "graph COO arrays have different lengths".into(),
        ));
    }
    for (edge, ((&head, &tail), &weight)) in heads.iter().zip(tails).zip(weights).enumerate() {
        if head >= n || tail >= n || head == tail {
            return Err(UmapError::InvalidInput(format!(
                "graph edge {edge} has invalid endpoints ({head}, {tail}) for {n} rows"
            )));
        }
        if !weight.is_finite() || weight <= 0.0 {
            return Err(UmapError::InvalidInput(format!(
                "graph edge {edge} has invalid weight {weight}"
            )));
        }
    }
    Ok(())
}

#[derive(Debug)]
struct SparseGraph {
    weights: Vec<f64>,
    degrees: Vec<f64>,
    normalized: NormalizedCsr,
}

#[derive(Debug)]
struct NormalizedCsr {
    row_offsets: Vec<usize>,
    columns: Vec<usize>,
    values: Vec<f64>,
}

impl NormalizedCsr {
    fn from_csr(
        row_offsets: Vec<usize>,
        columns: Vec<usize>,
        weights: &[f64],
        degrees: &[f64],
    ) -> Result<Self> {
        let mut values = reserved_vec(columns.len(), "spectral CSR values")?;
        for i in 0..degrees.len() {
            let range = row_offsets[i]..row_offsets[i + 1];
            if !degrees[i].is_finite() || (degrees[i] <= 0.0 && !range.is_empty()) {
                return Err(numerical("spectral graph has a zero or non-finite degree"));
            }
            for edge in range {
                let j = columns[edge];
                let weight = weights[edge];
                let normalized = weight / (degrees[i].sqrt() * degrees[j].sqrt());
                if !weight.is_finite()
                    || weight <= 0.0
                    || !normalized.is_finite()
                    || normalized <= 0.0
                {
                    return Err(numerical(
                        "spectral graph has an invalid normalized edge weight",
                    ));
                }
                values.push(normalized);
            }
        }
        Ok(Self {
            row_offsets,
            columns,
            values,
        })
    }

    fn shifted_apply(&self, x: &[f64], out: &mut [f64]) {
        for i in 0..x.len() {
            let mut value = x[i];
            for edge in self.row_offsets[i]..self.row_offsets[i + 1] {
                value += self.values[edge] * x[self.columns[edge]];
            }
            out[i] = value;
        }
    }
}

impl SparseGraph {
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "spectral_graph_build", skip_all, fields(n))
    )]
    fn from_edges(n: usize, heads: &[usize], tails: &[usize], weights: &[f32]) -> Result<Self> {
        if heads.len() != tails.len() || heads.len() != weights.len() {
            return Err(UmapError::InvalidInput(
                "spectral graph COO arrays have different lengths".into(),
            ));
        }
        for (edge, ((&head, &tail), &weight)) in heads.iter().zip(tails).zip(weights).enumerate() {
            if head >= n || tail >= n || head == tail {
                return Err(UmapError::InvalidInput(format!(
                    "spectral graph edge {edge} has invalid endpoints ({head}, {tail}) for {n} rows"
                )));
            }
            if !weight.is_finite() || weight <= 0.0 {
                return Err(UmapError::InvalidInput(format!(
                    "spectral graph edge {edge} has invalid weight {weight}"
                )));
            }
        }
        let e = heads.len();
        let offsets_len = n
            .checked_add(1)
            .ok_or(UmapError::Overflow("spectral graph offsets"))?;
        let edge_bound = e
            .checked_mul(2)
            .ok_or(UmapError::Overflow("spectral graph edges"))?;
        let mut counts = reserved_vec(offsets_len, "spectral graph build offsets")?;
        counts.resize(offsets_len, 0usize);
        for &tail in tails {
            counts[tail + 1] += 1;
        }
        for i in 0..n {
            counts[i + 1] += counts[i];
        }
        let mut order = reserved_vec(e, "spectral graph build order")?;
        order.resize(e, 0usize);
        for (edge, &tail) in tails.iter().enumerate() {
            order[counts[tail]] = edge;
            counts[tail] += 1;
        }
        let mut dir_offsets = reserved_vec(offsets_len, "spectral graph build offsets")?;
        dir_offsets.resize(offsets_len, 0usize);
        for &head in heads {
            dir_offsets[head + 1] += 1;
        }
        for i in 0..n {
            dir_offsets[i + 1] += dir_offsets[i];
        }
        counts[..n].copy_from_slice(&dir_offsets[..n]);
        let mut dir_cols = reserved_vec(e, "spectral graph build columns")?;
        dir_cols.resize(e, 0usize);
        let mut dir_w = reserved_vec(e, "spectral graph build weights")?;
        dir_w.resize(e, 0.0f64);
        for edge in order {
            let pos = counts[heads[edge]];
            counts[heads[edge]] += 1;
            dir_cols[pos] = tails[edge];
            dir_w[pos] = f64::from(weights[edge]);
        }
        let mut end = 0;
        let mut old_start = 0;
        for row in 0..n {
            let old_end = dir_offsets[row + 1];
            dir_offsets[row] = end;
            let mut pos = old_start;
            while pos < old_end {
                let col = dir_cols[pos];
                let mut weight = dir_w[pos];
                pos += 1;
                while pos < old_end && dir_cols[pos] == col {
                    weight += dir_w[pos];
                    pos += 1;
                }
                dir_cols[end] = col;
                dir_w[end] = weight;
                end += 1;
            }
            old_start = old_end;
        }
        dir_offsets[n] = end;
        let mut in_offsets = reserved_vec(offsets_len, "spectral graph build offsets")?;
        in_offsets.resize(offsets_len, 0usize);
        for &col in &dir_cols[..end] {
            in_offsets[col + 1] += 1;
        }
        for i in 0..n {
            in_offsets[i + 1] += in_offsets[i];
        }
        counts[..n].copy_from_slice(&in_offsets[..n]);
        let mut in_cols = reserved_vec(end, "spectral graph build columns")?;
        in_cols.resize(end, 0usize);
        let mut in_w = reserved_vec(end, "spectral graph build weights")?;
        in_w.resize(end, 0.0f64);
        for row in 0..n {
            for pos in dir_offsets[row]..dir_offsets[row + 1] {
                let col = dir_cols[pos];
                let dest = counts[col];
                counts[col] += 1;
                in_cols[dest] = row;
                in_w[dest] = dir_w[pos];
            }
        }
        let mut row_offsets = reserved_vec(offsets_len, "spectral CSR offsets")?;
        let mut columns = reserved_vec(edge_bound, "spectral CSR columns")?;
        let mut raw = reserved_vec(edge_bound, "spectral graph raw weights")?;
        row_offsets.push(0);
        for row in 0..n {
            let (mut a, a_end) = (dir_offsets[row], dir_offsets[row + 1]);
            let (mut b, b_end) = (in_offsets[row], in_offsets[row + 1]);
            while a < a_end || b < b_end {
                let out_col = if a < a_end { dir_cols[a] } else { usize::MAX };
                let in_col = if b < b_end { in_cols[b] } else { usize::MAX };
                let col = out_col.min(in_col);
                let mut weight = 0.0f64;
                if out_col == col {
                    weight = dir_w[a];
                    a += 1;
                }
                if in_col == col {
                    weight = weight.max(in_w[b]);
                    b += 1;
                }
                columns.push(col);
                raw.push(weight);
            }
            row_offsets.push(columns.len());
        }
        drop((
            counts,
            dir_offsets,
            dir_cols,
            dir_w,
            in_offsets,
            in_cols,
            in_w,
        ));
        Self::from_csr(
            row_offsets,
            columns,
            raw,
            "spectral graph degree overflowed",
        )
    }

    fn from_csr(
        row_offsets: Vec<usize>,
        columns: Vec<usize>,
        weights: Vec<f64>,
        overflow: &'static str,
    ) -> Result<Self> {
        let mut degrees = reserved_vec(row_offsets.len() - 1, "spectral graph degrees")?;
        for row in 0..row_offsets.len() - 1 {
            degrees.push(
                weights[row_offsets[row]..row_offsets[row + 1]]
                    .iter()
                    .copied()
                    .sum::<f64>(),
            );
        }
        if degrees.iter().any(|degree| !degree.is_finite()) {
            return Err(numerical(overflow));
        }
        let normalized = NormalizedCsr::from_csr(row_offsets, columns, &weights, &degrees)?;
        Ok(Self {
            weights,
            degrees,
            normalized,
        })
    }

    fn n(&self) -> usize {
        self.degrees.len()
    }

    fn shifted_apply(&self, x: &[f64], out: &mut [f64]) {
        self.normalized.shifted_apply(x, out);
    }

    fn components(&self) -> Result<Vec<Vec<usize>>> {
        let mut seen = reserved_vec(self.n(), "spectral component flags")?;
        seen.resize(self.n(), false);
        let mut components = Vec::new();
        for start in 0..self.n() {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            let mut queue = VecDeque::new();
            queue
                .try_reserve(1)
                .map_err(|error| UmapError::Memory(format!("spectral component queue: {error}")))?;
            queue.push_back(start);
            let mut component = Vec::new();
            while let Some(vertex) = queue.pop_front() {
                push_checked(&mut component, vertex, "spectral component vertices")?;
                for &neighbor in &self.normalized.columns
                    [self.normalized.row_offsets[vertex]..self.normalized.row_offsets[vertex + 1]]
                {
                    if !seen[neighbor] {
                        seen[neighbor] = true;
                        queue.try_reserve(1).map_err(|error| {
                            UmapError::Memory(format!("spectral component queue: {error}"))
                        })?;
                        queue.push_back(neighbor);
                    }
                }
            }
            component.sort_unstable();
            push_checked(&mut components, component, "spectral components")?;
        }
        Ok(components)
    }

    fn induced(&self, vertices: &[usize]) -> Result<Self> {
        let mut local = reserved_vec(self.n(), "spectral local index")?;
        local.resize(self.n(), usize::MAX);
        for (index, &vertex) in vertices.iter().enumerate() {
            local[vertex] = index;
        }
        debug_assert!(vertices.windows(2).all(|pair| pair[0] < pair[1]));
        let mut count = 0usize;
        for &vertex in vertices {
            for &neighbor in &self.normalized.columns
                [self.normalized.row_offsets[vertex]..self.normalized.row_offsets[vertex + 1]]
            {
                if local[neighbor] != usize::MAX {
                    count += 1;
                }
            }
        }
        let offsets_len = vertices
            .len()
            .checked_add(1)
            .ok_or(UmapError::Overflow("induced graph offsets"))?;
        let mut offsets = reserved_vec(offsets_len, "induced graph offsets")?;
        let mut columns = reserved_vec(count, "induced graph columns")?;
        let mut weights = reserved_vec(count, "induced graph weights")?;
        offsets.push(0);
        for &vertex in vertices {
            for edge in self.normalized.row_offsets[vertex]..self.normalized.row_offsets[vertex + 1]
            {
                let mapped = local[self.normalized.columns[edge]];
                if mapped != usize::MAX {
                    columns.push(mapped);
                    weights.push(self.weights[edge]);
                }
            }
            offsets.push(columns.len());
        }
        Self::from_csr(offsets, columns, weights, "induced graph degree overflowed")
    }
}

#[derive(Debug)]
struct CentroidGraph {
    centroids: Vec<Vec<f64>>,
    degrees: Vec<f64>,
    normalized: NormalizedCsr,
}

impl CentroidGraph {
    fn new(data: &[Vec<f32>], components: &[Vec<usize>], dimensions: usize) -> Result<Self> {
        let n_features = data[0].len();
        let mut centroids = reserved_vec(components.len(), "spectral centroids")?;
        for component in components {
            let mut centroid = reserved_vec(n_features, "spectral centroid features")?;
            centroid.extend((0..n_features).map(|feature| {
                component
                    .iter()
                    .map(|&vertex| f64::from(data[vertex][feature]))
                    .sum::<f64>()
                    / component.len() as f64
            }));
            centroids.push(centroid);
        }
        let mut degrees = reserved_vec(components.len(), "centroid degrees")?;
        degrees.resize(components.len(), 0.0);
        for i in 0..components.len() {
            for j in 0..components.len() {
                degrees[i] += centroid_affinity(&centroids[i], &centroids[j]);
            }
        }
        if degrees
            .iter()
            .any(|degree| !degree.is_finite() || *degree <= 0.0)
        {
            return Err(numerical("component-centroid affinity has invalid degree"));
        }
        let m = components.len();
        if m > 1 {
            let mut isolated = 0usize;
            let mut first = None;
            let mut min_sq = f64::INFINITY;
            for i in 0..m {
                let mut linked = false;
                let mut row_min_sq = f64::INFINITY;
                for j in 0..m {
                    if i == j {
                        continue;
                    }
                    let squared_distance = centroid_squared_distance(&centroids[i], &centroids[j]);
                    row_min_sq = row_min_sq.min(squared_distance);
                    linked |= (-squared_distance).exp() != 0.0;
                }
                if !linked {
                    // Only isolated rows: linked pairs never underflow.
                    min_sq = min_sq.min(row_min_sq);
                    isolated += 1;
                    first.get_or_insert(i);
                }
            }
            if let Some(first) = first {
                return Err(numerical(format!(
                    "spectral initialization failed: the k-NN graph has {m} connected components (more than 2 * n_components = {}), so components are placed by a spectral layout of centroid affinities exp(-squared distance); {isolated} of {m} components (first: component {first}, {} rows) have zero affinity to every other component because their smallest squared centroid distance is {min_sq:.3e}, which underflows exp. umap-learn 0.6.0 would only warn and place these components arbitrarily; cuscan rejects the fit. Use init=\"random\", increase n_neighbors so the graph connects, or scale the features so cluster centroids are closer.",
                    2 * dimensions,
                    components[first].len(),
                )));
            }
        }
        let n = components.len();
        let capacity = n
            .checked_mul(n)
            .ok_or(UmapError::Overflow("centroid affinity matrix"))?;
        check_host_array(capacity, 1, size_of::<usize>(), "centroid affinity columns")?;
        check_host_array(capacity, 1, size_of::<f64>(), "centroid affinity values")?;
        let offset_count = n
            .checked_add(1)
            .ok_or(UmapError::Overflow("centroid CSR offsets"))?;
        let mut row_offsets = reserved_vec(offset_count, "centroid CSR offsets")?;
        let mut columns = reserved_vec(capacity, "centroid affinity columns")?;
        let mut values = reserved_vec(capacity, "centroid affinity values")?;
        row_offsets.push(0);
        for i in 0..n {
            for j in 0..n {
                let value = centroid_affinity(&centroids[i], &centroids[j])
                    / (degrees[i].sqrt() * degrees[j].sqrt());
                if !value.is_finite() || value < 0.0 {
                    return Err(numerical(
                        "component-centroid affinity has invalid normalized weight",
                    ));
                }
                if value == 0.0 {
                    continue;
                }
                columns.push(j);
                values.push(value);
            }
            row_offsets.push(columns.len());
        }
        Ok(Self {
            centroids,
            degrees,
            normalized: NormalizedCsr {
                row_offsets,
                columns,
                values,
            },
        })
    }

    fn n(&self) -> usize {
        self.centroids.len()
    }

    fn shifted_apply(&self, x: &[f64], out: &mut [f64]) {
        self.normalized.shifted_apply(x, out);
    }
}

fn centroid_squared_distance(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| (a - b).powi(2))
        .sum::<f64>()
}

fn centroid_affinity(left: &[f64], right: &[f64]) -> f64 {
    (-centroid_squared_distance(left, right)).exp()
}

#[derive(Clone, Copy, Debug)]
enum BaseOperator<'a> {
    Sparse(&'a SparseGraph),
    Centroids(&'a CentroidGraph),
}

impl BaseOperator<'_> {
    fn n(&self) -> usize {
        match self {
            Self::Sparse(graph) => graph.n(),
            Self::Centroids(graph) => graph.n(),
        }
    }

    fn shifted_apply(&self, x: &[f64], out: &mut [f64]) {
        match self {
            Self::Sparse(graph) => graph.shifted_apply(x, out),
            Self::Centroids(graph) => graph.shifted_apply(x, out),
        }
    }

    fn degrees(&self) -> &[f64] {
        match self {
            Self::Sparse(graph) => &graph.degrees,
            Self::Centroids(graph) => &graph.degrees,
        }
    }
}

#[cfg_attr(
    feature = "tracing",
    tracing::instrument(skip_all, fields(rows = graph.n(), dimensions))
)]
fn spectral_embedding(
    data: &[Vec<f32>],
    graph: &SparseGraph,
    dimensions: usize,
    rng: &mut StdRng,
) -> Result<Vec<f32>> {
    let components = graph.components()?;
    if components.len() == 1 {
        if graph.n()
            <= dimensions
                .checked_add(1)
                .ok_or(UmapError::Overflow("spectral mode count"))?
        {
            return Err(numerical(format!(
                "connected graph with {} vertices cannot provide {} spectral dimensions; spectral initialization needs at least n_components + 2 samples, use random initialization",
                graph.n(),
                dimensions
            )));
        }
        let modes = modes_with_source_fallback(
            BaseOperator::Sparse(graph),
            dimensions,
            rng,
            "connected graph",
        )?;
        let output_size = graph
            .n()
            .checked_mul(dimensions)
            .ok_or(UmapError::Overflow("embedding shape"))?;
        let mut embedding = reserved_vec(output_size, "spectral embedding")?;
        embedding.resize(output_size, 0.0);
        for row in 0..graph.n() {
            for dim in 0..dimensions {
                embedding[row * dimensions + dim] = modes[dim][row] as f32;
            }
        }
        return Ok(embedding);
    }

    let twice_dimensions = dimensions
        .checked_mul(2)
        .ok_or(UmapError::Overflow("component threshold"))?;
    let centers = if components.len() <= twice_dimensions {
        signed_axis_centers(components.len(), dimensions)
    } else {
        centroid_layout(data, &components, dimensions, rng)?
    };
    let output_size = graph
        .n()
        .checked_mul(dimensions)
        .ok_or(UmapError::Overflow("embedding shape"))?;
    let mut output = reserved_vec(output_size, "spectral embedding")?;
    output.resize(output_size, 0.0_f32);
    for (component_index, vertices) in components.iter().enumerate() {
        let center = &centers[component_index];
        let radius = nearest_center_distance(component_index, &centers)? / 2.0;
        let small_component_threshold = dimensions
            .checked_mul(2)
            .ok_or(UmapError::Overflow("component threshold"))?;
        let small_dimension_threshold = dimensions
            .checked_add(1)
            .ok_or(UmapError::Overflow("component threshold"))?;
        if vertices.len() < small_component_threshold || vertices.len() <= small_dimension_threshold
        {
            for &vertex in vertices {
                for dim in 0..dimensions {
                    output[vertex * dimensions + dim] =
                        (center[dim] + rng.random_range(-radius..radius)) as f32;
                }
            }
        } else {
            let local_graph = graph.induced(vertices)?;
            let modes = modes_with_source_fallback(
                BaseOperator::Sparse(&local_graph),
                dimensions,
                rng,
                "disconnected component",
            )?;
            let max_abs = modes
                .iter()
                .flat_map(|mode| mode.iter())
                .map(|value| value.abs())
                .fold(0.0_f64, f64::max);
            if !max_abs.is_finite() || max_abs == 0.0 {
                return Err(numerical(format!(
                    "component {component_index} spectral embedding has zero or non-finite span"
                )));
            }
            let expansion = radius / max_abs;
            for (local_row, &vertex) in vertices.iter().enumerate() {
                for dim in 0..dimensions {
                    output[vertex * dimensions + dim] =
                        (center[dim] + expansion * modes[dim][local_row]) as f32;
                }
            }
        }
    }
    Ok(output)
}

fn signed_axis_centers(count: usize, dimensions: usize) -> Vec<Vec<f64>> {
    let axes = count.div_ceil(2);
    (0..count)
        .map(|index| {
            let axis = index % axes;
            let sign = if index < axes { 1.0 } else { -1.0 };
            let mut center = vec![0.0; dimensions];
            center[axis] = sign;
            center
        })
        .collect()
}

fn nearest_center_distance(index: usize, centers: &[Vec<f64>]) -> Result<f64> {
    let nearest = centers
        .iter()
        .enumerate()
        .filter(|(other, _)| *other != index)
        .map(|(_, center)| {
            centers[index]
                .iter()
                .zip(center)
                .map(|(&a, &b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .filter(|distance| *distance > 0.0 && distance.is_finite())
        .fold(f64::INFINITY, f64::min);
    if !nearest.is_finite() {
        return Err(numerical(format!(
            "component {index} has no distinct finite neighboring component center"
        )));
    }
    Ok(nearest)
}

fn centroid_layout(
    data: &[Vec<f32>],
    components: &[Vec<usize>],
    dimensions: usize,
    rng: &mut StdRng,
) -> Result<Vec<Vec<f64>>> {
    let centroid_graph = CentroidGraph::new(data, components, dimensions)?;
    let laplacian_modes = modes_with_source_fallback(
        BaseOperator::Centroids(&centroid_graph),
        dimensions,
        rng,
        "component centroid affinity",
    )?;
    let mut layout = vec![vec![0.0; dimensions]; components.len()];
    for component in 0..components.len() {
        for dim in 0..dimensions {
            layout[component][dim] = laplacian_modes[dim][component];
        }
    }
    let max_value = layout
        .iter()
        .flatten()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_value.is_finite() || max_value == 0.0 {
        return Err(numerical(
            "centroid spectral layout has zero or non-finite maximum",
        ));
    }
    for value in layout.iter_mut().flatten() {
        *value /= max_value;
    }
    Ok(layout)
}

fn top_nontrivial_modes(
    base: BaseOperator<'_>,
    dimensions: usize,
    rng: &mut StdRng,
) -> Result<Vec<Vec<f64>>> {
    solve_spectral(base, dimensions, rng).map(|solution| solution.modes)
}

fn dense_modes(base: BaseOperator<'_>, n: usize) -> Result<(Vec<f64>, ColMat)> {
    let mut operator = ColMat::try_zeros(n, n, "dense spectral matrix")?;
    let mut basis = reserved_vec(n, "dense spectral basis scratch")?;
    basis.resize(n, 0.0);
    let mut applied = reserved_vec(n, "dense spectral basis scratch")?;
    applied.resize(n, 0.0);
    for col in 0..n {
        basis.fill(0.0);
        basis[col] = 1.0;
        base.shifted_apply(&basis, &mut applied);
        for row in 0..n {
            operator[(row, col)] = applied[row];
        }
    }
    let mut eig = dense::sym_eig(operator.as_ref()).map_err(|error| match error {
        UmapError::Numerical(message) => {
            UmapError::Numerical(format!("dense symmetric eigensolver failed: {message}"))
        }
        error => error,
    })?;
    // Centroid scaling requires a nonzero signed maximum. Orient only modes
    // whose support is entirely nonpositive; ordinary modes need no sign rule.
    if matches!(base, BaseOperator::Centroids(_)) {
        for col in 0..n {
            let vector = eig.vectors.col_mut(col);
            if vector.iter().all(|&value| value <= 0.0) {
                for value in vector {
                    *value = -*value;
                }
            }
        }
    }
    Ok((eig.values, eig.vectors))
}

struct SpectralSolution {
    modes: Vec<Vec<f64>>,
    #[cfg(all(test, feature = "tracing"))]
    diagnostics: Option<block_spectral::Diagnostics>,
    #[cfg(all(test, feature = "tracing"))]
    eigenvalues: Vec<f64>,
    #[cfg(all(test, feature = "tracing"))]
    eigenvectors: Vec<Vec<f64>>,
    #[cfg(all(test, feature = "tracing"))]
    raw_eigenvalues: Vec<f64>,
    #[cfg(all(test, feature = "tracing"))]
    raw_eigenvectors: Vec<Vec<f64>>,
    #[cfg(all(test, feature = "tracing"))]
    n_converged: usize,
    #[cfg(all(test, feature = "tracing"))]
    max_dim: usize,
    #[cfg(all(test, feature = "tracing"))]
    max_residual: f64,
    #[cfg(all(test, feature = "tracing"))]
    orthogonality: f64,
    #[cfg(all(test, feature = "tracing"))]
    dense: bool,
    #[cfg(all(test, feature = "tracing"))]
    requested: usize,
}

fn solve_spectral(
    base: BaseOperator<'_>,
    dimensions: usize,
    rng: &mut StdRng,
) -> Result<SpectralSolution> {
    let n = base.n();
    let k = dimensions
        .checked_add(1)
        .ok_or(UmapError::Overflow("spectral mode count"))?;
    if n < 2 || k > n - 1 {
        return Err(numerical(format!(
            "spectral graph with {n} vertices cannot provide {k} requested eigenpairs"
        )));
    }
    if base
        .degrees()
        .iter()
        .any(|degree| !degree.is_finite() || *degree <= 0.0)
    {
        return Err(numerical("spectral graph has a zero or non-finite degree"));
    }
    let m = 64_usize.max(
        k.checked_mul(2)
            .ok_or(UmapError::Overflow("spectral max dimension"))?,
    );
    let cutoff = 64_usize.max(k * 2).max(m);
    let dense = n <= cutoff;
    let max_dim = m;
    if dense {
        check_host_array(n, n, size_of::<f64>(), "dense spectral matrix")?;
    } else {
        check_host_array(n, k, size_of::<f64>(), "spectral eigenvectors")?;
        block_spectral::check_buffer_extents(n, max_dim)?;
    }
    #[cfg(all(test, feature = "tracing"))]
    let mut diagnostics = None;
    let (mut pairs, n_converged) = if dense {
        let (values, vectors) = dense_modes(base, n)?;
        let pairs = values
            .into_iter()
            .enumerate()
            .map(|(index, value)| (value, vectors.col(index).to_vec()))
            .collect::<Vec<_>>();
        (pairs, n)
    } else {
        if max_dim >= n {
            return Err(numerical(
                "sparse spectral block dimension must be smaller than n",
            ));
        }
        let solution = block_spectral::solve(base, k, max_dim, rng)?;
        convergence_status(solution.pairs.len(), k)?;
        #[cfg(all(test, feature = "tracing"))]
        {
            diagnostics = Some(solution.diagnostics);
        }
        (solution.pairs, k)
    };
    pairs.truncate(n_converged);
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    validate_raw_eigenpairs(base, &pairs)?;
    #[cfg(all(test, feature = "tracing"))]
    let raw_eigenvalues = pairs.iter().map(|pair| pair.0).collect::<Vec<_>>();
    #[cfg(all(test, feature = "tracing"))]
    let raw_eigenvectors = pairs.iter().map(|pair| pair.1.clone()).collect::<Vec<_>>();
    let trivial = base.degrees().iter().map(|d| d.sqrt()).collect::<Vec<_>>();
    let trivial_norm = l2_norm(&trivial);
    if !trivial_norm.is_finite() || trivial_norm == 0.0 {
        return Err(numerical(
            "locked trivial eigenvector has zero or non-finite norm",
        ));
    }
    let mut retained = Vec::new();
    for (value, vector) in pairs {
        let overlap = dot(&vector, &trivial).abs() / trivial_norm;
        if !overlap.is_finite() {
            return Err(numerical(
                "non-finite overlap with locked trivial eigenvector",
            ));
        }
        if overlap > 1.0 - 1.0e-6 {
            continue;
        }
        retained.push((value, vector));
    }
    if retained.len() < dimensions {
        return Err(UmapError::SpectralConvergence(format!(
            "only {} nontrivial eigenpairs available; requested {dimensions}",
            retained.len()
        )));
    }
    let mut max_residual: f64 = 0.0;
    let mut orthogonality: f64 = 0.0;
    for (i, (value, vector)) in retained.iter().enumerate() {
        let mut applied = vec![0.0; n];
        base.shifted_apply(vector, &mut applied);
        let residual = l2_norm(
            &applied
                .iter()
                .zip(vector)
                .map(|(a, v)| a - value * v)
                .collect::<Vec<_>>(),
        ) / (2.0 - value).abs().max(1.0);
        max_residual = max_residual.max(residual);
        for (j, (_, other)) in retained.iter().enumerate() {
            let error = dot(vector, other) - if i == j { 1.0 } else { 0.0 };
            orthogonality = orthogonality.max(error.abs());
        }
    }
    if !max_residual.is_finite() {
        return Err(numerical(format!(
            "independent spectral residual is non-finite: {max_residual}"
        )));
    }
    if max_residual > RESIDUAL_TOLERANCE {
        return Err(UmapError::SpectralConvergence(format!(
            "independent residual {max_residual} exceeds {RESIDUAL_TOLERANCE}"
        )));
    }
    if !orthogonality.is_finite() {
        return Err(numerical(format!(
            "independent spectral orthogonality error is non-finite: {orthogonality}"
        )));
    }
    if orthogonality > ORTHOGONALITY_TOLERANCE {
        return Err(UmapError::SpectralConvergence(format!(
            "orthogonality error {orthogonality} exceeds {ORTHOGONALITY_TOLERANCE}"
        )));
    }
    #[cfg(all(test, feature = "tracing"))]
    let sorted_nontrivial = retained.iter().map(|pair| pair.0).collect::<Vec<_>>();
    let modes = retained
        .iter()
        .take(dimensions)
        .map(|pair| pair.1.clone())
        .collect();
    #[cfg(feature = "tracing")]
    tracing::debug!(
        n_converged,
        requested = k,
        max_dim,
        max_residual,
        orthogonality,
        dense,
        "spectral solver diagnostics"
    );
    Ok(SpectralSolution {
        modes,
        #[cfg(all(test, feature = "tracing"))]
        diagnostics,
        #[cfg(all(test, feature = "tracing"))]
        eigenvalues: sorted_nontrivial,
        #[cfg(all(test, feature = "tracing"))]
        eigenvectors: retained.into_iter().map(|pair| pair.1).collect(),
        #[cfg(all(test, feature = "tracing"))]
        raw_eigenvalues,
        #[cfg(all(test, feature = "tracing"))]
        raw_eigenvectors,
        #[cfg(all(test, feature = "tracing"))]
        n_converged,
        #[cfg(all(test, feature = "tracing"))]
        max_dim,
        #[cfg(all(test, feature = "tracing"))]
        max_residual,
        #[cfg(all(test, feature = "tracing"))]
        orthogonality,
        #[cfg(all(test, feature = "tracing"))]
        dense,
        #[cfg(all(test, feature = "tracing"))]
        requested: k,
    })
}

fn validate_raw_eigenpairs(base: BaseOperator<'_>, pairs: &[(f64, Vec<f64>)]) -> Result<()> {
    let n = base.n();
    if pairs.is_empty() {
        return Err(numerical("spectral eigensolver returned no eigenpairs"));
    }
    let mut norms = Vec::with_capacity(pairs.len());
    let mut max_residual = (0.0_f64, 0_usize);
    let mut max_diagonal = (0.0_f64, 0_usize);
    let mut max_offdiagonal = (0.0_f64, 0_usize, 0_usize);
    for (i, (eigenvalue, vector)) in pairs.iter().enumerate() {
        if !eigenvalue.is_finite() {
            return Err(numerical(format!(
                "raw eigenpair {i} has non-finite eigenvalue {eigenvalue}"
            )));
        }
        if *eigenvalue < -1.0e-12 || *eigenvalue > 2.0 + 1.0e-12 {
            return Err(numerical(format!(
                "raw eigenpair {i} eigenvalue {eigenvalue} is outside the shifted [0,2] spectrum"
            )));
        }
        if vector.len() != n {
            return Err(numerical(format!(
                "raw eigenpair {i} has vector length {}, expected {n}",
                vector.len()
            )));
        }
        if let Some((coordinate, value)) = vector
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(numerical(format!(
                "raw eigenpair {i} eigenvalue={eigenvalue} has non-finite coordinate {coordinate}={value}"
            )));
        }
        let norm = l2_norm(vector);
        if !norm.is_finite() {
            return Err(numerical(format!(
                "raw eigenpair {i} eigenvalue={eigenvalue} has non-finite norm {norm}"
            )));
        }
        if norm == 0.0 {
            return Err(numerical(format!(
                "raw eigenpair {i} eigenvalue={eigenvalue} has zero norm"
            )));
        }
        norms.push(norm);
        let mut applied = vec![0.0; n];
        base.shifted_apply(vector, &mut applied);
        if let Some((coordinate, value)) = applied
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(numerical(format!(
                "raw eigenpair {i} eigenvalue={eigenvalue} operator result at coordinate {coordinate} is non-finite: {value}"
            )));
        }
        let residual = l2_norm(
            &applied
                .iter()
                .zip(vector)
                .map(|(actual, value)| actual - eigenvalue * value)
                .collect::<Vec<_>>(),
        ) / (2.0 - eigenvalue).abs().max(1.0);
        if !residual.is_finite() {
            return Err(numerical(format!(
                "raw eigenpair {i} eigenvalue={eigenvalue} has non-finite residual {residual}"
            )));
        }
        if residual > max_residual.0 {
            max_residual = (residual, i);
        }
        let diagonal_error = (dot(vector, vector) - 1.0).abs();
        if !diagonal_error.is_finite() {
            return Err(numerical(format!(
                "raw eigenpair {i} eigenvalue={eigenvalue} has non-finite diagonal Gram error {diagonal_error}"
            )));
        }
        if diagonal_error > max_diagonal.0 {
            max_diagonal = (diagonal_error, i);
        }
        for (j, (other_eigenvalue, other_vector)) in pairs.iter().take(i).enumerate() {
            let gram = dot(vector, other_vector);
            if !gram.is_finite() {
                return Err(numerical(format!(
                    "raw Gram entry ({j},{i}) for eigenvalues ({},{eigenvalue}) is non-finite: {gram}",
                    other_eigenvalue
                )));
            }
            if gram.abs() > max_offdiagonal.0 {
                max_offdiagonal = (gram.abs(), j, i);
            }
        }
    }
    let min_norm = norms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_norm = norms.iter().copied().fold(0.0_f64, f64::max);
    if max_residual.0 > RESIDUAL_TOLERANCE
        || max_diagonal.0 > ORTHOGONALITY_TOLERANCE
        || max_offdiagonal.0 > ORTHOGONALITY_TOLERANCE
    {
        let (r, ri) = max_residual;
        let (d, di) = max_diagonal;
        let (o, oi, oj) = max_offdiagonal;
        return Err(UmapError::SpectralConvergence(format!(
            "raw eigenpair validation failed across {} pairs: max_residual={r} at pair {ri} eigenvalue={} (limit {RESIDUAL_TOLERANCE}); min_norm={min_norm}; max_norm={max_norm}; max_diagonal_gram_error={d} at pair {di} eigenvalue={} (limit {ORTHOGONALITY_TOLERANCE}); max_offdiagonal_dot_abs={o} at pair indices i={oi},j={oj} with shifted eigenvalues lambda_i={},lambda_j={} (limit {ORTHOGONALITY_TOLERANCE})",
            pairs.len(),
            pairs[ri].0,
            pairs[di].0,
            pairs[oi].0,
            pairs[oj].0
        )));
    }
    Ok(())
}

/// Private transport used only by the ignored spectral spike test.
#[cfg(all(test, feature = "tracing"))]
#[derive(serde::Serialize)]
struct SpectralProbeResult {
    production_eigenvalues: Vec<f64>,
    production_eigenvectors: Vec<Vec<f64>>,
    eigenvalues: Vec<f64>,
    eigenvectors: Vec<Vec<f64>>,
    n_converged: usize,
    diagnostic_n_converged: usize,
    requested: usize,
    diagnostic_requested: usize,
    max_dim: usize,
    production_dense: bool,
    diagnostic_dense: bool,
    max_residual: f64,
    orthogonality: f64,
    eigengap: Option<f64>,
    cluster_start: usize,
    cluster_end: usize,
    fallback: bool,
    production_diagnostics: Option<block_spectral::Diagnostics>,
    diagnostic_diagnostics: Option<block_spectral::Diagnostics>,
}

#[cfg(all(test, feature = "tracing"))]
fn spectral_probe(
    n: usize,
    heads: &[usize],
    tails: &[usize],
    weights: &[f32],
    dimensions: usize,
    seed: u64,
) -> Result<SpectralProbeResult> {
    if dimensions == 0 || dimensions >= n.saturating_sub(1) {
        return Err(numerical(
            "spectral probe dimensions must be positive and less than n-1",
        ));
    }
    let graph = SparseGraph::from_edges(n, heads, tails, weights)?;
    // First solve the exact production request. Preserve its routing diagnostics:
    // in particular dims=40,n=83 stays sparse with k=41 and M=82.
    let production = solve_spectral(
        BaseOperator::Sparse(&graph),
        dimensions,
        &mut StdRng::seed_from_u64(seed),
    )?;
    let production_dense = production.dense;
    let production_max_dim = production.max_dim;
    let production_requested = production.requested;
    let production_n_converged = production.n_converged;
    let production_diagnostics = production.diagnostics;
    let production_eigenvalues = production.raw_eigenvalues;
    let production_eigenvectors = production.raw_eigenvectors;

    // Supplement only the diagnostic subspace. An increased request can cross
    // the dense cutoff; that route is reported separately and is not production.
    let mut diagnostic_modes = dimensions.saturating_add(1).min(n.saturating_sub(2));
    let solution = loop {
        let solution = solve_spectral(
            BaseOperator::Sparse(&graph),
            diagnostic_modes,
            &mut StdRng::seed_from_u64(seed),
        )?;
        let boundary_index = dimensions - 1;
        let boundary = solution.eigenvalues[boundary_index];
        let last = solution.eigenvalues.len() - 1;
        let separated = last > boundary_index
            && (boundary - solution.eigenvalues[last]).abs() / boundary.abs().max(1.0) > 1.0e-6;
        if separated || solution.eigenvalues.len() == n - 1 || diagnostic_modes >= n - 2 {
            break solution;
        }
        diagnostic_modes = (diagnostic_modes + 8).min(n - 2);
    };
    let boundary_index = dimensions - 1;
    let boundary = solution.eigenvalues[boundary_index];
    let cluster_start = (0..=boundary_index)
        .rev()
        .find(|&index| {
            (solution.eigenvalues[index] - boundary).abs() / boundary.abs().max(1.0) > 1.0e-6
        })
        .map_or(0, |index| index + 1);
    let cluster_end = (boundary_index + 1..solution.eigenvalues.len())
        .find(|&index| {
            (solution.eigenvalues[index] - boundary).abs() / boundary.abs().max(1.0) > 1.0e-6
        })
        .unwrap_or(solution.eigenvalues.len());
    let gap = if dimensions < solution.eigenvalues.len() {
        Some(
            (solution.eigenvalues[dimensions - 1] - solution.eigenvalues[dimensions]).abs()
                / solution.eigenvalues[dimensions - 1].abs().max(1.0),
        )
    } else {
        None
    };
    let mut eigenvalues = solution.eigenvalues[..dimensions].to_vec();
    eigenvalues.extend_from_slice(&solution.eigenvalues[dimensions..cluster_end]);
    let mut eigenvectors = solution.eigenvectors[..dimensions].to_vec();
    eigenvectors.extend_from_slice(&solution.eigenvectors[dimensions..cluster_end]);
    let diagnostic_diagnostics = solution.diagnostics;
    Ok(SpectralProbeResult {
        production_eigenvalues,
        production_eigenvectors,
        eigenvalues,
        eigenvectors,
        n_converged: production_n_converged,
        diagnostic_n_converged: solution.n_converged,
        requested: production_requested,
        diagnostic_requested: solution.requested,
        max_dim: production_max_dim,
        production_dense,
        diagnostic_dense: solution.dense,
        max_residual: solution.max_residual,
        orthogonality: solution.orthogonality,
        eigengap: gap,
        cluster_start,
        cluster_end,
        fallback: false,
        production_diagnostics,
        diagnostic_diagnostics,
    })
}

fn modes_with_source_fallback(
    base: BaseOperator<'_>,
    dimensions: usize,
    rng: &mut StdRng,
    context: &str,
) -> Result<Vec<Vec<f64>>> {
    modes_with_source_fallback_and_warning(base, dimensions, rng, context, |message| {
        eprintln!("[cuscan] WARNING: {message}");
    })
}

fn modes_with_source_fallback_and_warning(
    base: BaseOperator<'_>,
    dimensions: usize,
    rng: &mut StdRng,
    context: &str,
    mut warn: impl FnMut(&str),
) -> Result<Vec<Vec<f64>>> {
    let result = top_nontrivial_modes(base, dimensions, rng);
    fallback_on_spectral_convergence(result, base.n(), dimensions, rng, context, &mut warn)
}

fn fallback_on_spectral_convergence(
    result: Result<Vec<Vec<f64>>>,
    row_count: usize,
    dimensions: usize,
    rng: &mut StdRng,
    context: &str,
    mut warn: impl FnMut(&str),
) -> Result<Vec<Vec<f64>>> {
    match result {
        Ok(modes) => Ok(modes),
        Err(UmapError::SpectralConvergence(reason)) => {
            #[cfg(feature = "tracing")]
            tracing::warn!(spectral_fallback = true, context = %context, reason = %reason, "spectral solver used seeded random modes");
            warn(&format!(
                "spectral initialization did not converge for {context} ({reason}); using seeded uniform initialization"
            ));
            Ok(random_modes(row_count, dimensions, rng))
        }
        Err(error) => Err(error),
    }
}

fn random_modes(rows: usize, dimensions: usize, rng: &mut StdRng) -> Vec<Vec<f64>> {
    (0..dimensions)
        .map(|_| {
            (0..rows)
                .map(|_| rng.random_range(-10.0_f64..10.0_f64))
                .collect()
        })
        .collect()
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(&a, &b)| a * b).sum()
}

fn convergence_status(actual: usize, requested: usize) -> Result<()> {
    if actual < requested {
        Err(UmapError::SpectralConvergence(format!(
            "spectral solver converged {actual} of {requested} requested eigenpairs"
        )))
    } else {
        Ok(())
    }
}

fn l2_norm(vector: &[f64]) -> f64 {
    dot(vector, vector).sqrt()
}

fn gaussian(rng: &mut StdRng) -> f64 {
    let first = rng.random_range(f64::MIN_POSITIVE..1.0);
    let second = rng.random_range(0.0..1.0);
    (-2.0 * first.ln()).sqrt() * (std::f64::consts::TAU * second).cos()
}

fn random_embedding(n: usize, dimensions: usize, rng: &mut StdRng) -> Result<Vec<f32>> {
    let size = n
        .checked_mul(dimensions)
        .ok_or(UmapError::Overflow("embedding shape"))?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(size)
        .map_err(|e| UmapError::Memory(e.to_string()))?;
    result.extend((0..size).map(|_| rng.random_range(-10.0_f32..10.0_f32)));
    Ok(result)
}

fn modern_spectral_scale(embedding: &mut [f32], rng: &mut StdRng) -> Result<()> {
    if embedding.iter().any(|value| !value.is_finite()) {
        return Err(numerical("spectral embedding has non-finite coordinates"));
    }
    let max_abs = embedding
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f32, f32::max);
    if !max_abs.is_finite() || max_abs == 0.0 {
        return Err(numerical(
            "spectral embedding has zero or non-finite global span",
        ));
    }
    for value in embedding.iter_mut() {
        let noise = gaussian(rng) * 0.01;
        *value = (*value * (40.0 / max_abs)) + noise as f32;
    }
    if embedding.iter().any(|value| !value.is_finite()) {
        return Err(numerical(
            "scaled spectral coordinates are non-finite or malformed",
        ));
    }
    Ok(())
}

fn numerical(message: impl Into<String>) -> UmapError {
    UmapError::Numerical(message.into())
}

#[cfg(test)]
mod solver_tests {
    use super::*;
    use std::collections::BTreeMap;

    struct OldGraph {
        rows: Vec<Vec<(usize, f64)>>,
        degrees: Vec<f64>,
        normalized: NormalizedCsr,
    }

    fn old_from_rows(rows: Vec<Vec<(usize, f64)>>) -> OldGraph {
        let degrees: Vec<f64> = rows
            .iter()
            .map(|row| row.iter().map(|&(_, weight)| weight).sum())
            .collect();
        let mut row_offsets = vec![0];
        let mut columns = Vec::new();
        let mut values = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            assert!(degrees[i].is_finite() && (degrees[i] > 0.0 || row.is_empty()));
            for &(j, weight) in row {
                let normalized = weight / (degrees[i].sqrt() * degrees[j].sqrt());
                assert!(
                    weight.is_finite()
                        && weight > 0.0
                        && normalized.is_finite()
                        && normalized > 0.0
                );
                columns.push(j);
                values.push(normalized);
            }
            row_offsets.push(columns.len());
        }
        OldGraph {
            rows,
            degrees,
            normalized: NormalizedCsr {
                row_offsets,
                columns,
                values,
            },
        }
    }

    fn old_from_edges(n: usize, heads: &[usize], tails: &[usize], weights: &[f32]) -> OldGraph {
        let mut directed = BTreeMap::<(usize, usize), f64>::new();
        for ((&head, &tail), &weight) in heads.iter().zip(tails).zip(weights) {
            *directed.entry((head, tail)).or_default() += f64::from(weight);
        }
        let mut undirected = BTreeMap::<(usize, usize), f64>::new();
        for (&(head, tail), &weight) in &directed {
            let pair = (head.min(tail), head.max(tail));
            let reverse = directed.get(&(tail, head)).copied().unwrap_or(0.0);
            let symmetric_weight = weight.max(reverse);
            undirected
                .entry(pair)
                .and_modify(|current| *current = current.max(symmetric_weight))
                .or_insert(symmetric_weight);
        }
        let mut rows = vec![Vec::new(); n];
        for ((left, right), weight) in undirected {
            rows[left].push((right, weight));
            rows[right].push((left, weight));
        }
        for row in &mut rows {
            row.sort_unstable_by_key(|&(neighbor, _)| neighbor);
        }
        old_from_rows(rows)
    }

    fn assert_graph_bits(actual: &SparseGraph, expected: &OldGraph) {
        assert_eq!(
            actual.normalized.row_offsets,
            expected.normalized.row_offsets
        );
        assert_eq!(actual.normalized.columns, expected.normalized.columns);
        for (a, b) in actual.degrees.iter().zip(&expected.degrees) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in actual
            .weights
            .iter()
            .zip(expected.rows.iter().flatten().map(|&(_, w)| w))
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in actual
            .normalized
            .values
            .iter()
            .zip(&expected.normalized.values)
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn csr_build_matches_btreemap_oracle_bitwise() {
        let mut rng = StdRng::seed_from_u64(0x435352);
        for _ in 0..300 {
            let n = rng.random_range(2..=300);
            let mut heads = vec![0, 0, 0];
            let mut tails = vec![1, 1, 1];
            let tiny = 2.0_f32.powi(-53);
            let mut weights = vec![1.0, tiny, tiny];
            if n >= 4 {
                heads.extend([2, 2, 2]);
                tails.extend([3, 3, 3]);
                weights.extend([tiny, tiny, 1.0]);
            }
            for _ in 0..rng.random_range(0..n * 4) {
                let active = if n > 4 { n - 1 } else { n };
                let head = rng.random_range(0..active);
                let mut tail = rng.random_range(0..active - 1);
                if tail >= head {
                    tail += 1;
                }
                let weight = rng.random_range(1..1000) as f32 / 1000.0;
                heads.push(head);
                tails.push(tail);
                weights.push(weight);
                if rng.random::<bool>() {
                    heads.push(head);
                    tails.push(tail);
                    weights.push(weight);
                }
                if rng.random::<bool>() {
                    heads.push(tail);
                    tails.push(head);
                    weights.push(weight * 0.5);
                }
            }
            let actual = SparseGraph::from_edges(n, &heads, &tails, &weights).unwrap();
            let expected = old_from_edges(n, &heads, &tails, &weights);
            assert_graph_bits(&actual, &expected);
            for component in actual.components().unwrap() {
                let mut local = vec![usize::MAX; n];
                for (index, &vertex) in component.iter().enumerate() {
                    local[vertex] = index;
                }
                let rows = component
                    .iter()
                    .map(|&vertex| {
                        expected.rows[vertex]
                            .iter()
                            .filter_map(|&(neighbor, weight)| {
                                (local[neighbor] != usize::MAX).then_some((local[neighbor], weight))
                            })
                            .collect()
                    })
                    .collect();
                assert_graph_bits(&actual.induced(&component).unwrap(), &old_from_rows(rows));
            }
        }
    }

    #[test]
    fn csr_build_uses_no_unplanned_allocation() {
        let n = 257;
        let heads: Vec<_> = (0..n * 3).map(|edge| edge % n).collect();
        let tails: Vec<_> = heads.iter().map(|&row| (row + 1) % n).collect();
        let weights = vec![0.5; heads.len()];
        let allowed: usize = spectral_solver_buffers(n, 2, 1, heads.len())
            .unwrap()
            .into_iter()
            .filter(|buffer| buffer.name.starts_with("spectral graph "))
            .map(|buffer| match buffer.lifetime {
                crate::modern_layout::BufferLifetime::RepeatedBuild(count) => count * buffer.bytes,
                other => panic!("unexpected graph buffer lifetime: {other:?}"),
            })
            .sum();
        let (graph, peak) = crate::allocation_probe::measure(|| {
            SparseGraph::from_edges(n, &heads, &tails, &weights).unwrap()
        });
        assert_eq!(graph.weights.len(), 2 * n);
        assert!(
            (graph.weights.len() * size_of::<f64>()..=allowed).contains(&peak),
            "peak {peak}, planned {allowed}"
        );
    }

    #[test]
    fn csr_builder_preserves_first_validation_error() {
        assert_eq!(
            SparseGraph::from_edges(2, &[0], &[], &[1.0]).unwrap_err(),
            UmapError::InvalidInput("spectral graph COO arrays have different lengths".into())
        );
        assert_eq!(
            SparseGraph::from_edges(2, &[0, 2], &[0, 1], &[f32::NAN, 1.0]).unwrap_err(),
            UmapError::InvalidInput(
                "spectral graph edge 0 has invalid endpoints (0, 0) for 2 rows".into()
            )
        );
        assert_eq!(
            SparseGraph::from_edges(2, &[0, 2], &[1, 1], &[0.0, 1.0]).unwrap_err(),
            UmapError::InvalidInput("spectral graph edge 0 has invalid weight 0".into())
        );
    }

    #[test]
    fn spectral_buffer_plan_covers_projected_workspace_and_graph_shapes() {
        let plan = spectral_solver_buffers(128, 2, 13, 600).unwrap();
        let dense_scratch = plan
            .iter()
            .find(|entry| entry.name == "spectral dense EVD scratch")
            .unwrap();
        assert!(dense_scratch.bytes >= dense::sym_eig_bytes(64).unwrap());
        let scratch = plan
            .iter()
            .find(|entry| entry.name == "spectral projected EVD scratch")
            .unwrap();
        assert_eq!(scratch.bytes, dense::sym_eig_bytes(64).unwrap());
        let csr = plan
            .iter()
            .find(|entry| entry.name == "spectral graph CSR columns")
            .unwrap();
        assert_eq!(csr.bytes, 1200 * size_of::<usize>());
        assert!(spectral_solver_buffers(128, usize::MAX, 13, 600).is_err());
        assert!(spectral_solver_buffers(128, 2, 13, usize::MAX).is_err());
        assert!(spectral_solver_buffers(usize::MAX, 2, 13, 600).is_err());
    }

    #[test]
    fn dense_modes_stays_within_plan() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        for n in [65, 140] {
            let heads = (0..n - 1).collect::<Vec<_>>();
            let tails = (1..n).collect::<Vec<_>>();
            let weights = vec![1.0; n - 1];
            let graph = SparseGraph::from_edges(n, &heads, &tails, &weights).unwrap();
            let plan = spectral_solver_buffers(n, n / 2, 0, n - 1).unwrap();
            let planned_bytes = [
                ("spectral dense matrices", 1),
                ("spectral dense EVD scratch", 1),
                ("spectral dense basis scratch", 2),
            ]
            .into_iter()
            .map(|(name, count)| {
                plan.iter()
                    .find(|entry| entry.name == name)
                    .unwrap()
                    .bytes
                    .checked_mul(count)
                    .unwrap()
            })
            .sum::<usize>();
            let (result, peak) = crate::allocation_probe::peak_during(&pool, || {
                dense_modes(BaseOperator::Sparse(&graph), n)
            });
            result.unwrap();
            assert!(
                peak <= planned_bytes,
                "n={n}: peak {peak} > plan {planned_bytes}"
            );
        }
    }

    #[test]
    fn block_solver_stays_within_plan() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        for (n, dimensions) in [(20_000, 2), (150, 70)] {
            let mut rng = StdRng::seed_from_u64(42);
            let mut heads = Vec::new();
            let mut tails = Vec::new();
            let mut weights = Vec::new();
            for i in 0..n {
                let end = if n == 150 { n } else { (i + 2).min(n) };
                for j in i + 1..end {
                    if j == i + 1 || rng.random::<f64>() < 0.1 {
                        heads.push(i);
                        tails.push(j);
                        weights.push(rng.random_range(0.1_f32..1.0));
                    }
                }
                if n == 20_000 {
                    for _ in 0..8 {
                        let j = (i + rng.random_range(1..n)) % n;
                        heads.push(i);
                        tails.push(j);
                        weights.push(rng.random_range(0.1_f32..1.0));
                    }
                }
            }
            let graph = SparseGraph::from_edges(n, &heads, &tails, &weights).unwrap();
            assert_block_solver_peak(&pool, &graph, dimensions, heads.len());
        }
    }

    #[test]
    #[ignore = "requires the frozen sparse150-d70 fixture exported as COO JSON"]
    fn frozen_sparse150_block_solver_peak() {
        let path = std::env::var_os("CUSCAN_BLOCK_PEAK_FIXTURE").unwrap();
        let (heads, tails, weights): (Vec<usize>, Vec<usize>, Vec<f32>) =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let graph = SparseGraph::from_edges(150, &heads, &tails, &weights).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        assert_block_solver_peak(&pool, &graph, 70, heads.len());
    }

    fn assert_block_solver_peak(
        pool: &rayon::ThreadPool,
        graph: &SparseGraph,
        dimensions: usize,
        edges: usize,
    ) {
        let n = graph.n();
        let width = 64.max(2 * (dimensions + 1));
        let plan = spectral_solver_buffers(n, dimensions, 0, edges).unwrap();
        let workspace = |name| {
            let entry = plan.iter().find(|entry| entry.name == name).unwrap();
            let crate::modern_layout::BufferLifetime::RepeatedBuild(count) = entry.lifetime else {
                panic!("unexpected lifetime for {name}");
            };
            entry.bytes * count
        };
        let projected = width.min(n - 3);
        assert_eq!(
            workspace("spectral projected EVD scratch"),
            dense::sym_eig_bytes(projected).unwrap()
        );
        let planned = workspace("spectral block bases and Ritz vectors")
            + workspace("spectral packed application buffers")
            + workspace("spectral projected matrices")
            + workspace("spectral projected EVD scratch");
        let mut rng = StdRng::seed_from_u64(42);
        let (result, peak) = crate::allocation_probe::peak_during(pool, || {
            block_spectral::solve(BaseOperator::Sparse(graph), dimensions + 1, width, &mut rng)
        });
        let solution = result.unwrap();
        assert_eq!(solution.pairs.len(), dimensions + 1);
        assert!(
            peak <= planned,
            "n={n}: block solver peak {peak} > plan {planned}"
        );
    }

    #[test]
    fn checked_host_reservation_rejects_overflow() {
        assert!(reserved_vec::<u64>(usize::MAX, "test reservation").is_err());
        assert_eq!(reserved_vec::<u64>(8, "test reservation").unwrap().len(), 0);
    }

    #[test]
    fn modern_noise_uses_seeded_gaussian_draws_in_order() {
        let mut actual_rng = StdRng::seed_from_u64(174);
        let mut expected_rng = StdRng::seed_from_u64(174);
        let mut values = [-2.0, 1.0, 0.0];
        let expected = [-40.0, 20.0, 0.0].map(|v| v + (gaussian(&mut expected_rng) * 0.01) as f32);
        modern_spectral_scale(&mut values, &mut actual_rng).unwrap();
        assert_eq!(values, expected);
        assert_eq!(actual_rng.random::<u64>(), expected_rng.random::<u64>());
        assert!(matches!(
            modern_spectral_scale(&mut [0.0], &mut actual_rng),
            Err(UmapError::Numerical(_))
        ));
    }

    #[test]
    fn random_raw_range_and_stream_are_unchanged() {
        let mut rng = StdRng::seed_from_u64(9);
        let mut expected_rng = StdRng::seed_from_u64(9);
        let actual = random_embedding(3, 2, &mut rng).unwrap();
        let expected: Vec<f32> = (0..6)
            .map(|_| expected_rng.random_range(-10.0_f32..10.0_f32))
            .collect();
        assert_eq!(actual, expected);
        assert!(actual.iter().all(|x| (-10.0..10.0).contains(x)));
    }

    #[test]
    fn dense_solver_returns_the_analytic_path_mode() {
        let graph = SparseGraph::from_edges(3, &[0, 1], &[1, 2], &[1.0, 1.0]).unwrap();
        let modes = top_nontrivial_modes(
            BaseOperator::Sparse(&graph),
            1,
            &mut StdRng::seed_from_u64(17),
        )
        .unwrap();
        let mut applied = vec![0.0; 3];
        graph.shifted_apply(&modes[0], &mut applied);
        let residual = l2_norm(
            &applied
                .iter()
                .zip(&modes[0])
                .map(|(a, v)| a - v)
                .collect::<Vec<_>>(),
        );
        assert!(residual < RESIDUAL_TOLERANCE);
        assert!((dot(&modes[0], &modes[0]) - 1.0).abs() < ORTHOGONALITY_TOLERANCE);
    }

    #[test]
    fn fewer_converged_eigenpairs_is_spectral_convergence() {
        assert!(matches!(
            convergence_status(2, 3),
            Err(UmapError::SpectralConvergence(_))
        ));
    }

    #[test]
    fn only_spectral_convergence_uses_seeded_random_fallback() {
        let mut first_warning = String::new();
        let first = fallback_on_spectral_convergence(
            Err(UmapError::SpectralConvergence(
                "injected short convergence".into(),
            )),
            8,
            2,
            &mut StdRng::seed_from_u64(917),
            "injected test",
            |message| first_warning = message.to_owned(),
        )
        .unwrap();
        assert!(first_warning.contains("did not converge"));
        let mut repeat_warning = String::new();
        let repeat = fallback_on_spectral_convergence(
            Err(UmapError::SpectralConvergence(
                "injected short convergence".into(),
            )),
            8,
            2,
            &mut StdRng::seed_from_u64(917),
            "injected test",
            |message| repeat_warning = message.to_owned(),
        )
        .unwrap();
        assert_eq!(first, repeat);
        assert_eq!(first_warning, repeat_warning);

        let error = UmapError::Numerical("invalid operator".into());
        let mut rng = StdRng::seed_from_u64(918);
        let mut untouched_rng = StdRng::seed_from_u64(918);
        let mut warned = false;
        let result = fallback_on_spectral_convergence(
            Err(error.clone()),
            8,
            2,
            &mut rng,
            "error classification",
            |_| warned = true,
        );
        assert_eq!(result, Err(error));
        assert!(!warned);
        assert_eq!(rng.random::<u64>(), untouched_rng.random::<u64>());
    }

    #[cfg(feature = "tracing")]
    #[test]
    #[ignore = "external spectral probe; request and response paths supplied by harness"]
    fn external_spectral_probe() {
        use std::time::Instant;

        fn solver_error(error: UmapError) -> serde_json::Value {
            let variant = match &error {
                UmapError::InvalidConfig(_) => "InvalidConfig",
                UmapError::InvalidInput(_) => "InvalidInput",
                UmapError::BackendUnavailable(_) => "BackendUnavailable",
                UmapError::Numerical(_) => "Numerical",
                UmapError::SpectralConvergence(_) => "SpectralConvergence",
                UmapError::Overflow(_) => "Overflow",
                UmapError::Capacity(_) => "Capacity",
                UmapError::Memory(_) => "Memory",
            };
            serde_json::json!({
                "solver_error": {"variant": variant, "message": error.to_string()},
                "fallback": false,
            })
        }

        let request_path = std::env::var_os("CUSCAN_SPECTRAL_REQUEST")
            .expect("CUSCAN_SPECTRAL_REQUEST must name a graph JSON file");
        let response_path = std::env::var_os("CUSCAN_SPECTRAL_RESPONSE")
            .expect("CUSCAN_SPECTRAL_RESPONSE must name a result JSON file");
        let input: serde_json::Value = serde_json::from_slice(
            &std::fs::read(request_path).expect("read spectral graph request"),
        )
        .expect("parse spectral graph request JSON");
        let n = input["n"].as_u64().expect("request n") as usize;
        let dimensions = input["dimensions"].as_u64().expect("request dimensions") as usize;
        let seed = input["seed"].as_u64().expect("request seed");
        let heads = input["heads"]
            .as_array()
            .expect("request heads")
            .iter()
            .map(|value| value.as_u64().expect("COO head") as usize)
            .collect::<Vec<_>>();
        let tails = input["tails"]
            .as_array()
            .expect("request tails")
            .iter()
            .map(|value| value.as_u64().expect("COO tail") as usize)
            .collect::<Vec<_>>();
        let weights = input["weights"]
            .as_array()
            .expect("request weights")
            .iter()
            .map(|value| {
                value
                    .as_f64()
                    .map(|value| value as f32)
                    .or_else(|| value.as_str().and_then(|value| value.parse::<f32>().ok()))
                    .expect("COO weight")
            })
            .collect::<Vec<_>>();
        if input["runtime"].as_bool() == Some(true) {
            let graph =
                SparseGraph::from_edges(n, &heads, &tails, &weights).expect("valid runtime graph");
            assert_eq!(
                graph.components().unwrap().len(),
                1,
                "runtime spectral graph must be connected"
            );
            let mut warmup_seconds = 0.0;
            let mut seconds = Vec::new();
            let mut diagnostics = Vec::with_capacity(6);
            for run in 0..6 {
                // Unseeded runtime is distinct from the paired-seed quality
                // protocol. Entropy acquisition is outside the solver clock.
                let mut rng = StdRng::seed_from_u64(rand::rng().random());
                let started = Instant::now();
                let solution =
                    match solve_spectral(BaseOperator::Sparse(&graph), dimensions, &mut rng) {
                        Ok(solution) => solution,
                        Err(error) => {
                            std::fs::write(
                                response_path,
                                serde_json::to_vec_pretty(&solver_error(error))
                                    .expect("serialize runtime solver error"),
                            )
                            .expect("write runtime solver error");
                            return;
                        }
                    };
                let elapsed = started.elapsed().as_secs_f64();
                diagnostics.push(solution.diagnostics);
                std::hint::black_box(solution.modes);
                if run == 0 {
                    warmup_seconds = elapsed;
                } else {
                    seconds.push(elapsed);
                }
            }
            std::fs::write(
                response_path,
                serde_json::to_vec_pretty(&serde_json::json!({
                    "runtime": true, "fallback": false, "warmups": 1, "runs": 5,
                    "warmup_seconds": warmup_seconds, "seconds": seconds,
                    "diagnostics": diagnostics,
                    "n": n, "dimensions": dimensions, "unseeded": true,
                }))
                .expect("serialize runtime spectral result"),
            )
            .expect("write runtime spectral result");
            return;
        }
        let started = Instant::now();
        let output = match spectral_probe(n, &heads, &tails, &weights, dimensions, seed) {
            Ok(result) => {
                let mut output = serde_json::to_value(result).expect("serialize spectral result");
                output["n"] = n.into();
                output["dimensions"] = dimensions.into();
                output["seed"] = seed.into();
                output["elapsed_seconds"] = started.elapsed().as_secs_f64().into();
                output["fallback"] = false.into();
                output
            }
            Err(UmapError::InvalidInput(reason)) => serde_json::json!({
                "n": n,
                "dimensions": dimensions,
                "seed": seed,
                "expected_rejection": true,
                "error": reason,
                "fallback": false,
                "elapsed_seconds": started.elapsed().as_secs_f64(),
            }),
            Err(error) => solver_error(error),
        };
        std::fs::write(
            response_path,
            serde_json::to_vec_pretty(&output).expect("serialize spectral result JSON"),
        )
        .expect("write spectral result JSON");
    }
}
