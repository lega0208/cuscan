//! Bit-level references for the recursive host passes: COO assembly, CSR validation,
//! prolongation, Procrustes alignment and label propagation.
//!
//! The reference is recorded once at the pre-optimization HEAD by the ignored generator
//! `generate_recursive_host_bits_fixture`. The comparison test reads
//! `tests/fixtures/recursive_host_bits.bin` at runtime, so this module compiles before that file
//! exists. Only the HEAD signatures are used, so the same source compiles against both trees.

use std::fs;
use std::path::PathBuf;

use rand::{RngExt, SeedableRng, rngs::StdRng};

use super::geometry::{Anchor, procrustes_align, prolongate};
use super::graph::{HostCsr, propagate_labels};
use crate::{Result, UmapError};

const MAGIC: &[u8; 8] = b"UMAPHB01";
const INVALID_CSR: &str = "invalid recursive CSR graph";
const PARTS: i32 = 9;

type Sections = Vec<(String, Vec<u8>)>;

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
}

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/recursive_host_bits.bin")
}

fn put_usize(out: &mut Vec<u8>, value: usize) {
    out.extend_from_slice(&(value as u64).to_le_bytes());
}

fn put_text(out: &mut Vec<u8>, text: &str) {
    put_usize(out, text.len());
    out.extend_from_slice(text.as_bytes());
}

fn put_usizes(out: &mut Vec<u8>, values: &[usize]) {
    put_usize(out, values.len());
    for &value in values {
        put_usize(out, value);
    }
}

fn put_i32s(out: &mut Vec<u8>, values: &[i32]) {
    put_usize(out, values.len());
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

// Bits, not values: this distinguishes -0.0 from 0.0 and preserves NaN payloads.
fn put_f32_bits(out: &mut Vec<u8>, values: &[f32]) {
    put_usize(out, values.len());
    for value in values {
        out.extend_from_slice(&value.to_bits().to_le_bytes());
    }
}

fn put_csr(out: &mut Vec<u8>, graph: &HostCsr) {
    put_usize(out, graph.n);
    put_usizes(out, &graph.indptr);
    put_usizes(out, &graph.indices);
    put_f32_bits(out, &graph.weights);
}

// Errors are recorded by their Debug text, which is part of the observable contract.
fn put_outcome<T>(out: &mut Vec<u8>, outcome: &Result<T>, put_ok: impl FnOnce(&mut Vec<u8>, &T)) {
    match outcome {
        Ok(value) => {
            out.push(0);
            put_ok(out, value);
        }
        Err(error) => {
            out.push(1);
            put_text(out, &format!("{error:?}"));
        }
    }
}

fn push<T>(
    sections: &mut Sections,
    name: &str,
    outcome: &Result<T>,
    put_ok: impl FnOnce(&mut Vec<u8>, &T),
) {
    let mut bytes = Vec::new();
    put_outcome(&mut bytes, outcome, put_ok);
    sections.push((name.to_owned(), bytes));
}

fn encode_fixture(sections: &Sections) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    put_usize(&mut out, sections.len());
    for (name, bytes) in sections {
        put_text(&mut out, name);
        put_usize(&mut out, bytes.len());
        out.extend_from_slice(bytes);
    }
    out
}

fn take<'a>(rest: &mut &'a [u8], len: usize) -> &'a [u8] {
    let slice: &'a [u8] = std::mem::take(rest);
    let (head, tail) = slice.split_at(len);
    *rest = tail;
    head
}

fn take_usize(rest: &mut &[u8]) -> usize {
    let bytes = take(rest, 8);
    u64::from_le_bytes(bytes.try_into().expect("8-byte length")) as usize
}

fn take_text(rest: &mut &[u8]) -> String {
    let len = take_usize(rest);
    String::from_utf8(take(rest, len).to_vec()).expect("UTF-8 section name")
}

fn decode_fixture(file: &[u8]) -> Sections {
    assert!(
        file.starts_with(MAGIC),
        "recursive_host_bits.bin has an unknown format"
    );
    let mut rest = &file[MAGIC.len()..];
    let count = take_usize(&mut rest);
    let mut sections = Sections::with_capacity(count);
    for _ in 0..count {
        let name = take_text(&mut rest);
        let len = take_usize(&mut rest);
        sections.push((name, take(&mut rest, len).to_vec()));
    }
    assert!(
        rest.is_empty(),
        "recursive_host_bits.bin has trailing bytes"
    );
    sections
}

fn read_fixture() -> Sections {
    let path = fixture_path();
    let file = fs::read(&path).unwrap_or_else(|error| {
        panic!(
            "cannot read {}: {error}; regenerate on the pre-optimization HEAD with \
             `cargo test -p umap-core recursive_init::host_bits::generate_recursive_host_bits_fixture \
             -- --ignored --exact`",
            path.display()
        )
    });
    decode_fixture(&file)
}

fn random_f32(rng: &mut StdRng, len: usize, low: f32, high: f32) -> Vec<f32> {
    (0..len).map(|_| rng.random_range(low..high)).collect()
}

// Directed entries without self-loops. Some pairs repeat, so duplicates are merged in input order.
fn random_coo(rng: &mut StdRng, n: usize, entries: usize) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
    let mut heads = Vec::with_capacity(entries);
    let mut tails = Vec::with_capacity(entries);
    let mut weights = Vec::with_capacity(entries);
    while weights.len() < entries {
        let head = rng.random_range(0..n);
        let skip = rng.random_range(0..n - 1);
        let tail = if skip >= head { skip + 1 } else { skip };
        heads.push(head);
        tails.push(tail);
        weights.push(rng.random_range(1.0e-6_f32..4.0));
        if rng.random::<bool>() {
            heads.push(head);
            tails.push(tail);
            weights.push(rng.random_range(1.0e-6_f32..4.0));
        }
    }
    (heads, tails, weights)
}

// Appends the reverse of every directed entry, so the CSR pattern is symmetric.
fn symmetrize(heads: &mut Vec<usize>, tails: &mut Vec<usize>, weights: &mut Vec<f32>) {
    for i in 0..weights.len() {
        let (head, tail, weight) = (heads[i], tails[i], weights[i]);
        heads.push(tail);
        tails.push(head);
        weights.push(weight);
    }
}

fn host_sections() -> Sections {
    let mut sections = Sections::new();
    coo_sections(&mut sections);
    prolongate_sections(&mut sections);
    procrustes_sections(&mut sections);
    propagate_sections(&mut sections);
    sections
}

fn coo_sections(sections: &mut Sections) {
    let mut rng = StdRng::seed_from_u64(0xC00);

    let (heads, tails, weights) = random_coo(&mut rng, 41, 600);
    push(
        sections,
        "coo/random_small",
        &HostCsr::from_coo(41, &heads, &tails, &weights),
        put_csr,
    );

    let (heads, tails, weights) = random_coo(&mut rng, 2000, 40_000);
    push(
        sections,
        "coo/random_large",
        &HostCsr::from_coo(2000, &heads, &tails, &weights),
        put_csr,
    );

    // All entries hit one pair, so the f32 sum depends on the duplicates' input order.
    let weights: Vec<f32> = (0..300)
        .map(|_| 2.0_f32.powf(rng.random_range(-24.0_f32..24.0)))
        .collect();
    let heads = vec![0; weights.len()];
    let tails = vec![1; weights.len()];
    push(
        sections,
        "coo/heavy_duplicates",
        &HostCsr::from_coo(5, &heads, &tails, &weights),
        put_csr,
    );

    push(
        sections,
        "coo/error/length_mismatch",
        &HostCsr::from_coo(3, &[0, 1], &[1], &[1.0, 1.0]),
        put_csr,
    );
    push(
        sections,
        "coo/error/out_of_range",
        &HostCsr::from_coo(3, &[0, 3], &[1, 0], &[1.0, 1.0]),
        put_csr,
    );
    push(
        sections,
        "coo/error/self_loop",
        &HostCsr::from_coo(3, &[0, 1], &[1, 1], &[1.0, 1.0]),
        put_csr,
    );
    push(
        sections,
        "coo/error/nonpositive",
        &HostCsr::from_coo(3, &[0, 1], &[1, 2], &[1.0, 0.0]),
        put_csr,
    );
    push(
        sections,
        "coo/error/nan",
        &HostCsr::from_coo(2, &[0], &[1], &[f32::NAN]),
        put_csr,
    );
    push(
        sections,
        "coo/error/infinite",
        &HostCsr::from_coo(2, &[0], &[1], &[f32::INFINITY]),
        put_csr,
    );
    push(
        sections,
        "coo/error/duplicate_overflow",
        &HostCsr::from_coo(2, &[0, 0], &[1, 1], &[f32::MAX, f32::MAX]),
        put_csr,
    );
}

fn prolongate_sections(sections: &mut Sections) {
    let parts = PARTS as usize;
    for d in [2usize, 16, 17] {
        let mut rng = StdRng::seed_from_u64(0x9000 + d as u64);
        let n = 57;
        // Rows 50..57 are never referenced, so they have no edges.
        let (heads, tails, weights) = random_coo(&mut rng, 50, 140);
        let graph = HostCsr::from_coo(n, &heads, &tails, &weights).expect("random graph");
        let labels: Vec<i32> = (0..n).map(|_| rng.random_range(0..PARTS)).collect();
        // Negative and positive zeros in the coarse layout.
        let coarse: Vec<f32> = (0..parts * d)
            .map(|i| match i % 11 {
                3 => -0.0_f32,
                8 => 0.0_f32,
                _ => rng.random_range(-10.0_f32..10.0),
            })
            .collect();
        let outcome = prolongate(&graph, &labels, &coarse, d);
        push(
            sections,
            &format!("prolongate/d{d}"),
            &outcome,
            |out, values| put_f32_bits(out, values),
        );
    }

    // Rows 0..6 take -MAX/2 and rows 6..8 take +MAX, so the centered value exceeds f32 range.
    let overflow = HostCsr {
        n: 8,
        indptr: vec![0, 0, 0, 0, 0, 0, 0, 1, 2],
        indices: vec![7, 6],
        weights: vec![1.0, 1.0],
    };
    let outcome = prolongate(
        &overflow,
        &[0, 0, 0, 0, 0, 0, 1, 1],
        &[-f32::MAX, f32::MAX],
        1,
    );
    push(sections, "prolongate/overflow", &outcome, |out, values| {
        put_f32_bits(out, values)
    });
}

fn push_procrustes(sections: &mut Sections, name: &str, mut layout: Vec<f32>, anchor: &Anchor) {
    let outcome = procrustes_align(&mut layout, anchor);
    // Only Ok layouts are recorded. On error the partially rotated layout is unspecified once the
    // apply runs in parallel, so its contents are not part of the reference.
    push(sections, name, &outcome, |out, _| {
        put_f32_bits(out, &layout)
    });
}

fn procrustes_sections(sections: &mut Sections) {
    let mut rng = StdRng::seed_from_u64(0x7000);
    let n = 64;
    for d in [2usize, 16, 17] {
        let values = random_f32(&mut rng, n * d, -10.0, 10.0);
        let layout = random_f32(&mut rng, n * d, -10.0, 10.0);
        let full = Anchor {
            values: values.clone(),
            mask: vec![true; n],
            dimensions: d,
        };
        push_procrustes(
            sections,
            &format!("procrustes/d{d}/full"),
            layout.clone(),
            &full,
        );
        // Unsampled rows carry anchor values that must be ignored.
        let partial = Anchor {
            values,
            mask: (0..n).map(|row| row % 3 != 0).collect(),
            dimensions: d,
        };
        push_procrustes(
            sections,
            &format!("procrustes/d{d}/partial"),
            layout,
            &partial,
        );
    }

    let (n, d) = (16, 2);
    // Negative zeros in the anchor and layout exercise the sign-of-zero path.
    let anchor_values: Vec<f32> = (0..n * d)
        .map(|i| {
            if i % 4 == 0 {
                -0.0_f32
            } else {
                rng.random_range(-10.0_f32..10.0)
            }
        })
        .collect();
    let signed_layout: Vec<f32> = (0..n * d)
        .map(|i| {
            if i % 5 == 0 {
                -0.0_f32
            } else {
                2.0 * anchor_values[i]
            }
        })
        .collect();
    push_procrustes(
        sections,
        "procrustes/d2/signed_zero",
        signed_layout.clone(),
        &Anchor {
            values: anchor_values.clone(),
            mask: vec![true; n],
            dimensions: d,
        },
    );
    // A constant anchor has zero centered norm, so the layout returns unchanged.
    push_procrustes(
        sections,
        "procrustes/d2/constant_anchor",
        signed_layout.clone(),
        &Anchor {
            values: vec![1.5; n * d],
            mask: vec![true; n],
            dimensions: d,
        },
    );
    // A zero layout has zero centered norm and also takes the early return.
    push_procrustes(
        sections,
        "procrustes/d2/zero_layout",
        vec![-0.0_f32; n * d],
        &Anchor {
            values: anchor_values.clone(),
            mask: vec![true; n],
            dimensions: d,
        },
    );
    push_procrustes(
        sections,
        "procrustes/d2/no_samples",
        signed_layout,
        &Anchor {
            values: anchor_values,
            mask: vec![false; n],
            dimensions: d,
        },
    );

    // Layout entries near f32::MAX stress the non-finite rotation check.
    let big_layout: Vec<f32> = (0..8)
        .flat_map(|row| {
            if row % 2 == 0 {
                [f32::MAX, f32::MAX]
            } else {
                [f32::MAX, -f32::MAX / 2.0]
            }
        })
        .collect();
    let big_anchor = Anchor {
        values: random_f32(&mut rng, 16, -10.0, 10.0),
        mask: vec![true; 8],
        dimensions: 2,
    };
    push_procrustes(
        sections,
        "procrustes/d2/nonfinite_rotation",
        big_layout,
        &big_anchor,
    );
}

fn push_propagate(
    sections: &mut Sections,
    name: &str,
    graph: &HostCsr,
    mut labels: Vec<i32>,
    share: bool,
) {
    let outcome = propagate_labels(graph, &mut labels, share);
    push(sections, name, &outcome, |out, sweeps| {
        put_usize(out, *sweeps);
        put_i32s(out, &labels);
    });
}

fn propagate_sections(sections: &mut Sections) {
    const N: usize = 300;
    let mut rng = StdRng::seed_from_u64(0x5000);
    // Random symmetric edges on rows 0..N-10. Rows N-10..N-1 except the hub have zero degree, and
    // the hub at N-1 has the largest degree, so the maximum degree sits in the last row.
    let (mut heads, mut tails, mut weights) = random_coo(&mut rng, N - 10, 800);
    symmetrize(&mut heads, &mut tails, &mut weights);
    for row in 0..40 {
        let weight = rng.random_range(0.1_f32..1.0);
        heads.push(N - 1);
        tails.push(row);
        weights.push(weight);
        heads.push(row);
        tails.push(N - 1);
        weights.push(weight);
    }
    let graph = HostCsr::from_coo(N, &heads, &tails, &weights).expect("propagation graph");
    let labels: Vec<i32> = (0..N)
        .map(|row| {
            if row == N - 1 {
                2
            } else if rng.random::<f64>() < 0.05 {
                rng.random_range(0..6)
            } else {
                -1
            }
        })
        .collect();
    push_propagate(
        sections,
        "propagate/random/share_false",
        &graph,
        labels.clone(),
        false,
    );
    push_propagate(
        sections,
        "propagate/random/share_true",
        &graph,
        labels,
        true,
    );
    push_propagate(sections, "propagate/no_seeds", &graph, vec![-1; N], true);

    // Each sweep labels one more row, so the remaining count never repeats and the sweep cap binds.
    let path_heads: Vec<usize> = (0..N - 1).flat_map(|row| [row, row + 1]).collect();
    let path_tails: Vec<usize> = (0..N - 1).flat_map(|row| [row + 1, row]).collect();
    let path_weights = vec![1.0_f32; 2 * (N - 1)];
    let path = HostCsr::from_coo(N, &path_heads, &path_tails, &path_weights).expect("path graph");
    let mut path_labels = vec![-1; N];
    path_labels[0] = 0;
    push_propagate(
        sections,
        "propagate/path_sweep_cap",
        &path,
        path_labels,
        false,
    );
}

fn base_csr() -> HostCsr {
    // Path 0-1-2-3 with unit weights.
    HostCsr {
        n: 4,
        indptr: vec![0, 1, 3, 5, 6],
        indices: vec![1, 0, 2, 1, 3, 2],
        weights: vec![1.0; 6],
    }
}

fn assert_invalid(graph: HostCsr) {
    assert_eq!(
        pool(4).install(|| graph.validate()),
        Err(UmapError::InvalidInput(INVALID_CSR.into()))
    );
}

#[test]
fn recursive_host_bits_match_head_fixture_under_one_and_four_threads() {
    let expected = read_fixture();
    for threads in [1, 4] {
        let actual = pool(threads).install(host_sections);
        assert_eq!(
            actual.iter().map(|(name, _)| name).collect::<Vec<_>>(),
            expected.iter().map(|(name, _)| name).collect::<Vec<_>>(),
            "section list differs under {threads} threads"
        );
        for ((name, bytes), (_, expected_bytes)) in actual.iter().zip(&expected) {
            assert!(
                bytes == expected_bytes,
                "{name} differs bit-for-bit under {threads} threads"
            );
        }
    }
}

#[test]
#[ignore = "regenerates tests/fixtures/recursive_host_bits.bin from the current implementation"]
fn generate_recursive_host_bits_fixture() {
    let single = pool(1).install(host_sections);
    let four = pool(4).install(host_sections);
    assert!(single == four, "reference outputs depend on thread count");
    let path = fixture_path();
    fs::create_dir_all(path.parent().expect("fixture directory"))
        .expect("create fixture directory");
    fs::write(&path, encode_fixture(&single)).expect("write fixture");
}

#[test]
fn csr_accepts_canonical_graphs_under_one_and_four_threads() {
    let mut rng = StdRng::seed_from_u64(0x4000);
    let (mut heads, mut tails, mut weights) = random_coo(&mut rng, 41, 600);
    symmetrize(&mut heads, &mut tails, &mut weights);
    let random = HostCsr::from_coo(41, &heads, &tails, &weights).expect("symmetric random graph");
    for threads in [1, 4] {
        assert_eq!(pool(threads).install(|| base_csr().validate()), Ok(()));
        assert_eq!(pool(threads).install(|| random.validate()), Ok(()));
    }
}

#[test]
fn csr_header_defects_are_rejected_under_four_threads() {
    // n + 1 != indptr.len()
    let mut count = base_csr();
    count.n = 5;
    // indptr[0] != 0
    let mut first = base_csr();
    first.indptr[0] = 1;
    // weights.len() != indices.len()
    let mut weights = base_csr();
    weights.weights.pop();
    // indptr.last() != indices.len()
    let mut last = base_csr();
    last.indptr[4] = 5;
    // indptr decreases
    let mut decreasing = base_csr();
    decreasing.indptr[2] = 0;
    // indptr entry beyond indices.len()
    let mut beyond = base_csr();
    beyond.indptr = vec![0, 1, 3, 7, 6];
    for graph in [count, first, weights, last, decreasing, beyond] {
        assert_invalid(graph);
    }
}

#[test]
fn csr_unsorted_row_is_rejected_under_four_threads() {
    let mut graph = base_csr();
    // Row 2 is [1, 3]; reversed to [3, 1].
    graph.indices[3..5].reverse();
    assert_invalid(graph);
}

#[test]
fn csr_duplicate_column_is_rejected_under_four_threads() {
    let mut graph = base_csr();
    // Row 1 is [0, 2]; becomes [0, 0].
    graph.indices[2] = 0;
    assert_invalid(graph);
}

#[test]
fn csr_self_loop_is_rejected_under_four_threads() {
    let mut graph = base_csr();
    // Row 1 is [0, 2]; becomes [1, 2], whose column 1 is the row itself.
    graph.indices[1] = 1;
    assert_invalid(graph);
}

#[test]
fn csr_out_of_range_column_is_rejected_under_four_threads() {
    let mut graph = base_csr();
    // Row 3 is [2]; becomes [7] with n = 4.
    graph.indices[5] = 7;
    assert_invalid(graph);
}

#[test]
fn csr_nonpositive_weight_is_rejected_under_four_threads() {
    for weight in [0.0_f32, -1.0] {
        let mut graph = base_csr();
        graph.weights[0] = weight;
        assert_invalid(graph);
    }
}

#[test]
fn csr_nonfinite_weight_is_rejected_under_four_threads() {
    for weight in [f32::NAN, f32::INFINITY] {
        let mut graph = base_csr();
        graph.weights[0] = weight;
        assert_invalid(graph);
    }
}

#[test]
fn csr_asymmetric_row_is_rejected_under_four_threads() {
    // Row 0 points to 1, but row 1 does not point back.
    assert_invalid(HostCsr {
        n: 3,
        indptr: vec![0, 1, 1, 1],
        indices: vec![1],
        weights: vec![1.0],
    });
}
