//! Morton (Z-order) linear Barnes-Hut tree stored in a contiguous arena.
//!
//! The build quantizes the points into per-axis integer coordinates, interleaves them into
//! Morton codes, sorts a `(code, index)` permutation, walks the sorted codes depth first,
//! and packs each internal node's children into 4-wide Structure-of-Arrays (SoA) sibling
//! groups for branchless SIMD-friendly traversal.

use core::{array, ops::AddAssign};

use alloc::vec::Vec;

use num_traits::float::FloatCore;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{
    ForceKernel,
    morton::{Dim, Morton, MortonWord, quantize},
};

/// Minimum number of items per rayon job.
#[cfg(feature = "parallel")]
const ARENA_MIN_CHUNK: usize = 4096;

/// `first_child` sentinel returned by test helper for a leaf.
#[cfg(test)]
const SENTINEL: u32 = u32::MAX;

/// Relative tolerance of [`check_coms_within_cells`].
const SLACK_FRACTION: f64 = 0.03;

/// A cell of the tree stored in depth-first pre-order.
///
/// Every subtree occupies the contiguous index range `[idx, next)`. A leaf has
/// `next == idx + 1` and `half_width_sq == -inf`; an internal node's first child
/// lies at `idx + 1` and subsequent siblings follow the `next` chain up to `node.next`.
#[derive(Debug)]
struct Node<T, const D: usize> {
    /// Center of mass of the points in the cell.
    center_of_mass: [T; D],
    /// Total mass of the points in the cell.
    mass: T,
    /// Squared maximum half-width of an internal cell, or `-inf` for a leaf.
    half_width_sq: T,
    /// Arena index of the next node after this cell's subtree (`idx + 1` for a leaf).
    next: u32,
}

/// Geometric data for up to 4 sibling cells in Structure-of-Arrays layout.
///
/// For `f32` in 2D this struct occupies 64 bytes (one cache line) and is
/// 16-byte aligned so each 4-lane array maps directly to a 128-bit SIMD vector.
#[derive(Debug)]
#[repr(C, align(16))]
struct GroupGeom<T, const D: usize> {
    /// Center of mass per axis across the 4 lanes: `com[axis][lane]`.
    com: [[T; 4]; D],
    /// Total mass per lane (`0` for empty padding lanes).
    mass: [T; 4],
    /// Squared maximum half-width per lane (`-inf` for leaves and padding lanes).
    half_width_sq: [T; 4],
}

/// A Morton linear Barnes-Hut tree over `D`-dimensional points, for `D` from 2 to 7.
///
/// `W` is the Morton code word, `u64` for `D <= 4` and `u128` otherwise.
#[derive(Debug)]
pub struct BarnesHutTree<T, W, const D: usize>
where
    W: MortonWord,
{
    nodes: Vec<Node<T, D>>,
    /// Number of points in the tree.
    root_count: usize,
    /// Starting group index of the root's children in `groups`.
    root_group: u32,
    /// 4-wide SoA sibling groups in depth-first post-order (excluding the root).
    groups: Vec<GroupGeom<T, D>>,
    /// Child starting group index per lane of each [`GroupGeom`].
    links: Vec<[u32; 4]>,
    /// Number of contiguous groups in the span starting at each group index (used for `D > 2`).
    group_spans: Vec<u8>,
    /// Reusable mapping from internal `nodes` index to its starting group index.
    node_first_group: Vec<u32>,
    /// Half-open window of each node in `sorted`.
    ranges: Vec<(u32, u32)>,
    /// `(Morton code, point index)` pairs in Z-order.
    sorted: Vec<(W, u32)>,
    /// Reusable depth-first build stack of half-open windows in `sorted`.
    build_stack: Vec<(u32, u32)>,
}

/// Returns the per-axis minimum and maximum of the points.
fn bounding_box<T, const D: usize>(y_chunks: &[[T; D]]) -> ([T; D], [T; D])
where
    T: FloatCore + Send + Sync,
{
    let identity = || ([T::max_value(); D], [-T::max_value(); D]);
    let widen = |(mut min, mut max): ([T; D], [T; D]), point: &[T; D]| {
        for axis in 0..D {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }

        (min, max)
    };

    #[cfg(feature = "parallel")]
    {
        y_chunks
            .par_iter()
            .with_min_len(ARENA_MIN_CHUNK)
            .fold(identity, widen)
            .reduce(identity, |(mut min_a, mut max_a), (min_b, max_b)| {
                for axis in 0..D {
                    min_a[axis] = min_a[axis].min(min_b[axis]);
                    max_a[axis] = max_a[axis].max(max_b[axis]);
                }

                (min_a, max_a)
            })
    }
    #[cfg(not(feature = "parallel"))]
    {
        y_chunks.iter().fold(identity(), widen)
    }
}

impl<T, W, const D: usize> BarnesHutTree<T, W, D>
where
    T: FloatCore + Send + Sync + AddAssign,
    W: MortonWord,
{
    /// Creates an empty tree.
    pub fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            root_count: 0,
            root_group: 0,
            groups: Vec::new(),
            links: Vec::new(),
            group_spans: Vec::new(),
            node_first_group: Vec::new(),
            ranges: Vec::new(),
            sorted: Vec::new(),
            build_stack: Vec::new(),
        }
    }

    /// Returns the number of points in the tree.
    pub fn root_count(&self) -> usize {
        self.root_count
    }

    /// Builds a tree over `points`, a flat buffer of `masses.len()` points of `D` components
    /// each, weighted by `masses`.
    ///
    /// Every mass must be strictly positive.
    ///
    /// # Panics
    ///
    /// If `points.len() != masses.len() * D`.
    pub fn new(points: &[T], masses: &[T]) -> Self
    where
        Dim<D>: Morton<D, Word = W>,
    {
        let mut tree = Self::empty();
        tree.rebuild(points, masses);

        tree
    }

    /// Builds a tree over `points`, a flat buffer of `D`-component points, with unit mass per
    /// point.
    ///
    /// # Panics
    ///
    /// If `points.len() % D != 0`.
    pub fn new_uniform(points: &[T]) -> Self
    where
        Dim<D>: Morton<D, Word = W>,
    {
        let mut tree = Self::empty();
        tree.rebuild_uniform(points);

        tree
    }

    /// Rebuilds the tree in place over `points` weighted by `masses`, reusing its buffers.
    ///
    /// Every mass must be strictly positive.
    ///
    /// # Panics
    ///
    /// If `points.len() != masses.len() * D`.
    pub fn rebuild(&mut self, points: &[T], masses: &[T])
    where
        Dim<D>: Morton<D, Word = W>,
    {
        assert_eq!(
            points.len(),
            masses.len() * D,
            "points must hold masses.len() points of D components each"
        );
        self.rebuild_impl(points, masses.len(), |index| masses[index]);
    }

    /// Rebuilds the tree in place over `points` with unit mass per point, reusing its buffers.
    ///
    /// # Panics
    ///
    /// If `points.len() % D != 0`.
    pub fn rebuild_uniform(&mut self, points: &[T])
    where
        Dim<D>: Morton<D, Word = W>,
    {
        assert_eq!(
            points.len() % D,
            0,
            "points must hold a whole number of D-component points"
        );
        self.rebuild_impl(points, points.len() / D, |_| T::one());
    }

    /// Rebuilds the tree over `n_samples` points, with `mass_of` returning the mass of each.
    fn rebuild_impl<F>(&mut self, points: &[T], n_samples: usize, mass_of: F)
    where
        Dim<D>: Morton<D, Word = W>,
        F: Fn(usize) -> T + Sync,
    {
        let bits = <Dim<D> as Morton<D>>::BITS;

        self.nodes.clear();
        self.groups.clear();
        self.links.clear();
        self.group_spans.clear();
        self.node_first_group.clear();
        self.ranges.clear();
        self.sorted.clear();
        self.build_stack.clear();
        self.root_count = n_samples;
        self.root_group = 0;

        if n_samples == 0 {
            return;
        }

        let (y_chunks, _) = points.as_chunks::<D>();

        let (min, max) = bounding_box::<T, D>(y_chunks);
        let extent: [T; D] = array::from_fn(|axis| max[axis] - min[axis]);
        let scale = T::from(1u64 << bits).unwrap();
        let max_bucket = ((1u64 << bits) - 1) as u32;
        let inv_scale: [T; D] = array::from_fn(|axis| {
            if extent[axis] > T::zero() {
                scale / extent[axis]
            } else {
                T::zero()
            }
        });

        // A cell at level `l` has a half-width of `max_extent / 2^(l + 1)`.
        let max_extent = extent.iter().copied().fold(T::zero(), T::max);
        let mut level_half_width_sq = [T::zero(); 33];
        for (level, slot) in level_half_width_sq
            .iter_mut()
            .enumerate()
            .take(bits as usize)
        {
            let half_width = max_extent / T::from(1u64 << (level + 1)).unwrap();
            *slot = half_width * half_width;
        }

        let encode_at = |i: usize| {
            let point = &y_chunks[i];
            let code = <Dim<D> as Morton<D>>::encode(quantize::<T, D>(
                point, &min, &inv_scale, max_bucket,
            ));

            (code, i as u32)
        };
        #[cfg(feature = "parallel")]
        {
            self.sorted.par_extend(
                (0..n_samples)
                    .into_par_iter()
                    .with_min_len(ARENA_MIN_CHUNK)
                    .map(&encode_at),
            );
            self.sorted.par_sort_unstable_by_key(|&(code, _)| code);
        }
        #[cfg(not(feature = "parallel"))]
        {
            self.sorted.extend((0..n_samples).map(&encode_at));
            self.sorted.sort_unstable_by_key(|&(code, _)| code);
        }

        let sorted = &self.sorted;
        let nodes = &mut self.nodes;
        let node_first_group = &mut self.node_first_group;
        let ranges = &mut self.ranges;
        let build_stack = &mut self.build_stack;

        // A tree over `n` points holds at most `2n - 1` nodes.
        nodes.reserve(2 * n_samples - 1);
        ranges.reserve(2 * n_samples - 1);
        build_stack.push((0, n_samples as u32));

        // Ancestors whose subtrees are still open: `(parent_node_idx, remaining_children)`.
        // Internal node levels strictly increase in `0..bits` (bits <= 32).
        let mut open_parents = [(0u32, 0u8); 33];
        let mut open_len = 0usize;

        let mut total_groups = 0usize;

        while let Some((start, end)) = build_stack.pop() {
            let idx = nodes.len() as u32;
            let first_code = sorted[start as usize].0;
            let last_code = sorted[(end - 1) as usize].0;

            // Leaf: a single point, or points sharing the same code.
            if end - start <= 1 || first_code == last_code {
                nodes.push(Node {
                    center_of_mass: [T::zero(); D],
                    mass: T::zero(),
                    half_width_sq: T::neg_infinity(),
                    next: idx + 1,
                });
                ranges.push((start, end));

                let end_idx = nodes.len() as u32;
                while open_len > 0 {
                    let top = &mut open_parents[open_len - 1];
                    top.1 -= 1;
                    if top.1 == 0 {
                        nodes[top.0 as usize].next = end_idx;
                        open_len -= 1;
                    } else {
                        break;
                    }
                }
                continue;
            }

            // Level of the highest `D`-bit group in which the codes of the range differ.
            let xor = first_code ^ last_code;
            let highest_diff = xor.msb_position();
            let level = (bits - 1) - highest_diff / D as u32;
            let shift = D as u32 * (bits - 1 - level);

            nodes.push(Node {
                center_of_mass: [T::zero(); D],
                mass: T::zero(),
                half_width_sq: level_half_width_sq[level as usize],
                next: 0,
            });
            ranges.push((start, end));

            let stack_base = build_stack.len();
            let mut child_start = start;
            while child_start < end {
                let prefix = sorted[child_start as usize].0 >> shift;
                let child_end = if end - child_start > 32 {
                    child_start
                        + sorted[child_start as usize..end as usize]
                            .partition_point(|&(code, _)| (code >> shift) == prefix)
                            as u32
                } else {
                    let mut ce = child_start + 1;
                    while ce < end && (sorted[ce as usize].0 >> shift) == prefix {
                        ce += 1;
                    }
                    ce
                };
                build_stack.push((child_start, child_end));
                child_start = child_end;
            }
            let child_count = (build_stack.len() - stack_base) as u8;
            debug_assert!(child_count >= 2);
            debug_assert!(child_count as usize <= <Dim<D> as Morton<D>>::CHILDREN);
            total_groups += (child_count as usize).div_ceil(4);
            // Reverse so children are emitted in ascending Z-order in pre-order DFS.
            build_stack[stack_base..].reverse();
            open_parents[open_len] = (idx, child_count);
            open_len += 1;
        }
        debug_assert_eq!(open_len, 0);

        let mass_ref = &mass_of;
        let aggregate_leaf =
            |(idx, (node, &(start, end))): (usize, (&mut Node<T, D>, &(u32, u32)))| {
                if node.next as usize != idx + 1 {
                    return;
                }
                if end - start == 1 {
                    let index = sorted[start as usize].1 as usize;
                    node.mass = mass_ref(index);
                    node.center_of_mass = y_chunks[index];
                    return;
                }
                let mut center = [T::zero(); D];
                let mut total = T::zero();
                for slot in start..end {
                    let index = sorted[slot as usize].1 as usize;
                    let weight = mass_ref(index);
                    total += weight;
                    let point = &y_chunks[index];
                    center
                        .iter_mut()
                        .zip(point.iter())
                        .for_each(|(ci, pi)| *ci += weight * *pi);
                }
                let inverse = total.recip();
                center
                    .iter_mut()
                    .for_each(|value| *value = *value * inverse);
                node.mass = total;
                node.center_of_mass = center;
            };
        #[cfg(feature = "parallel")]
        nodes
            .par_iter_mut()
            .zip(ranges.par_iter())
            .enumerate()
            .with_min_len(ARENA_MIN_CHUNK)
            .for_each(aggregate_leaf);
        #[cfg(not(feature = "parallel"))]
        nodes
            .iter_mut()
            .zip(ranges.iter())
            .enumerate()
            .for_each(aggregate_leaf);

        let zero = T::zero();
        let neg_inf = T::neg_infinity();
        let groups = &mut self.groups;
        let links = &mut self.links;
        let group_spans = &mut self.group_spans;
        groups.reserve(total_groups);
        links.reserve(total_groups);
        if const { D > 2 } {
            group_spans.reserve(total_groups);
        }
        node_first_group.resize(nodes.len(), 0);

        // Bottom-up aggregation fused with sequential post-order packing of each
        // internal node's children into 4-wide SoA groups while children are hot in L1.
        for node in (0..nodes.len()).rev() {
            let end = nodes[node].next as usize;
            if end == node + 1 {
                continue;
            }
            let g0 = groups.len() as u32;
            node_first_group[node] = g0;
            let first_com = nodes[node + 1].center_of_mass;
            let mut center = [zero; D];
            let mut total = zero;
            let mut child_idx = node + 1;
            let mut n_groups = 0u8;
            while child_idx < end {
                let mut com: [[T; 4]; D] = array::from_fn(|axis| [first_com[axis]; 4]);
                let mut mass = [zero; 4];
                let mut half_width_sq = [neg_inf; 4];
                let mut child_links = [0u32; 4];
                for lane in 0..4 {
                    if child_idx >= end {
                        break;
                    }
                    let child = &nodes[child_idx];
                    let cmass = child.mass;
                    total += cmass;
                    for axis in 0..D {
                        let c = child.center_of_mass[axis];
                        center[axis] += c * cmass;
                        com[axis][lane] = c;
                    }
                    mass[lane] = cmass;
                    half_width_sq[lane] = child.half_width_sq;
                    child_links[lane] = node_first_group[child_idx];
                    child_idx = child.next as usize;
                }
                groups.push(GroupGeom {
                    com,
                    mass,
                    half_width_sq,
                });
                links.push(child_links);
                if const { D > 2 } {
                    group_spans.push(0);
                }
                n_groups += 1;
            }
            if const { D > 2 } {
                group_spans[g0 as usize] = n_groups;
            }
            let inverse = total.recip();
            for value in &mut center {
                *value = *value * inverse;
            }
            nodes[node].mass = total;
            nodes[node].center_of_mass = center;
        }
        self.root_group = node_first_group[0];

        debug_assert_eq!(
            nodes
                .iter()
                .zip(ranges.iter())
                .enumerate()
                .filter(|&(idx, (node, _))| node.next as usize == idx + 1)
                .map(|(_, (_, &(start, end)))| (end - start) as u64)
                .sum::<u64>() as usize,
            n_samples,
            "arena lost or invented points"
        );

        debug_assert!(check_coms_within_cells::<T, W, D>(
            nodes, ranges, sorted, &min, &extent, bits
        ));
    }

    /// Accumulates the t-SNE repulsive force on point `index` of `y` into `negative_forces_row`,
    /// and its contribution to the normalization term into `q_sum`.
    ///
    /// A cell is summarized by its center of mass when it is a leaf or passes the theta test,
    /// `theta_sq` being the squared threshold. `stack` is the traversal scratch, at least as
    /// long as [`Morton::Stack`].
    ///
    /// # Panics
    ///
    /// If `index >= y.len() / D`, or if `stack` is shorter than [`Morton::Stack`].
    pub fn compute_non_edge_forces(
        &self,
        index: usize,
        theta_sq: T,
        y: &[T],
        negative_forces_row: &mut [T; D],
        q_sum: &mut T,
        stack: &mut [u32],
    ) {
        let Some(root) = self.nodes.first() else {
            return;
        };
        let (y_chunks, _) = y.as_chunks::<D>();
        let query = y_chunks[index];
        let zero = T::zero();
        let one = T::one();
        let theta_sq = theta_sq.max(zero);

        // Evaluate the root cell before descending into its 4-wide child groups.
        let mut root_disp = [zero; D];
        let mut root_dist = zero;
        for axis in 0..D {
            let delta = query[axis] - root.center_of_mass[axis];
            root_disp[axis] = delta;
            root_dist += delta * delta;
        }
        let open_root = root.half_width_sq >= theta_sq * root_dist;
        if !open_root {
            if root_dist > zero {
                let inverse = (one + root_dist).recip();
                let mut magnitude = root.mass * inverse;
                *q_sum += magnitude;
                magnitude = magnitude * inverse;
                for axis in 0..D {
                    negative_forces_row[axis] += magnitude * root_disp[axis];
                }
            }
            return;
        }

        let groups = self.groups.as_slice();
        let links = self.links.as_slice();
        let spans = self.group_spans.as_slice();

        let query_splat: [[T; 4]; D] = array::from_fn(|axis| [query[axis]; 4]);
        let theta_vec = [theta_sq; 4];
        let one_vec = [one; 4];

        let mut acc_q = [zero; 4];
        let mut acc_force = [[zero; 4]; D];

        let mut top = 0usize;
        stack[top] = self.root_group;
        top += 1;

        while top > 0 {
            top -= 1;
            let g0 = stack[top] as usize;
            let g_end = if const { D <= 2 } {
                g0 + 1
            } else {
                g0 + spans[g0] as usize
            };

            for g in g0..g_end {
                let group = &groups[g];
                let mut disp = [[zero; 4]; D];
                let mut dist_sq = [zero; 4];
                for axis in 0..D {
                    let q = query_splat[axis];
                    let c = group.com[axis];
                    let d = [q[0] - c[0], q[1] - c[1], q[2] - c[2], q[3] - c[3]];
                    disp[axis] = d;
                    dist_sq = [
                        dist_sq[0] + d[0] * d[0],
                        dist_sq[1] + d[1] * d[1],
                        dist_sq[2] + d[2] * d[2],
                        dist_sq[3] + d[3] * d[3],
                    ];
                }

                let hw = group.half_width_sq;
                let mass = group.mass;
                let open = [
                    hw[0] >= theta_vec[0] * dist_sq[0],
                    hw[1] >= theta_vec[1] * dist_sq[1],
                    hw[2] >= theta_vec[2] * dist_sq[2],
                    hw[3] >= theta_vec[3] * dist_sq[3],
                ];
                let eff_mass = [
                    if (!open[0]) & (dist_sq[0] > zero) {
                        mass[0]
                    } else {
                        zero
                    },
                    if (!open[1]) & (dist_sq[1] > zero) {
                        mass[1]
                    } else {
                        zero
                    },
                    if (!open[2]) & (dist_sq[2] > zero) {
                        mass[2]
                    } else {
                        zero
                    },
                    if (!open[3]) & (dist_sq[3] > zero) {
                        mass[3]
                    } else {
                        zero
                    },
                ];

                let inv = [
                    (one_vec[0] + dist_sq[0]).recip(),
                    (one_vec[1] + dist_sq[1]).recip(),
                    (one_vec[2] + dist_sq[2]).recip(),
                    (one_vec[3] + dist_sq[3]).recip(),
                ];
                let mag = [
                    eff_mass[0] * inv[0],
                    eff_mass[1] * inv[1],
                    eff_mass[2] * inv[2],
                    eff_mass[3] * inv[3],
                ];
                acc_q = [
                    acc_q[0] + mag[0],
                    acc_q[1] + mag[1],
                    acc_q[2] + mag[2],
                    acc_q[3] + mag[3],
                ];
                let mag2 = [
                    mag[0] * inv[0],
                    mag[1] * inv[1],
                    mag[2] * inv[2],
                    mag[3] * inv[3],
                ];
                for axis in 0..D {
                    let d = disp[axis];
                    acc_force[axis] = [
                        acc_force[axis][0] + mag2[0] * d[0],
                        acc_force[axis][1] + mag2[1] * d[1],
                        acc_force[axis][2] + mag2[2] * d[2],
                        acc_force[axis][3] + mag2[3] * d[3],
                    ];
                }

                let mask = u8::from(open[0])
                    | (u8::from(open[1]) << 1)
                    | (u8::from(open[2]) << 2)
                    | (u8::from(open[3]) << 3);
                if mask != 0 {
                    let child_links = links[g];
                    if let Some(dst) = stack.get_mut(top..top + 4) {
                        let mut k = 0usize;
                        dst[k] = child_links[0];
                        k += usize::from(mask & 1);
                        dst[k] = child_links[1];
                        k += usize::from((mask >> 1) & 1);
                        dst[k] = child_links[2];
                        k += usize::from((mask >> 2) & 1);
                        dst[k] = child_links[3];
                        k += usize::from((mask >> 3) & 1);
                        top += k;
                    } else {
                        for (lane, &child) in child_links.iter().enumerate() {
                            if (mask >> lane) & 1 != 0 {
                                stack[top] = child;
                                top += 1;
                            }
                        }
                    }
                }
            }
        }

        finish_lane_accumulators(&acc_q, &acc_force, negative_forces_row, q_sum);
    }

    /// Accumulates the force on `query` into `force`, applying `kernel` to every summarized
    /// cell.
    ///
    /// A cell is summarized when it is a leaf or passes the theta test. Cells at zero distance
    /// from the query are skipped. With `theta == 0` the traversal reaches every leaf. `stack`
    /// is the traversal scratch, at least as long as [`Morton::Stack`].
    ///
    /// # Panics
    ///
    /// If `query.len() < D`, or if `stack` is shorter than [`Morton::Stack`].
    pub fn accumulate_forces<K>(
        &self,
        query: &[T],
        theta: T,
        kernel: &K,
        force: &mut [T; D],
        stack: &mut [u32],
    ) where
        K: ForceKernel<T, D>,
    {
        let Some(root) = self.nodes.first() else {
            return;
        };
        assert!(query.len() >= D, "query must hold at least D components");

        let query: [T; D] = array::from_fn(|axis| query[axis]);
        let zero = T::zero();
        let theta_sq = theta * theta;
        let mut acc_force = *force;

        let mut root_disp = [zero; D];
        let mut root_dist = zero;
        for axis in 0..D {
            let delta = query[axis] - root.center_of_mass[axis];
            root_disp[axis] = delta;
            root_dist += delta * delta;
        }
        let open_root = root.half_width_sq >= theta_sq * root_dist;
        if !open_root {
            if root_dist > zero {
                let is_leaf = root.half_width_sq < zero;
                kernel.accumulate(&root_disp, root_dist, root.mass, is_leaf, &mut acc_force);
            }
            *force = acc_force;
            return;
        }

        let groups = self.groups.as_slice();
        let links = self.links.as_slice();
        let spans = self.group_spans.as_slice();

        let query_splat: [[T; 4]; D] = array::from_fn(|axis| [query[axis]; 4]);
        let theta_vec = [theta_sq; 4];

        let mut top = 0usize;
        stack[top] = self.root_group;
        top += 1;

        while top > 0 {
            top -= 1;
            let g0 = stack[top] as usize;
            let g_end = if const { D <= 2 } {
                g0 + 1
            } else {
                g0 + spans[g0] as usize
            };

            for g in g0..g_end {
                let group = &groups[g];
                let mut disp = [[zero; 4]; D];
                let mut dist_sq = [zero; 4];
                for axis in 0..D {
                    let q = query_splat[axis];
                    let c = group.com[axis];
                    let d = [q[0] - c[0], q[1] - c[1], q[2] - c[2], q[3] - c[3]];
                    disp[axis] = d;
                    dist_sq = [
                        dist_sq[0] + d[0] * d[0],
                        dist_sq[1] + d[1] * d[1],
                        dist_sq[2] + d[2] * d[2],
                        dist_sq[3] + d[3] * d[3],
                    ];
                }

                let hw = group.half_width_sq;
                let mass = group.mass;
                let open = [
                    hw[0] >= theta_vec[0] * dist_sq[0],
                    hw[1] >= theta_vec[1] * dist_sq[1],
                    hw[2] >= theta_vec[2] * dist_sq[2],
                    hw[3] >= theta_vec[3] * dist_sq[3],
                ];
                for lane in 0..4 {
                    let d2 = dist_sq[lane];
                    if (!open[lane]) & (d2 > zero) & (mass[lane] > zero) {
                        let lane_disp: [T; D] = array::from_fn(|axis| disp[axis][lane]);
                        kernel.accumulate(
                            &lane_disp,
                            d2,
                            mass[lane],
                            hw[lane] < zero,
                            &mut acc_force,
                        );
                    }
                }

                let mask = u8::from(open[0])
                    | (u8::from(open[1]) << 1)
                    | (u8::from(open[2]) << 2)
                    | (u8::from(open[3]) << 3);
                if mask != 0 {
                    let child_links = links[g];
                    if let Some(dst) = stack.get_mut(top..top + 4) {
                        let mut k = 0usize;
                        dst[k] = child_links[0];
                        k += usize::from(mask & 1);
                        dst[k] = child_links[1];
                        k += usize::from((mask >> 1) & 1);
                        dst[k] = child_links[2];
                        k += usize::from((mask >> 2) & 1);
                        dst[k] = child_links[3];
                        k += usize::from((mask >> 3) & 1);
                        top += k;
                    } else {
                        for (lane, &child) in child_links.iter().enumerate() {
                            if (mask >> lane) & 1 != 0 {
                                stack[top] = child;
                                top += 1;
                            }
                        }
                    }
                }
            }
        }

        *force = acc_force;
    }

    /// Computes the force on every `D`-component row of `queries` with
    /// [`BarnesHutTree::accumulate_forces`], overwriting the matching row of `out`.
    ///
    /// # Panics
    ///
    /// If `queries.len() % D != 0`, or `out.len() != queries.len()`.
    pub fn accumulate_all<K>(&self, queries: &[T], theta: T, kernel: &K, out: &mut [T])
    where
        K: ForceKernel<T, D> + Sync,
        Dim<D>: Morton<D, Word = W>,
    {
        assert_eq!(
            queries.len() % D,
            0,
            "queries must hold a whole number of D-component points"
        );
        assert_eq!(queries.len(), out.len(), "out must match queries in length");

        let compute_row = |stack: &mut [u32], (row, query): (&mut [T], &[T])| {
            let mut force = [T::zero(); D];
            self.accumulate_forces(query, theta, kernel, &mut force, stack);
            row.copy_from_slice(&force);
        };
        #[cfg(feature = "parallel")]
        out.par_chunks_mut(D)
            .zip(queries.par_chunks(D))
            .with_min_len(ARENA_MIN_CHUNK)
            .for_each_init(<Dim<D> as Morton<D>>::empty_stack, |stack, item| {
                compute_row(stack.as_mut(), item)
            });
        #[cfg(not(feature = "parallel"))]
        {
            let mut stack = <Dim<D> as Morton<D>>::empty_stack();
            out.chunks_mut(D)
                .zip(queries.chunks(D))
                .for_each(|item| compute_row(stack.as_mut(), item));
        }
    }
}

/// Horizontally reduces 4-lane traversal accumulators into the scalar outputs.
///
/// Kept out-of-line so the caller's inner loop seeds 4-wide lane vectorization
/// across `[T; 4]` rather than pairing adjacent output axes.
#[inline(never)]
fn finish_lane_accumulators<T: FloatCore + AddAssign, const D: usize>(
    acc_q: &[T; 4],
    acc_force: &[[T; 4]; D],
    negative_forces_row: &mut [T; D],
    q_sum: &mut T,
) {
    *q_sum += (acc_q[0] + acc_q[1]) + (acc_q[2] + acc_q[3]);
    for axis in 0..D {
        negative_forces_row[axis] +=
            (acc_force[axis][0] + acc_force[axis][1]) + (acc_force[axis][2] + acc_force[axis][3]);
    }
}

/// Returns whether the center of mass of every node lies inside its cell.
fn check_coms_within_cells<T, W, const D: usize>(
    nodes: &[Node<T, D>],
    ranges: &[(u32, u32)],
    sorted: &[(W, u32)],
    min: &[T; D],
    extent: &[T; D],
    bits: u32,
) -> bool
where
    T: FloatCore,
    W: MortonWord,
    Dim<D>: Morton<D, Word = W>,
{
    let slack_fraction = T::from(SLACK_FRACTION).unwrap();

    nodes
        .iter()
        .zip(ranges.iter())
        .all(|(node, &(start, end))| {
            let first_code = sorted[start as usize].0;
            let last_code = sorted[(end - 1) as usize].0;
            let level = if end - start <= 1 || first_code == last_code {
                bits
            } else {
                (bits - 1) - (first_code ^ last_code).msb_position() / D as u32
            };
            let coords = <Dim<D> as Morton<D>>::decode(first_code);
            let cells = T::from(1u64 << level).unwrap();

            (0..D).all(|axis| {
                let width = extent[axis] / cells;
                let cell_index = T::from((coords[axis] as u64) >> (bits - level)).unwrap();
                let low = min[axis] + cell_index * width;
                let high = low + width;
                let magnitude = low.abs().max(high.abs());
                let slack = slack_fraction * (extent[axis] + magnitude) + T::min_positive_value();

                node.center_of_mass[axis] >= low - slack
                    && node.center_of_mass[axis] <= high + slack
            })
        })
}

#[cfg(test)]
impl<T, W, const D: usize> BarnesHutTree<T, W, D>
where
    W: MortonWord,
{
    /// Returns the center of mass of the root.
    pub(crate) fn root_center_of_mass(&self) -> &[T] {
        self.nodes.first().map_or(&[], |node| &node.center_of_mass)
    }

    /// Returns the number of nodes.
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the first child of the root, [`SENTINEL`] for a leaf.
    pub(crate) fn root_first_child(&self) -> u32 {
        self.nodes
            .first()
            .map_or(SENTINEL, |node| if node.next == 1 { SENTINEL } else { 1 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pseudo random points from a linear congruential generator.
    fn lcg_cloud(n: usize, dim: usize, mut state: u64) -> Vec<f32> {
        let mut data = Vec::with_capacity(n * dim);
        for _ in 0..n * dim {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            data.push((state >> 40) as f32 / (1u64 << 24) as f32);
        }

        data
    }

    /// Mean of the points.
    fn mean<const D: usize>(y: &[f32], n: usize) -> [f32; D] {
        let mut sum = [0.0f32; D];
        let (points, _) = y.as_chunks::<D>();
        for point in points {
            for axis in 0..D {
                sum[axis] += point[axis];
            }
        }
        sum.iter_mut().for_each(|value| *value /= n as f32);

        sum
    }

    #[test]
    fn build_conserves_points_and_keeps_coms_in_cells_2d() {
        const N: usize = 2_000;
        let mut data = lcg_cloud(N, 2, 17);
        for value in data.iter_mut() {
            *value += 100.0;
        }
        let arena = BarnesHutTree::<f32, u64, 2>::new_uniform(&data);
        assert_eq!(arena.root_count(), N);
    }

    #[test]
    fn build_conserves_points_3d() {
        const N: usize = 1_500;
        let data = lcg_cloud(N, 3, 23);
        let arena = BarnesHutTree::<f32, u64, 3>::new_uniform(&data);
        assert_eq!(arena.root_count(), N);
    }

    #[test]
    fn root_center_of_mass_equals_the_mean() {
        const N: usize = 1_000;
        let data = lcg_cloud(N, 2, 5);
        let arena = BarnesHutTree::<f32, u64, 2>::new_uniform(&data);
        let expected = mean::<2>(&data, N);
        let root = arena.root_center_of_mass();
        assert!((root[0] - expected[0]).abs() < 1e-3);
        assert!((root[1] - expected[1]).abs() < 1e-3);
    }

    #[test]
    fn duplicate_points_collapse_to_one_leaf() {
        const N: usize = 500;
        let data = vec![3.5f32; N * 2];
        let arena = BarnesHutTree::<f32, u64, 2>::new_uniform(&data);
        assert_eq!(arena.root_count(), N);
        assert_eq!(arena.node_count(), 1);
        assert_eq!(arena.root_first_child(), SENTINEL);
    }

    #[test]
    fn single_point_builds_a_leaf_root() {
        let data = [2.0f32, -1.0];
        let arena = BarnesHutTree::<f32, u64, 2>::new_uniform(&data);
        assert_eq!(arena.root_count(), 1);
        assert_eq!(arena.node_count(), 1);
        let com = arena.root_center_of_mass();
        assert_eq!(com, &[2.0, -1.0]);
    }

    #[test]
    fn empty_input_builds_empty_arena() {
        let arena = BarnesHutTree::<f32, u64, 2>::new_uniform(&[]);
        assert_eq!(arena.root_count(), 0);
        let mut forces = [0.0f32; 2];
        let mut q_sum = 0.0f32;
        let mut stack = <Dim<2> as Morton<2>>::empty_stack();
        arena.compute_non_edge_forces(0, 0.25, &[], &mut forces, &mut q_sum, &mut stack);
        assert_eq!(forces, [0.0, 0.0]);
        assert_eq!(q_sum, 0.0);
    }

    #[test]
    fn build_conserves_points_4d() {
        const N: usize = 1_000;
        let data = lcg_cloud(N, 4, 31);
        let arena = BarnesHutTree::<f32, u64, 4>::new_uniform(&data);
        assert_eq!(arena.root_count(), N);
    }

    #[test]
    fn repulsive_forces_point_away_from_each_other() {
        let data = [-5.0f32, 0.0, 5.0, 0.0];
        let arena = BarnesHutTree::<f32, u64, 2>::new_uniform(&data);
        assert_eq!(arena.root_count(), 2);

        let theta_sq = 0.25;
        let mut stack = <Dim<2> as Morton<2>>::empty_stack();

        let mut forces0 = [0.0f32; 2];
        let mut q_sum0 = 0.0f32;
        arena.compute_non_edge_forces(0, theta_sq, &data, &mut forces0, &mut q_sum0, &mut stack);
        assert!(
            forces0[0] < 0.0,
            "force on point 0 should point away from point 1"
        );
        assert!(q_sum0 > 0.0, "q_sum must be positive");

        let mut forces1 = [0.0f32; 2];
        let mut q_sum1 = 0.0f32;
        arena.compute_non_edge_forces(1, theta_sq, &data, &mut forces1, &mut q_sum1, &mut stack);
        assert!(
            forces1[0] > 0.0,
            "force on point 1 should point away from point 0"
        );
        assert!(q_sum1 > 0.0, "q_sum must be positive");
    }

    #[test]
    fn repulsive_forces_with_multiple_points() {
        let data = [-1.0f32, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
        let arena = BarnesHutTree::<f32, u64, 2>::new_uniform(&data);
        assert_eq!(arena.root_count(), 4);

        let theta_sq = 0.25;
        let mut stack = <Dim<2> as Morton<2>>::empty_stack();

        let mut forces = [0.0f32; 2];
        let mut q_sum = 0.0f32;
        arena.compute_non_edge_forces(0, theta_sq, &data, &mut forces, &mut q_sum, &mut stack);
        assert!(forces[0] < 0.0, "x-force should be negative");
        assert!(forces[1] < 0.0, "y-force should be negative");
        assert!(q_sum > 0.0, "q_sum must be positive");
    }

    #[test]
    fn build_conserves_points_5d() {
        const N: usize = 500;
        let data = lcg_cloud(N, 5, 37);
        let arena = BarnesHutTree::<f32, u128, 5>::new_uniform(&data);
        assert_eq!(arena.root_count(), N);
    }

    #[test]
    fn build_conserves_points_6d() {
        const N: usize = 400;
        let data = lcg_cloud(N, 6, 39);
        let arena = BarnesHutTree::<f32, u128, 6>::new_uniform(&data);
        assert_eq!(arena.root_count(), N);
    }

    #[test]
    fn build_conserves_points_7d() {
        const N: usize = 300;
        let data = lcg_cloud(N, 7, 41);
        let arena = BarnesHutTree::<f32, u128, 7>::new_uniform(&data);
        assert_eq!(arena.root_count(), N);
    }

    #[test]
    fn rebuild_reuses_buffers() {
        let mut arena = BarnesHutTree::<f32, u64, 2>::empty();
        let data1 = lcg_cloud(500, 2, 10);
        arena.rebuild_uniform(&data1);
        assert_eq!(arena.root_count(), 500);
        let com1: Vec<f32> = arena.root_center_of_mass().to_vec();

        let data2 = lcg_cloud(500, 2, 99);
        arena.rebuild_uniform(&data2);
        assert_eq!(arena.root_count(), 500);
        let com2: Vec<f32> = arena.root_center_of_mass().to_vec();

        assert!(com1[0] != com2[0] || com1[1] != com2[1]);
    }

    #[test]
    fn repulsive_forces_in_3d() {
        let data = [0.0f32, 0.0, 0.0, 10.0, 0.0, 0.0, 5.0, 8.66, 0.0];
        let arena = BarnesHutTree::<f32, u64, 3>::new_uniform(&data);
        assert_eq!(arena.root_count(), 3);

        let theta_sq = 0.25;
        let mut stack = <Dim<3> as Morton<3>>::empty_stack();

        let mut forces = [0.0f32; 3];
        let mut q_sum = 0.0f32;
        arena.compute_non_edge_forces(0, theta_sq, &data, &mut forces, &mut q_sum, &mut stack);
        assert!(q_sum > 0.0, "q_sum must be positive");
        let mag = (forces[0] * forces[0] + forces[1] * forces[1] + forces[2] * forces[2]).sqrt();
        assert!(mag > 1e-6, "force magnitude should be nonzero");
    }

    /// Repulsion kernel `mass / (1 + distance_squared)`.
    fn repulse<const D: usize>(
        displacement: &[f32; D],
        distance_squared: f32,
        mass: f32,
        _is_leaf: bool,
        force: &mut [f32; D],
    ) {
        let scale = mass / (1.0 + distance_squared);
        for axis in 0..D {
            force[axis] += scale * displacement[axis];
        }
    }

    /// Direct `O(n^2)` force on every point under [`repulse`].
    fn direct_forces<const D: usize>(y: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n * D];
        for i in 0..n {
            let mut force = [0.0f32; D];
            for j in 0..n {
                if i == j {
                    continue;
                }
                let mut displacement = [0.0f32; D];
                let mut distance_squared = 0.0f32;
                for axis in 0..D {
                    let delta = y[i * D + axis] - y[j * D + axis];
                    displacement[axis] = delta;
                    distance_squared += delta * delta;
                }
                if distance_squared <= 0.0 {
                    continue;
                }
                repulse::<D>(&displacement, distance_squared, 1.0, true, &mut force);
            }
            out[i * D..i * D + D].copy_from_slice(&force);
        }

        out
    }

    #[test]
    fn accumulate_all_matches_direct_sum_at_theta_zero() {
        const N: usize = 400;
        const D: usize = 3;
        let data = lcg_cloud(N, D, 71);
        let tree = BarnesHutTree::<f32, u64, D>::new_uniform(&data);

        let mut got = vec![0.0f32; N * D];
        tree.accumulate_all(&data, 0.0, &repulse::<D>, &mut got);
        let expected = direct_forces::<D>(&data, N);

        for (component, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            let tolerance = 1e-3 * e.abs().max(1.0);
            assert!(
                (g - e).abs() <= tolerance,
                "theta=0 force diverged at component {component}: got {g}, expected {e}"
            );
        }
    }

    #[test]
    fn accumulate_all_agrees_with_per_row_forces() {
        const N: usize = 300;
        const D: usize = 2;
        let data = lcg_cloud(N, D, 13);
        let tree = BarnesHutTree::<f32, u64, D>::new_uniform(&data);

        for &theta in &[0.0f32, 0.5] {
            let mut driver = vec![0.0f32; N * D];
            tree.accumulate_all(&data, theta, &repulse::<D>, &mut driver);

            let mut per_row = vec![0.0f32; N * D];
            let mut stack = <Dim<D> as Morton<D>>::empty_stack();
            for i in 0..N {
                let mut force = [0.0f32; D];
                tree.accumulate_forces(
                    &data[i * D..],
                    theta,
                    &repulse::<D>,
                    &mut force,
                    stack.as_mut(),
                );
                per_row[i * D..i * D + D].copy_from_slice(&force);
            }

            assert_eq!(
                driver, per_row,
                "driver diverged from per-row traversal at theta {theta}"
            );
        }
    }

    /// Reference scalar DFS traversal directly over `tree.nodes` matching the
    /// exact Barnes-Hut criterion without 4-wide SoA packing.
    fn scalar_reference_non_edge_forces<T, W, const D: usize>(
        tree: &BarnesHutTree<T, W, D>,
        query: &[T; D],
        theta_sq: T,
    ) -> ([T; D], T)
    where
        T: FloatCore + AddAssign,
        W: MortonWord,
    {
        let mut force = [T::zero(); D];
        let mut q_sum = T::zero();
        let zero = T::zero();
        let one = T::one();
        let theta_sq = theta_sq.max(zero);
        let mut idx = 0usize;
        while let Some(node) = tree.nodes.get(idx) {
            let mut disp = [zero; D];
            let mut dist = zero;
            for axis in 0..D {
                let delta = query[axis] - node.center_of_mass[axis];
                disp[axis] = delta;
                dist += delta * delta;
            }
            if node.half_width_sq >= theta_sq * dist {
                idx += 1;
                continue;
            }
            if dist > zero {
                let inv = (one + dist).recip();
                let mut mag = node.mass * inv;
                q_sum += mag;
                mag = mag * inv;
                for axis in 0..D {
                    force[axis] += mag * disp[axis];
                }
            }
            idx = node.next as usize;
        }

        (force, q_sum)
    }

    /// Direct `O(n^2)` t-SNE repulsive force and `q_sum` for `f64` points with arbitrary masses.
    fn direct_tsne_f64<const D: usize>(y: &[f64], masses: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = masses.len();
        let mut forces = vec![0.0f64; n * D];
        let mut q_sums = vec![0.0f64; n];
        for i in 0..n {
            for j in 0..n {
                let mut disp = [0.0f64; D];
                let mut dist = 0.0f64;
                for axis in 0..D {
                    let delta = y[i * D + axis] - y[j * D + axis];
                    disp[axis] = delta;
                    dist += delta * delta;
                }
                if dist == 0.0 {
                    continue;
                }
                let inv = (1.0 + dist).recip();
                let mag = masses[j] * inv;
                q_sums[i] += mag;
                let mag2 = mag * inv;
                for axis in 0..D {
                    forces[i * D + axis] += mag2 * disp[axis];
                }
            }
        }

        (forces, q_sums)
    }

    fn lcg_cloud_f64(n: usize, dim: usize, mut state: u64) -> Vec<f64> {
        let mut data = Vec::with_capacity(n * dim);
        for _ in 0..n * dim {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            data.push((u - 0.5) * 20.0);
        }

        data
    }

    #[test]
    fn non_edge_forces_match_scalar_reference_2d_and_3d_f32() {
        for (n, seed) in [(120usize, 101u64), (300, 202)] {
            // 2D f32
            let data2 = lcg_cloud(n, 2, seed);
            let tree2 = BarnesHutTree::<f32, u64, 2>::new_uniform(&data2);
            let mut stack2 = <Dim<2> as Morton<2>>::empty_stack();
            let (chunks2, _) = data2.as_chunks::<2>();
            for &theta_sq in &[0.0f32, 0.25, 0.64] {
                for (i, query) in chunks2.iter().enumerate() {
                    let mut got_f = [0.0f32; 2];
                    let mut got_q = 0.0f32;
                    tree2.compute_non_edge_forces(
                        i,
                        theta_sq,
                        &data2,
                        &mut got_f,
                        &mut got_q,
                        stack2.as_mut(),
                    );
                    let (ref_f, ref_q) = scalar_reference_non_edge_forces(&tree2, query, theta_sq);
                    let q_tol = 1e-5 * ref_q.abs().max(1.0);
                    assert!(
                        (got_q - ref_q).abs() <= q_tol,
                        "2D f32 q_sum mismatch at i={i} theta_sq={theta_sq}: got {got_q}, ref {ref_q}"
                    );
                    for axis in 0..2 {
                        let f_tol = 1e-5 * ref_q.abs().max(1.0);
                        assert!(
                            (got_f[axis] - ref_f[axis]).abs() <= f_tol,
                            "2D f32 force[{axis}] mismatch at i={i} theta_sq={theta_sq}: got {}, ref {}",
                            got_f[axis],
                            ref_f[axis]
                        );
                    }
                }
            }

            // 3D f32 (exercises multi-group spans D > 2)
            let data3 = lcg_cloud(n, 3, seed + 1);
            let tree3 = BarnesHutTree::<f32, u64, 3>::new_uniform(&data3);
            let mut stack3 = <Dim<3> as Morton<3>>::empty_stack();
            let (chunks3, _) = data3.as_chunks::<3>();
            for &theta_sq in &[0.0f32, 0.25, 0.64] {
                for (i, query) in chunks3.iter().enumerate() {
                    let mut got_f = [0.0f32; 3];
                    let mut got_q = 0.0f32;
                    tree3.compute_non_edge_forces(
                        i,
                        theta_sq,
                        &data3,
                        &mut got_f,
                        &mut got_q,
                        stack3.as_mut(),
                    );
                    let (ref_f, ref_q) = scalar_reference_non_edge_forces(&tree3, query, theta_sq);
                    let q_tol = 1e-5 * ref_q.abs().max(1.0);
                    assert!(
                        (got_q - ref_q).abs() <= q_tol,
                        "3D f32 q_sum mismatch at i={i} theta_sq={theta_sq}: got {got_q}, ref {ref_q}"
                    );
                    for axis in 0..3 {
                        let f_tol = 1e-5 * ref_q.abs().max(1.0);
                        assert!(
                            (got_f[axis] - ref_f[axis]).abs() <= f_tol,
                            "3D f32 force[{axis}] mismatch at i={i} theta_sq={theta_sq}: got {}, ref {}",
                            got_f[axis],
                            ref_f[axis]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn non_edge_forces_match_scalar_and_direct_f64_2d_3d_5d() {
        const N: usize = 150;

        // 2D f64 with non-uniform masses: compare against direct sum at theta=0 and scalar ref at theta=0.5.
        let data2 = lcg_cloud_f64(N, 2, 0xAAAA);
        let masses: Vec<f64> = (0..N).map(|i| 0.5 + (i % 7) as f64 * 0.25).collect();
        let tree2 = BarnesHutTree::<f64, u64, 2>::new(&data2, &masses);
        let (direct_f, direct_q) = direct_tsne_f64::<2>(&data2, &masses);
        let mut stack2 = <Dim<2> as Morton<2>>::empty_stack();
        let (chunks2, _) = data2.as_chunks::<2>();
        for (i, query) in chunks2.iter().enumerate() {
            let mut got_f0 = [0.0f64; 2];
            let mut got_q0 = 0.0f64;
            tree2.compute_non_edge_forces(
                i,
                0.0,
                &data2,
                &mut got_f0,
                &mut got_q0,
                stack2.as_mut(),
            );
            assert!(
                (got_q0 - direct_q[i]).abs() <= 1e-11 * direct_q[i].abs().max(1.0),
                "2D f64 theta=0 q_sum mismatch at i={i}: got {got_q0}, direct {}",
                direct_q[i]
            );
            for axis in 0..2 {
                assert!(
                    (got_f0[axis] - direct_f[i * 2 + axis]).abs()
                        <= 1e-11 * direct_f[i * 2 + axis].abs().max(1.0),
                    "2D f64 theta=0 force[{axis}] mismatch at i={i}"
                );
            }

            let mut got_f = [0.0f64; 2];
            let mut got_q = 0.0f64;
            tree2.compute_non_edge_forces(i, 0.25, &data2, &mut got_f, &mut got_q, stack2.as_mut());
            let (ref_f, ref_q) = scalar_reference_non_edge_forces(&tree2, query, 0.25);
            assert!((got_q - ref_q).abs() <= 1e-12 * ref_q.abs().max(1.0));
            for axis in 0..2 {
                assert!((got_f[axis] - ref_f[axis]).abs() <= 1e-12 * ref_f[axis].abs().max(1.0));
            }
        }

        // 3D f64
        let data3 = lcg_cloud_f64(N, 3, 0xBBBB);
        let tree3 = BarnesHutTree::<f64, u64, 3>::new_uniform(&data3);
        let mut stack3 = <Dim<3> as Morton<3>>::empty_stack();
        let (chunks3, _) = data3.as_chunks::<3>();
        for (i, query) in chunks3.iter().enumerate() {
            let mut got_f = [0.0f64; 3];
            let mut got_q = 0.0f64;
            tree3.compute_non_edge_forces(i, 0.25, &data3, &mut got_f, &mut got_q, stack3.as_mut());
            let (ref_f, ref_q) = scalar_reference_non_edge_forces(&tree3, query, 0.25);
            assert!((got_q - ref_q).abs() <= 1e-12 * ref_q.abs().max(1.0));
            for axis in 0..3 {
                assert!((got_f[axis] - ref_f[axis]).abs() <= 1e-12 * ref_f[axis].abs().max(1.0));
            }
        }

        // 5D f64 (u128 Morton word + many child groups per internal node)
        let data5 = lcg_cloud_f64(80, 5, 0xCCCC);
        let tree5 = BarnesHutTree::<f64, u128, 5>::new_uniform(&data5);
        let mut stack5 = <Dim<5> as Morton<5>>::empty_stack();
        let (chunks5, _) = data5.as_chunks::<5>();
        for (i, query) in chunks5.iter().enumerate() {
            let mut got_f = [0.0f64; 5];
            let mut got_q = 0.0f64;
            tree5.compute_non_edge_forces(i, 0.25, &data5, &mut got_f, &mut got_q, stack5.as_mut());
            let (ref_f, ref_q) = scalar_reference_non_edge_forces(&tree5, query, 0.25);
            assert!((got_q - ref_q).abs() <= 1e-12 * ref_q.abs().max(1.0));
            for axis in 0..5 {
                assert!((got_f[axis] - ref_f[axis]).abs() <= 1e-12 * ref_f[axis].abs().max(1.0));
            }
        }
    }

    #[test]
    fn non_edge_forces_edge_cases_and_rebuild_lifecycle() {
        let mut stack = <Dim<2> as Morton<2>>::empty_stack();

        // Collinear points (zero-width y-axis) + partial duplicates.
        let data = [
            0.0f64, 5.0, 0.0, 5.0, 2.0, 5.0, 2.0, 5.0, 2.0, 5.0, -3.5, 5.0, 10.0, 5.0,
        ];
        let mut tree = BarnesHutTree::<f64, u64, 2>::new_uniform(&data);
        let (chunks, _) = data.as_chunks::<2>();
        for (i, query) in chunks.iter().enumerate() {
            // Pre-populated accumulators must be added to, not overwritten.
            let mut got_f = [1.25f64, -0.75];
            let mut got_q = 2.5f64;
            tree.compute_non_edge_forces(i, 0.25, &data, &mut got_f, &mut got_q, stack.as_mut());
            let (ref_f, ref_q) = scalar_reference_non_edge_forces(&tree, query, 0.25);
            assert!((got_q - (2.5 + ref_q)).abs() <= 1e-12);
            assert!((got_f[0] - (1.25 + ref_f[0])).abs() <= 1e-12);
            assert!((got_f[1] - (-0.75 + ref_f[1])).abs() <= 1e-12);
        }

        // Far external query in accumulate_forces summarizes the root cell directly.
        let far_query = [10_000.0f64, 5.0];
        let mut far_force = [0.0f64; 2];
        let visits = core::cell::Cell::new(0usize);
        let kernel = |disp: &[f64; 2], dist_sq: f64, mass: f64, is_leaf: bool, f: &mut [f64; 2]| {
            assert!(!is_leaf, "far query should summarize internal root cell");
            visits.set(visits.get() + 1);
            let scale = mass / (1.0 + dist_sq);
            f[0] += scale * disp[0];
            f[1] += scale * disp[1];
        };
        tree.accumulate_forces(&far_query, 0.5, &kernel, &mut far_force, stack.as_mut());
        assert_eq!(visits.get(), 1);
        assert!(far_force[0] > 0.0);

        // Rebuild lifecycle: populated -> empty -> single point -> populated.
        tree.rebuild_uniform(&[]);
        assert_eq!(tree.root_count(), 0);
        let mut f = [0.0f64; 2];
        let mut q = 0.0f64;
        tree.compute_non_edge_forces(0, 0.25, &[], &mut f, &mut q, stack.as_mut());
        assert_eq!(f, [0.0, 0.0]);
        assert_eq!(q, 0.0);

        let single = [4.0f64, -2.0];
        tree.rebuild_uniform(&single);
        assert_eq!(tree.root_count(), 1);
        tree.compute_non_edge_forces(0, 0.25, &single, &mut f, &mut q, stack.as_mut());
        assert_eq!(f, [0.0, 0.0]);
        assert_eq!(q, 0.0);

        let data_again = lcg_cloud_f64(64, 2, 0x7777);
        tree.rebuild_uniform(&data_again);
        assert_eq!(tree.root_count(), 64);
        tree.compute_non_edge_forces(0, 0.25, &data_again, &mut f, &mut q, stack.as_mut());
        assert!(q > 0.0);
    }
}
