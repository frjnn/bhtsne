#![cfg_attr(not(test), no_std)]
#![doc = include_str!("../README.md")]

extern crate alloc;

mod arena;
mod morton;

pub use arena::BarnesHutTree;
pub use morton::{Dim, Morton, MortonWord};

/// Force law applied to every summarized cell of a Barnes-Hut traversal.
///
/// [`BarnesHutTree::accumulate_forces`] and [`BarnesHutTree::accumulate_all`] call
/// [`ForceKernel::accumulate`] once per summarized cell: a leaf, or an internal cell
/// passing the theta test.
///
/// Implemented for every closure of the matching signature.
///
/// # Example
///
/// ```
/// use barnes_hut_tree::BarnesHutTree;
///
/// // Inverse-cube repulsion.
/// let kernel = |displacement: &[f32; 2],
///               distance_squared: f32,
///               mass: f32,
///               _is_leaf: bool,
///               force: &mut [f32; 2]| {
///     let scale = mass / (distance_squared * distance_squared.sqrt());
///     force[0] += scale * displacement[0];
///     force[1] += scale * displacement[1];
/// };
///
/// let points = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
/// let tree = BarnesHutTree::<f32, u64, 2>::new_uniform(&points);
/// let mut forces = [0.0f32; 8];
/// tree.accumulate_all(&points, 0.5, &kernel, &mut forces);
/// assert!(forces.iter().all(|value| value.is_finite()));
/// ```
pub trait ForceKernel<T, const D: usize> {
    /// Adds to `force` the contribution of a cell of total `mass`.
    ///
    /// `displacement` is the vector `query - center_of_mass` and `distance_squared` its
    /// squared length, always strictly positive. `is_leaf` tells a leaf from an internal
    /// cell.
    fn accumulate(
        &self,
        displacement: &[T; D],
        distance_squared: T,
        mass: T,
        is_leaf: bool,
        force: &mut [T; D],
    );
}

impl<T, const D: usize, F> ForceKernel<T, D> for F
where
    F: Fn(&[T; D], T, T, bool, &mut [T; D]),
{
    #[inline]
    fn accumulate(
        &self,
        displacement: &[T; D],
        distance_squared: T,
        mass: T,
        is_leaf: bool,
        force: &mut [T; D],
    ) {
        self(displacement, distance_squared, mass, is_leaf, force);
    }
}
