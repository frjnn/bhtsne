//! Z-order (Morton) bit interleaving.
//!
//! A point is encoded as a single Morton code by interleaving the bits of its quantized per-axis
//! coordinates. Sorting the codes lays the points out in Z-order, where points sharing a code
//! prefix share a tree cell.
//!
//! | `D` | Bits per axis | Word   |
//! |-----|---------------|--------|
//! | 2   | 32            | `u64`  |
//! | 3   | 21            | `u64`  |
//! | 4   | 16            | `u64`  |
//! | 5   | 25            | `u128` |
//! | 6   | 21            | `u128` |
//! | 7   | 18            | `u128` |

mod d2;
mod d3;
mod d4;
mod d5;
mod d6;
mod d7;

use num_traits::float::FloatCore;

/// Integer type of a Morton code.
pub trait MortonWord:
    Send
    + Sync
    + Copy
    + Default
    + Ord
    + core::ops::BitXor<Output = Self>
    + core::ops::BitAnd<Output = Self>
    + core::ops::Shr<u32, Output = Self>
{
    /// Total number of bits in the type.
    const BITS: u32;

    /// Returns the index of the most significant set bit, counting from the least significant
    /// one, or `Self::BITS - 1` for zero.
    fn msb_position(self) -> u32;

    /// Returns a value with the low `d` bits set. `d` must be less than `Self::BITS`.
    fn d_bit_mask(d: u32) -> Self;
}

impl MortonWord for u64 {
    const BITS: u32 = 64;

    #[inline]
    fn msb_position(self) -> u32 {
        if self == 0 {
            return Self::BITS - 1;
        }

        Self::BITS - 1 - self.leading_zeros()
    }

    #[inline]
    fn d_bit_mask(d: u32) -> Self {
        (1u64 << d) - 1
    }
}

impl MortonWord for u128 {
    const BITS: u32 = 128;

    #[inline]
    fn msb_position(self) -> u32 {
        if self == 0 {
            return Self::BITS - 1;
        }

        Self::BITS - 1 - self.leading_zeros()
    }

    #[inline]
    fn d_bit_mask(d: u32) -> Self {
        (1u128 << d) - 1
    }
}

/// Z-order codec of a dimensionality, implemented for [`Dim<D>`] with `D` from 2 to 7.
pub trait Morton<const D: usize> {
    /// Maximum number of children of a cell, `2^D`.
    const CHILDREN: usize;

    /// Bits per axis of the Morton code.
    const BITS: u32;

    /// Fixed-size stack of the tree traversal.
    type Stack: AsMut<[u32]>;

    /// Integer type of the Morton code.
    type Word: MortonWord;

    /// Returns a zeroed traversal stack.
    fn empty_stack() -> Self::Stack;

    /// Interleaves the `D` quantized per-axis coordinates into one Z-order code.
    fn encode(coords: [u32; D]) -> Self::Word;

    /// Inverse of [`encode`], recovering the per-axis quantized coordinates.
    ///
    /// [`encode`]: Morton::encode
    fn decode(code: Self::Word) -> [u32; D];
}

/// Type-level dimensionality.
pub struct Dim<const D: usize>;

/// Quantizes a point to per-axis integer coordinates over the bounding box.
///
/// `min` is the lower corner of the box and `inv_scale[axis]` the number of buckets per unit of
/// length along `axis`, zero for a zero-width axis. Coordinates are clamped to `[0, max_bucket]`.
pub(crate) fn quantize<T: FloatCore, const D: usize>(
    point: &[T; D],
    min: &[T; D],
    inv_scale: &[T; D],
    max_bucket: u32,
) -> [u32; D] {
    core::array::from_fn(|axis| {
        let scaled = ((point[axis] - min[axis]) * inv_scale[axis]).floor();

        if scaled > T::zero() {
            scaled
                .to_u64()
                .map_or(max_bucket, |value| value.min(max_bucket as u64) as u32)
        } else {
            0
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u64_msb_position() {
        assert_eq!(0u64.msb_position(), 63);
        assert_eq!(1u64.msb_position(), 0);
        assert_eq!(2u64.msb_position(), 1);
        assert_eq!(u64::MAX.msb_position(), 63);
        assert_eq!((1u64 << 40).msb_position(), 40);
    }

    #[test]
    fn u128_msb_position() {
        assert_eq!(0u128.msb_position(), 127);
        assert_eq!(1u128.msb_position(), 0);
        assert_eq!(2u128.msb_position(), 1);
        assert_eq!(u128::MAX.msb_position(), 127);
        assert_eq!((1u128 << 80).msb_position(), 80);
    }

    #[test]
    fn u64_d_bit_mask() {
        assert_eq!(u64::d_bit_mask(0), 0);
        assert_eq!(u64::d_bit_mask(1), 1);
        assert_eq!(u64::d_bit_mask(2), 3);
        assert_eq!(u64::d_bit_mask(4), 15);
        assert_eq!(u64::d_bit_mask(32), (1u64 << 32) - 1);
    }

    #[test]
    fn u128_d_bit_mask() {
        assert_eq!(u128::d_bit_mask(0), 0);
        assert_eq!(u128::d_bit_mask(1), 1);
        assert_eq!(u128::d_bit_mask(64), (1u128 << 64) - 1);
    }
}
