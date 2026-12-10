use core::marker::PhantomData;
use core::ops::{Index, Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive};
use core::slice::ChunksExact;

use crate::field::packed::PackedField;

/// Imagine a slice, but with a stride (a la a NumPy array).
///
/// For example, if the stride is 3,
///     `packed_strided_view[0]` is `data[0]`,
///     `packed_strided_view[1]` is `data[3]`,
///     `packed_strided_view[2]` is `data[6]`,
/// and so on. An offset may be specified. With an offset of 1, we get
///     `packed_strided_view[0]` is `data[1]`,
///     `packed_strided_view[1]` is `data[4]`,
///     `packed_strided_view[2]` is `data[7]`,
/// and so on.
///
/// Additionally, this view is *packed*, which means that it may yield a packing of the underlying
/// field slice. With a packing of width 4 and a stride of 5, the accesses are
///     `packed_strided_view[0]` is `data[0..4]`, transmuted to the packing,
///     `packed_strided_view[1]` is `data[5..9]`, transmuted to the packing,
///     `packed_strided_view[2]` is `data[10..14]`, transmuted to the packing,
/// and so on.
#[derive(Debug, Copy, Clone)]
pub struct PackedStridedView<'a, P: PackedField> {
    data: &'a [P::Scalar],
    /// This is the total length of elements accessible through the view. In other words, valid
    /// indices are in `0..length`.
    length: usize,
    /// This stride is in units of `P::Scalar` (NOT in bytes and NOT in `P`).
    stride: usize,
    offset: usize,
    _phantom: PhantomData<P>,
}

impl<'a, P: PackedField> PackedStridedView<'a, P> {
    #[inline]
    pub fn new(data: &'a [P::Scalar], stride: usize, offset: usize) -> Self {
        assert!(
            stride >= P::WIDTH,
            "stride (got {}) must be at least P::WIDTH ({})",
            stride,
            P::WIDTH
        );
        assert_eq!(
            data.len() % stride,
            0,
            "data.len() ({}) must be a multiple of stride (got {})",
            data.len(),
            stride
        );

        let offset_end = offset
            .checked_add(P::WIDTH)
            .expect("offset + P::WIDTH overflow");
        assert!(
            offset_end <= stride,
            "offset (got {}) + P::WIDTH ({}) cannot be greater than stride (got {})",
            offset,
            P::WIDTH,
            stride
        );

        Self {
            data,
            length: data.len() / stride,
            stride,
            offset,
            _phantom: PhantomData,
        }
    }

    #[inline]
    pub fn get(&self, index: usize) -> Option<&'a P> {
        if index < self.length {
            let start = index * self.stride + self.offset;
            Some(P::from_slice(&self.data[start..start + P::WIDTH]))
        } else {
            None
        }
    }

    /// Take a range of `PackedStridedView` indices, as `PackedStridedView`.
    #[inline]
    pub fn view<I>(&self, index: I) -> Self
    where
        Self: Viewable<I, View = Self>,
    {
        // We cannot implement `Index` as `PackedStridedView` is a struct, not a reference.
        // The `Viewable` trait is needed for overloading.
        // Re-export `Viewable::view` so users don't have to import `Viewable`.
        <Self as Viewable<I>>::view(self, index)
    }

    #[inline]
    pub fn iter(&self) -> PackedStridedViewIter<'a, P> {
        PackedStridedViewIter {
            chunks: self.data.chunks_exact(self.stride),
            offset: self.offset,
            _phantom: PhantomData,
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.length
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn checked_stride_offset(&self, index: usize) -> usize {
        self.stride
            .checked_mul(index)
            .expect("Invalid access: strided view offset overflow")
    }
}

impl<P: PackedField> Index<usize> for PackedStridedView<'_, P> {
    type Output = P;
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        self.get(index)
            .expect("invalid memory access in PackedStridedView")
    }
}

impl<'a, P: PackedField> IntoIterator for PackedStridedView<'a, P> {
    type Item = &'a P;
    type IntoIter = PackedStridedViewIter<'a, P>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TryFromPackedStridedViewError;

impl<P: PackedField, const N: usize> TryInto<[P; N]> for PackedStridedView<'_, P> {
    type Error = TryFromPackedStridedViewError;
    fn try_into(self) -> Result<[P; N], Self::Error> {
        if N == self.len() {
            let mut res = [P::default(); N];
            for i in 0..N {
                res[i] = *self.get(i).unwrap();
            }
            Ok(res)
        } else {
            Err(TryFromPackedStridedViewError)
        }
    }
}

// Not deriving `Copy`. An implicit copy of an iterator is likely a bug.
#[derive(Clone, Debug)]
pub struct PackedStridedViewIter<'a, P: PackedField> {
    chunks: ChunksExact<'a, P::Scalar>,
    offset: usize,
    _phantom: PhantomData<P>,
}

impl<'a, P: PackedField> Iterator for PackedStridedViewIter<'a, P> {
    type Item = &'a P;
    fn next(&mut self) -> Option<Self::Item> {
        self.chunks
            .next()
            .map(|row| P::from_slice(&row[self.offset..self.offset + P::WIDTH]))
    }
}

impl<P: PackedField> DoubleEndedIterator for PackedStridedViewIter<'_, P> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.chunks
            .next_back()
            .map(|row| P::from_slice(&row[self.offset..self.offset + P::WIDTH]))
    }
}

pub trait Viewable<F> {
    // We cannot implement `Index` as `PackedStridedView` is a struct, not a reference.
    type View;
    fn view(&self, index: F) -> Self::View;
}

impl<P: PackedField> Viewable<Range<usize>> for PackedStridedView<'_, P> {
    type View = Self;
    fn view(&self, range: Range<usize>) -> Self::View {
        assert!(range.start <= range.end, "Invalid access");
        assert!(range.end <= self.len(), "Invalid access");
        let start = self.checked_stride_offset(range.start);
        let end = self.checked_stride_offset(range.end);
        Self {
            data: &self.data[start..end],
            length: range.end - range.start,
            stride: self.stride,
            offset: self.offset,
            _phantom: PhantomData,
        }
    }
}

impl<P: PackedField> Viewable<RangeFrom<usize>> for PackedStridedView<'_, P> {
    type View = Self;
    fn view(&self, range: RangeFrom<usize>) -> Self::View {
        assert!(range.start <= self.len(), "Invalid access");
        let start = self.checked_stride_offset(range.start);
        Self {
            data: &self.data[start..],
            length: self.length - range.start,
            stride: self.stride,
            offset: self.offset,
            _phantom: PhantomData,
        }
    }
}

impl<P: PackedField> Viewable<RangeFull> for PackedStridedView<'_, P> {
    type View = Self;
    fn view(&self, _range: RangeFull) -> Self::View {
        *self
    }
}

impl<P: PackedField> Viewable<RangeInclusive<usize>> for PackedStridedView<'_, P> {
    type View = Self;
    fn view(&self, range: RangeInclusive<usize>) -> Self::View {
        assert!(range.start() <= range.end(), "Invalid access");
        assert!(*range.end() < self.len(), "Invalid access");
        let start = self.checked_stride_offset(*range.start());
        let end = self.checked_stride_offset(*range.end() + 1);
        Self {
            data: &self.data[start..end],
            length: *range.end() - *range.start() + 1,
            stride: self.stride,
            offset: self.offset,
            _phantom: PhantomData,
        }
    }
}

impl<P: PackedField> Viewable<RangeTo<usize>> for PackedStridedView<'_, P> {
    type View = Self;
    fn view(&self, range: RangeTo<usize>) -> Self::View {
        assert!(range.end <= self.len(), "Invalid access");
        let end = self.checked_stride_offset(range.end);
        Self {
            data: &self.data[..end],
            length: range.end,
            stride: self.stride,
            offset: self.offset,
            _phantom: PhantomData,
        }
    }
}

impl<P: PackedField> Viewable<RangeToInclusive<usize>> for PackedStridedView<'_, P> {
    type View = Self;
    fn view(&self, range: RangeToInclusive<usize>) -> Self::View {
        assert!(range.end < self.len(), "Invalid access");
        let end = self.checked_stride_offset(range.end + 1);
        Self {
            data: &self.data[..end],
            length: range.end + 1,
            stride: self.stride,
            offset: self.offset,
            _phantom: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::goldilocks_field::GoldilocksField;
    use crate::field::types::Field;

    fn sample<const N: usize>() -> [GoldilocksField; N] {
        core::array::from_fn(|i| GoldilocksField::from_canonical_u64(i as u64))
    }

    #[test]
    fn view_subrange_is_in_bounds() {
        let data = sample::<6>();
        let view = PackedStridedView::<GoldilocksField>::new(&data, 2, 0);
        assert_eq!(view.len(), 3);
        let sub = view.view(1..3);
        assert_eq!(sub.len(), 2);
        assert_eq!(*sub.get(0).unwrap(), data[2]);
        assert_eq!(*sub.get(1).unwrap(), data[4]);
    }

    #[test]
    fn empty_view_with_huge_stride_iterates_cleanly() {
        let view = PackedStridedView::<GoldilocksField>::new(&[], usize::MAX, 0);
        assert!(view.is_empty());
        assert_eq!(view.iter().next(), None);
        assert_eq!(view.iter().next_back(), None);
    }

    /// #64705: a large `offset` must not wrap past the `offset + P::WIDTH <= stride` bound.
    #[test]
    #[should_panic(expected = "offset + P::WIDTH overflow")]
    fn new_rejects_offset_overflow() {
        let data = sample::<1>();
        let _ = PackedStridedView::<GoldilocksField>::new(&data, 1, usize::MAX);
    }

    /// #64704: a reversed `Range` must not underflow into a huge forged length.
    #[test]
    #[should_panic(expected = "Invalid access")]
    fn view_rejects_reversed_range() {
        let data = sample::<6>();
        let view = PackedStridedView::<GoldilocksField>::new(&data, 2, 0);
        let _ = view.view(3..1);
    }

    /// #64704: a reversed `RangeInclusive` must not underflow into a huge forged length.
    #[test]
    #[should_panic(expected = "Invalid access")]
    fn view_rejects_reversed_range_inclusive() {
        let data = sample::<6>();
        let view = PackedStridedView::<GoldilocksField>::new(&data, 2, 0);
        let _ = view.view(3..=1);
    }
}
