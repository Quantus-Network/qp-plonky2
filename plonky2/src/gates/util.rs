use core::marker::PhantomData;
use core::slice::ChunksExactMut;

use crate::field::packed::PackedField;

/// Writes constraints yielded by a gate to a buffer, with a given stride.
/// Permits us to abstract the underlying memory layout. In particular, we can make a matrix of
/// constraints where every column is an evaluation point and every row is a constraint index, with
/// the matrix stored in row-contiguous form.
#[derive(Debug)]
pub struct StridedConstraintConsumer<'a, P: PackedField> {
    chunks: ChunksExactMut<'a, P::Scalar>,
    offset: usize,
    _phantom: PhantomData<P>,
}

impl<'a, P: PackedField> StridedConstraintConsumer<'a, P> {
    pub fn new(buffer: &'a mut [P::Scalar], stride: usize, offset: usize) -> Self {
        assert!(stride >= P::WIDTH);
        let offset_end = offset
            .checked_add(P::WIDTH)
            .expect("offset + P::WIDTH overflow");
        assert!(
            offset_end <= stride,
            "offset (got {offset}) + P::WIDTH ({}) cannot be greater than stride (got {stride})",
            P::WIDTH,
        );
        assert_eq!(buffer.len() % stride, 0);
        Self {
            chunks: buffer.chunks_exact_mut(stride),
            offset,
            _phantom: PhantomData,
        }
    }

    /// Emit one constraint.
    pub fn one(&mut self, constraint: P) {
        let row = self
            .chunks
            .next()
            .expect("gate produced too many constraints");
        row[self.offset..self.offset + P::WIDTH].copy_from_slice(constraint.as_slice());
    }

    /// Convenience method that calls `.one()` multiple times.
    pub fn many<I: IntoIterator<Item = P>>(&mut self, constraints: I) {
        constraints
            .into_iter()
            .for_each(|constraint| self.one(constraint));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::goldilocks_field::GoldilocksField;
    use crate::field::types::Field;

    #[test]
    #[should_panic(expected = "offset + P::WIDTH overflow")]
    fn new_rejects_offset_overflow() {
        let mut buffer = [GoldilocksField::ZERO; 4];
        let _ = StridedConstraintConsumer::<GoldilocksField>::new(&mut buffer, 4, usize::MAX);
    }

    #[test]
    #[should_panic(expected = "cannot be greater than stride")]
    fn new_rejects_offset_at_stride() {
        let mut buffer = [GoldilocksField::ZERO; 4];
        let _ = StridedConstraintConsumer::<GoldilocksField>::new(&mut buffer, 4, 4);
    }

    #[cfg(target_feature = "avx2")]
    #[test]
    #[should_panic(expected = "cannot be greater than stride")]
    fn new_rejects_packed_write_past_stride() {
        use crate::field::arch::x86_64::avx2_goldilocks_field::Avx2GoldilocksField;

        let mut buffer = [GoldilocksField::ZERO; 4];
        let _ = StridedConstraintConsumer::<Avx2GoldilocksField>::new(&mut buffer, 4, 1);
    }
}
