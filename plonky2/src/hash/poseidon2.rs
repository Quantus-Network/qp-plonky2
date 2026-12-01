#![allow(clippy::needless_range_loop)]

extern crate alloc;

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};
#[cfg(not(feature = "std"))]
use core::fmt::Debug;

use once_cell::sync::Lazy;
use plonky2_field::extension::Extendable;
// We only support Goldilocks for now, which matches your Poseidon2Core.
use plonky2_field::goldilocks_field::GoldilocksField as GL;
use qp_poseidon_core::{Goldilocks as QpG, Poseidon2, SPONGE_RATE, SPONGE_WIDTH};

use crate::field::types::{Field, PrimeField64};
use crate::gates::poseidon2::Poseidon2Gate;
use crate::hash::hash_types::{HashOut, HashOutTarget, RichField, NUM_HASH_OUT_ELTS};
use crate::hash::hashing::{hash_leaf_p2, hash_n_to_hash_no_pad_p2, PlonkyPermutation};
use crate::iop::target::{BoolTarget, Target};
use crate::plonk::circuit_builder::CircuitBuilder;
use crate::plonk::config::{AlgebraicHasher, Hasher};

/// Static Poseidon2 instance, initialized once and reused across all calls.
/// The instance is determined entirely by compile-time constants and is safe to share.
static POSEIDON2: Lazy<Poseidon2> = Lazy::new(Poseidon2::new);

/// ---------- Internal helper: qp-poseidon-core permutation on Goldilocks ----------
#[inline(always)]
fn p2_permute_gl(mut state: [GL; SPONGE_WIDTH]) -> [GL; SPONGE_WIDTH] {
    // Convert to qp-poseidon-core Goldilocks.
    let mut s_qp = [QpG::ZERO; SPONGE_WIDTH];
    for i in 0..SPONGE_WIDTH {
        // GL -> u64 -> QpG (both mod 2^64 - 2^32 + 1)
        s_qp[i] = QpG::new(state[i].to_canonical_u64());
    }

    POSEIDON2.permute_mut(&mut s_qp);

    // Back to plonky2 GL
    for i in 0..SPONGE_WIDTH {
        state[i] = GL::from_noncanonical_u64(s_qp[i].as_canonical_u64());
    }
    state
}

// ---------- Permuter wiring ----------
pub trait P2Permuter: Sized {
    fn permute(input: [Self; SPONGE_WIDTH]) -> [Self; SPONGE_WIDTH];
}

// CPU: use the canonical p3 Poseidon2 GL permutation.
impl P2Permuter for GL {
    #[inline(always)]
    fn permute(input: [Self; SPONGE_WIDTH]) -> [Self; SPONGE_WIDTH] {
        p2_permute_gl(input)
    }
}

// Targets: must go through AlgebraicHasher::permute_swapped (the gate); never call permute().
impl P2Permuter for Target {
    fn permute(_input: [Self; SPONGE_WIDTH]) -> [Self; SPONGE_WIDTH] {
        panic!("Call `permute_swapped()` instead of `permute()`");
    }
}

// ---------- PlonkyPermutation wrapper ----------
#[derive(Copy, Clone, Default, Debug, PartialEq)]
pub struct Poseidon2Permutation<T> {
    state: [T; SPONGE_WIDTH],
}

impl<T: Eq> Eq for Poseidon2Permutation<T> {}

impl<T> AsRef<[T]> for Poseidon2Permutation<T> {
    fn as_ref(&self) -> &[T] {
        &self.state
    }
}

impl<T: Default + Copy> Poseidon2Permutation<T> {
    #[inline(always)]
    fn new_blank() -> Self {
        Self {
            state: [T::default(); SPONGE_WIDTH],
        }
    }
}

impl<T: Copy + core::fmt::Debug + Default + Eq + P2Permuter + Send + Sync> PlonkyPermutation<T>
    for Poseidon2Permutation<T>
{
    const RATE: usize = SPONGE_RATE;
    const WIDTH: usize = SPONGE_WIDTH;

    fn new<I: IntoIterator<Item = T>>(elts: I) -> Self {
        let mut perm = Self::new_blank();
        perm.set_from_iter(elts, 0);
        perm
    }

    fn set_elt(&mut self, elt: T, idx: usize) {
        self.state[idx] = elt;
    }

    fn set_from_iter<I: IntoIterator<Item = T>>(&mut self, elts: I, start_idx: usize) {
        for (s, e) in self.state[start_idx..].iter_mut().zip(elts) {
            *s = e;
        }
    }

    fn set_from_slice(&mut self, elts: &[T], start_idx: usize) {
        let dst = &mut self.state[start_idx..];
        let len = elts.len().min(dst.len());
        dst[..len].copy_from_slice(&elts[..len]);
    }

    fn permute(&mut self) {
        self.state = T::permute(self.state);
    }

    fn squeeze(&self) -> &[T] {
        &self.state[..Self::RATE]
    }
}

// ---------- Hasher (CPU) ----------
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Poseidon2Hash;

impl<F: RichField + P2Permuter> Hasher<F> for Poseidon2Hash {
    const HASH_SIZE: usize = NUM_HASH_OUT_ELTS * 8; // 4 * 8 = 32 bytes
    type Hash = HashOut<F>;
    type Permutation = Poseidon2Permutation<F>;

    fn hash_no_pad(input: &[F]) -> Self::Hash {
        hash_n_to_hash_no_pad_p2::<F, Self::Permutation>(input)
    }

    fn hash_leaf(input: &[F]) -> Self::Hash {
        hash_leaf_p2::<F, Self::Permutation>(input)
    }

    /// Keep CPU equivalence: concatenate 8 felts and call the same `hash_no_pad`.
    fn two_to_one(left: Self::Hash, right: Self::Hash) -> Self::Hash {
        let mut input = [F::ZERO; 2 * NUM_HASH_OUT_ELTS];
        input[..NUM_HASH_OUT_ELTS].copy_from_slice(&left.elements);
        input[NUM_HASH_OUT_ELTS..].copy_from_slice(&right.elements);
        Self::hash_no_pad(&input)
    }
}

#[allow(dead_code)]
pub fn hash_no_pad_bytes(input: &[GL]) -> [u8; 32] {
    let h = Poseidon2Hash::hash_no_pad(input);
    let mut out = [0u8; 32];
    // Little-endian u64 per felt, concatenated.
    for (i, elt) in h.elements.iter().enumerate() {
        let w = elt.to_canonical_u64().to_le_bytes();
        out[i * 8..(i + 1) * 8].copy_from_slice(&w);
    }
    out
}

// ---------- AlgebraicHasher (in-circuit) ----------

/// Swaps the first two `NUM_HASH_OUT_ELTS`-lane chunks of `lanes` when `swap` is set. The
/// `Poseidon2Gate` has no swap wire, so the direction bit is bound with `select`s instead; a
/// constant bit (as passed by `permute`) costs no gates.
fn swap_hash_chunks<F: RichField + Extendable<D>, const D: usize>(
    builder: &mut CircuitBuilder<F, D>,
    swap: BoolTarget,
    lanes: &mut [Target],
) {
    let (left, right) = lanes.split_at_mut(NUM_HASH_OUT_ELTS);
    match builder.target_as_constant(swap.target) {
        Some(bit) if bit == F::ZERO => {}
        Some(_) => left.swap_with_slice(&mut right[..NUM_HASH_OUT_ELTS]),
        None => {
            for (left, right) in left.iter_mut().zip(right) {
                let (unswapped_left, unswapped_right) = (*left, *right);
                *left = builder.select(swap, unswapped_right, unswapped_left);
                *right = builder.select(swap, unswapped_left, unswapped_right);
            }
        }
    }
}

impl<F: RichField + P2Permuter> AlgebraicHasher<F> for Poseidon2Hash {
    type AlgebraicPermutation = Poseidon2Permutation<Target>;

    fn permute_swapped<const D: usize>(
        inputs: Self::AlgebraicPermutation,
        swap: BoolTarget,
        b: &mut CircuitBuilder<F, D>,
    ) -> Self::AlgebraicPermutation
    where
        F: RichField + Extendable<D>,
    {
        let gate_type = Poseidon2Gate::<F, D>::new();
        let row = b.add_gate(gate_type, vec![]);

        let mut state = inputs.state;
        swap_hash_chunks(b, swap, &mut state);
        for (i, lane) in state.into_iter().enumerate() {
            b.connect(
                lane,
                Target::wire(row, Poseidon2Gate::<F, D>::wire_input(i)),
            );
        }

        let state: [Target; SPONGE_WIDTH] =
            core::array::from_fn(|i| Target::wire(row, Poseidon2Gate::<F, D>::wire_output(i)));

        Poseidon2Permutation { state }
    }

    fn hash_no_pad_circuit<const D: usize>(
        builder: &mut CircuitBuilder<F, D>,
        inputs: Vec<Target>,
    ) -> HashOutTarget
    where
        F: RichField + Extendable<D>,
    {
        builder.hash_n_to_hash_no_pad_p2::<Self>(inputs)
    }

    fn hash_leaf_circuit<const D: usize>(
        builder: &mut CircuitBuilder<F, D>,
        inputs: Vec<Target>,
    ) -> HashOutTarget
    where
        F: RichField + Extendable<D>,
    {
        builder.hash_leaf_p2::<Self>(inputs)
    }

    /// Mirrors the native `two_to_one`: the padded sponge over the eight concatenated lanes.
    fn two_to_one_swapped_circuit<const D: usize>(
        builder: &mut CircuitBuilder<F, D>,
        left: HashOutTarget,
        right: HashOutTarget,
        swap: BoolTarget,
    ) -> HashOutTarget
    where
        F: RichField + Extendable<D>,
    {
        let mut lanes = [left.elements, right.elements].concat();
        swap_hash_chunks(builder, swap, &mut lanes);
        builder.hash_n_to_hash_no_pad_p2::<Self>(lanes)
    }
}

#[cfg(test)]
mod tests {
    use plonky2_field::goldilocks_field::GoldilocksField as F;
    use qp_poseidon_core::{hash_to_bytes, Goldilocks as QpF};
    use rand::rngs::ChaCha8Rng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::iop::witness::{PartialWitness, WitnessWrite};
    use crate::plonk::circuit_builder::CircuitBuilder;
    use crate::plonk::circuit_data::CircuitConfig;
    use crate::plonk::config::PoseidonGoldilocksConfig;

    type C = PoseidonGoldilocksConfig;
    const D: usize = 2;

    /// Helper: build a circuit that hashes `inputs` in-circuit with Poseidon2,
    /// and constrain it to match the CPU result.
    fn assert_hash_matches(inputs: Vec<F>) {
        // --- CPU reference ---
        let cpu = Poseidon2Hash::hash_no_pad(&inputs);

        // --- Build circuit ---
        let mut builder = CircuitBuilder::<F, D>::new(CircuitConfig::standard_recursion_config());

        // Add virtual targets for all input elements.
        let ts: Vec<Target> = inputs
            .iter()
            .map(|_| builder.add_virtual_target())
            .collect();

        // In-circuit Poseidon2 additive-absorption hash.
        let out_t = builder.hash_n_to_hash_no_pad_p2::<Poseidon2Hash>(ts.clone());

        // Constrain circuit outputs to equal the CPU digest.
        for i in 0..NUM_HASH_OUT_ELTS {
            let c = builder.constant(cpu.elements[i]);
            builder.connect(out_t.elements[i], c);
        }

        let data = builder.build::<C>();

        // Set the witness for the inputs and prove+verify.
        let mut pw = PartialWitness::new();
        for (t, v) in ts.into_iter().zip(inputs.into_iter()) {
            pw.set_target(t, v).expect("setting target failed");
        }
        let proof = data.prove(pw).unwrap();
        data.verify(proof).unwrap();
    }

    /// The generic `AlgebraicHasher` entry points must agree with the native `Hasher` ones, so
    /// that Merkle and public-input gadgets parameterised by `Poseidon2Hash` verify native data.
    #[test]
    fn generic_circuit_hashing_matches_native() {
        let mut rng = ChaCha8Rng::seed_from_u64(0xBEEF);
        for len in [0usize, 1, 4, 7, 8, 9, 16, 17] {
            let inputs: Vec<F> = (0..len)
                .map(|_| F::from_canonical_u64(rng.random()))
                .collect();
            let no_pad = Poseidon2Hash::hash_no_pad(&inputs);
            let leaf = Poseidon2Hash::hash_leaf(&inputs);

            let mut builder =
                CircuitBuilder::<F, D>::new(CircuitConfig::standard_recursion_config());
            let targets: Vec<Target> = inputs.iter().map(|&x| builder.constant(x)).collect();
            let no_pad_t = builder.hash_n_to_hash_no_pad::<Poseidon2Hash>(targets.clone());
            let leaf_t = builder.hash_leaf::<Poseidon2Hash>(targets);
            for i in 0..NUM_HASH_OUT_ELTS {
                let expected = builder.constant(no_pad.elements[i]);
                builder.connect(no_pad_t.elements[i], expected);
                let expected = builder.constant(leaf.elements[i]);
                builder.connect(leaf_t.elements[i], expected);
            }
            let data = builder.build::<C>();
            data.verify(data.prove(PartialWitness::new()).unwrap())
                .unwrap_or_else(|e| panic!("len {len}: {e}"));
        }
    }

    fn poseidon2_merkle_proof_circuit(
        leaf_index: usize,
        claimed_index: usize,
    ) -> anyhow::Result<()> {
        use plonky2_field::types::Sample;

        use crate::hash::merkle_proofs::MerkleProofTarget;
        use crate::hash::merkle_tree::MerkleTree;

        let log_n = 4;
        let leaves: Vec<Vec<F>> = (0..1 << log_n).map(|_| F::rand_vec(5)).collect();
        let tree = MerkleTree::<F, Poseidon2Hash>::new(leaves.clone(), 0);
        let proof = tree.prove(leaf_index);

        let mut builder = CircuitBuilder::<F, D>::new(CircuitConfig::standard_recursion_config());
        let proof_t = MerkleProofTarget {
            siblings: proof
                .siblings
                .iter()
                .map(|sibling| builder.constant_hash(*sibling))
                .collect(),
        };
        let root_t = builder.constant_hash(tree.cap.0[0]);
        let index_t = builder.constant(F::from_canonical_usize(claimed_index));
        let index_bits = builder.split_le(index_t, log_n);
        let leaf_t = leaves[leaf_index]
            .iter()
            .map(|&x| builder.constant(x))
            .collect();
        builder.verify_merkle_proof::<Poseidon2Hash>(leaf_t, &index_bits, root_t, &proof_t);

        let data = builder.build::<C>();
        data.verify(data.prove(PartialWitness::new())?)
    }

    /// Honest Poseidon2 Merkle proofs verify through the generic gadget (every direction bit
    /// pattern), and a proof presented at the mirrored index does not.
    #[test]
    fn generic_merkle_gadget_binds_poseidon2_direction_bits() {
        for leaf_index in 0..16 {
            poseidon2_merkle_proof_circuit(leaf_index, leaf_index)
                .unwrap_or_else(|e| panic!("leaf {leaf_index}: {e}"));
        }
        for forged_index in [5 ^ 1, 5 ^ 0b1000] {
            let rejected = std::panic::catch_unwind(|| {
                poseidon2_merkle_proof_circuit(5, forged_index).is_err()
            })
            .unwrap_or(true);
            assert!(
                rejected,
                "index {forged_index} must not verify leaf 5's proof"
            );
        }
    }

    #[test]
    fn poseidon2_hash_matches_cpu_edge_lengths() {
        // Exercise the padding logic carefully: empty, short, full blocks, and beyond.
        // RATE = 8, so we test boundaries around multiples of 8:
        // - 0: empty (needs full padding block)
        // - 1,2,3,4: small values
        // - 7,8,9: around 1×RATE boundary
        // - 15,16,17: around 2×RATE boundary
        // - 23,24,25: around 3×RATE boundary
        let lens: [usize; 14] = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 25];
        let mut rng = ChaCha8Rng::seed_from_u64(0xC0FFEE);

        for &len in &lens {
            let inputs: Vec<F> = (0..len)
                .map(|_| F::from_canonical_u64(rng.random()))
                .collect();
            assert_hash_matches(inputs);
        }
    }

    #[test]
    fn poseidon2_hash_matches_cpu_random_cases() {
        // A bunch of random lengths & values.
        let mut rng = ChaCha8Rng::seed_from_u64(0xFACEFEED);
        for _ in 0..20 {
            let len = (rng.random::<u32>() as usize) % 64; // up to 63 elements
            let inputs: Vec<F> = (0..len)
                .map(|_| F::from_canonical_u64(rng.random()))
                .collect();
            assert_hash_matches(inputs);
        }
    }
    #[test]
    fn poseidon2_hash_matches_qp_poseidon() {
        // random inputs of varying sizes
        let mut rng = ChaCha8Rng::seed_from_u64(0xD1CE_D00D);
        for _ in 0..100 {
            let len = (rng.random::<u32>() as usize) % 64; // up to 63 elements

            // Build the same input in both field types
            let inputs_f: Vec<F> = (0..len)
                .map(|_| F::from_canonical_u64(rng.random()))
                .collect();

            let inputs_qp: Vec<QpF> = inputs_f
                .iter()
                .map(|x| QpF::new(x.to_canonical_u64()))
                .collect();

            // Plonky2 CPU reference
            let cpu = Poseidon2Hash::hash_no_pad(&inputs_f);
            // Convert to bytes (LE u64 per felt, total 32 bytes)
            let mut cpu_bytes = [0u8; 32];
            for (i, elt) in cpu.elements.iter().enumerate() {
                let w = elt.to_canonical_u64().to_le_bytes();
                cpu_bytes[i * 8..(i + 1) * 8].copy_from_slice(&w);
            }

            // qp-poseidon-core reference
            let qp_bytes = hash_to_bytes(&inputs_qp);

            assert_eq!(cpu_bytes, qp_bytes, "Poseidon2 mismatch for len={len}");
        }
    }
}
