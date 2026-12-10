#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};
use core::iter::zip;
#[cfg(target_has_atomic = "64")]
use core::sync::atomic::{AtomicU64, AtomicU8};

use anyhow::{anyhow, ensure, Result};
use hashbrown::HashMap;

use crate::field::extension::{Extendable, FieldExtension};
use crate::field::types::{Field, PrimeField64};
use crate::fri::structure::{FriOpenings, FriOpeningsTarget};
use crate::fri::witness_util::set_fri_proof_target;
use crate::hash::hash_types::{HashOut, HashOutTarget, MerkleCapTarget, RichField};
use crate::hash::merkle_tree::MerkleCap;
use crate::iop::dense_storage::DenseStorage;
use crate::iop::ext_target::ExtensionTarget;
use crate::iop::target::{BoolTarget, Target};
use crate::iop::wire::Wire;
use crate::plonk::circuit_data::{VerifierCircuitTarget, VerifierOnlyCircuitData};
use crate::plonk::config::{AlgebraicHasher, GenericConfig};
use crate::plonk::proof::{
    OpeningSet, OpeningSetTarget, Proof, ProofTarget, ProofWithPublicInputs,
    ProofWithPublicInputsTarget,
};

pub trait WitnessWrite<F: Field> {
    fn set_target(&mut self, target: Target, value: F) -> Result<()>;

    fn set_hash_target(&mut self, ht: HashOutTarget, value: HashOut<F>) -> Result<()> {
        for (t, x) in zip(ht.elements, value.elements) {
            self.set_target(t, x)?;
        }

        Ok(())
    }

    fn set_cap_target<H: AlgebraicHasher<F>>(
        &mut self,
        ct: &MerkleCapTarget,
        value: &MerkleCap<F, H>,
    ) -> Result<()>
    where
        F: RichField,
    {
        ensure!(
            ct.0.len() == value.0.len(),
            "Merkle cap target length ({}) does not match value length ({})",
            ct.0.len(),
            value.0.len()
        );
        for (ht, h) in ct.0.iter().zip(&value.0) {
            self.set_hash_target(*ht, *h)?;
        }

        Ok(())
    }

    fn set_extension_target<const D: usize>(
        &mut self,
        et: ExtensionTarget<D>,
        value: F::Extension,
    ) -> Result<()>
    where
        F: RichField + Extendable<D>,
    {
        self.set_target_arr(&et.0, &value.to_basefield_array())
    }

    fn set_target_arr(&mut self, targets: &[Target], values: &[F]) -> Result<()> {
        ensure!(
            targets.len() == values.len(),
            "Target slice length ({}) does not match value slice length ({})",
            targets.len(),
            values.len()
        );
        for (&target, &value) in zip(targets, values) {
            self.set_target(target, value)?;
        }

        Ok(())
    }

    fn set_extension_targets<const D: usize>(
        &mut self,
        ets: &[ExtensionTarget<D>],
        values: &[F::Extension],
    ) -> Result<()>
    where
        F: RichField + Extendable<D>,
    {
        ensure!(
            ets.len() == values.len(),
            "ExtensionTarget slice length ({}) does not match value slice length ({})",
            ets.len(),
            values.len()
        );
        for (&et, &v) in zip(ets, values) {
            self.set_extension_target(et, v)?;
        }

        Ok(())
    }

    fn set_bool_target(&mut self, target: BoolTarget, value: bool) -> Result<()> {
        self.set_target(target.target, F::from_bool(value))
    }

    /// Set the targets in a `ProofWithPublicInputsTarget` to their corresponding values in a
    /// `ProofWithPublicInputs`.
    fn set_proof_with_pis_target<C: GenericConfig<D, F = F>, const D: usize>(
        &mut self,
        proof_with_pis_target: &ProofWithPublicInputsTarget<D>,
        proof_with_pis: &ProofWithPublicInputs<F, C, D>,
    ) -> Result<()>
    where
        F: RichField + Extendable<D>,
        C::Hasher: AlgebraicHasher<F>,
    {
        let ProofWithPublicInputs {
            proof,
            public_inputs,
        } = proof_with_pis;
        let ProofWithPublicInputsTarget {
            proof: pt,
            public_inputs: pi_targets,
        } = proof_with_pis_target;

        // Set public inputs.
        ensure!(
            pi_targets.len() == public_inputs.len(),
            "Public input target length ({}) does not match proof public input length ({})",
            pi_targets.len(),
            public_inputs.len()
        );
        for (&pi_t, &pi) in pi_targets.iter().zip(public_inputs) {
            self.set_target(pi_t, pi)?;
        }

        self.set_proof_target(pt, proof)
    }

    /// Set the targets in a `ProofTarget` to their corresponding values in a `Proof`.
    fn set_proof_target<C: GenericConfig<D, F = F>, const D: usize>(
        &mut self,
        proof_target: &ProofTarget<D>,
        proof: &Proof<F, C, D>,
    ) -> Result<()>
    where
        F: RichField + Extendable<D>,
        C::Hasher: AlgebraicHasher<F>,
    {
        self.set_cap_target(&proof_target.wires_cap, &proof.wires_cap)?;
        self.set_cap_target(
            &proof_target.plonk_zs_partial_products_cap,
            &proof.plonk_zs_partial_products_cap,
        )?;
        self.set_cap_target(&proof_target.quotient_polys_cap, &proof.quotient_polys_cap)?;

        let OpeningSetTarget {
            constants: constants_targets,
            plonk_sigmas: plonk_sigmas_targets,
            wires: wires_targets,
            plonk_zs: plonk_zs_targets,
            plonk_zs_next: plonk_zs_next_targets,
            partial_products: partial_products_targets,
            quotient_polys: quotient_polys_targets,
        } = &proof_target.openings;
        let OpeningSet {
            constants,
            plonk_sigmas,
            wires,
            plonk_zs,
            plonk_zs_next,
            partial_products,
            quotient_polys,
        } = &proof.openings;
        self.set_extension_targets(constants_targets, constants)?;
        self.set_extension_targets(plonk_sigmas_targets, plonk_sigmas)?;
        self.set_extension_targets(wires_targets, wires)?;
        self.set_extension_targets(plonk_zs_targets, plonk_zs)?;
        self.set_extension_targets(plonk_zs_next_targets, plonk_zs_next)?;
        self.set_extension_targets(partial_products_targets, partial_products)?;
        self.set_extension_targets(quotient_polys_targets, quotient_polys)?;

        set_fri_proof_target(self, &proof_target.opening_proof, &proof.opening_proof)
    }

    fn set_fri_openings<const D: usize>(
        &mut self,
        fri_openings_target: &FriOpeningsTarget<D>,
        fri_openings: &FriOpenings<F, D>,
    ) -> Result<()>
    where
        F: RichField + Extendable<D>,
    {
        ensure!(
            fri_openings_target.batches.len() == fri_openings.batches.len(),
            "FRI opening batch target count ({}) does not match proof batch count ({})",
            fri_openings_target.batches.len(),
            fri_openings.batches.len()
        );
        for (batch_target, batch) in fri_openings_target
            .batches
            .iter()
            .zip(&fri_openings.batches)
        {
            self.set_extension_targets(&batch_target.values, &batch.values)?;
        }

        Ok(())
    }

    fn set_verifier_data_target<C: GenericConfig<D, F = F>, const D: usize>(
        &mut self,
        vdt: &VerifierCircuitTarget,
        vd: &VerifierOnlyCircuitData<C, D>,
    ) -> Result<()>
    where
        F: RichField + Extendable<D>,
        C::Hasher: AlgebraicHasher<F>,
    {
        self.set_cap_target(&vdt.constants_sigmas_cap, &vd.constants_sigmas_cap)?;
        self.set_hash_target(vdt.circuit_digest, vd.circuit_digest)
    }

    fn set_wire(&mut self, wire: Wire, value: F) -> Result<()> {
        self.set_target(Target::Wire(wire), value)
    }

    fn set_wires<W>(&mut self, wires: W, values: &[F]) -> Result<()>
    where
        W: IntoIterator<Item = Wire>,
    {
        // If we used itertools, we could use zip_eq for extra safety.
        for (wire, &value) in wires.into_iter().zip(values) {
            self.set_wire(wire, value)?;
        }

        Ok(())
    }

    fn set_ext_wires<W, const D: usize>(&mut self, wires: W, value: F::Extension) -> Result<()>
    where
        F: RichField + Extendable<D>,
        W: IntoIterator<Item = Wire>,
    {
        self.set_wires(wires, &value.to_basefield_array())
    }

    fn extend<I: Iterator<Item = (Target, F)>>(&mut self, pairs: I) -> Result<()> {
        for (t, v) in pairs {
            self.set_target(t, v)?;
        }

        Ok(())
    }
}

/// A witness holds information on the values of targets in a circuit.
pub trait Witness<F: Field>: WitnessWrite<F> {
    fn try_get_target(&self, target: Target) -> Option<F>;

    fn get_target(&self, target: Target) -> F {
        self.try_get_target(target).unwrap()
    }

    fn get_targets(&self, targets: &[Target]) -> Vec<F> {
        targets.iter().map(|&t| self.get_target(t)).collect()
    }

    fn get_extension_target<const D: usize>(&self, et: ExtensionTarget<D>) -> F::Extension
    where
        F: RichField + Extendable<D>,
    {
        F::Extension::from_basefield_array(
            et.to_target_array().map(|target| self.get_target(target)),
        )
    }

    fn get_extension_targets<const D: usize>(&self, ets: &[ExtensionTarget<D>]) -> Vec<F::Extension>
    where
        F: RichField + Extendable<D>,
    {
        ets.iter()
            .map(|&et| self.get_extension_target(et))
            .collect()
    }

    /// Returns the boolean value of a `BoolTarget`, or an error if the target
    /// value is not a valid boolean (0 or 1).
    fn get_bool_target(&self, target: BoolTarget) -> Result<bool> {
        let value = self.get_target(target.target);
        if value.is_zero() {
            return Ok(false);
        }
        if value.is_one() {
            return Ok(true);
        }
        Err(anyhow!(
            "BoolTarget has non-boolean value (expected 0 or 1)"
        ))
    }

    fn get_hash_target(&self, ht: HashOutTarget) -> HashOut<F> {
        HashOut {
            elements: self.get_targets(&ht.elements).try_into().unwrap(),
        }
    }

    fn get_merkle_cap_target<H>(&self, cap_target: MerkleCapTarget) -> MerkleCap<F, H>
    where
        F: RichField,
        H: AlgebraicHasher<F>,
    {
        let cap = cap_target
            .0
            .iter()
            .map(|hash_target| self.get_hash_target(*hash_target))
            .collect();
        MerkleCap(cap)
    }

    fn get_wire(&self, wire: Wire) -> F {
        self.get_target(Target::Wire(wire))
    }

    fn try_get_wire(&self, wire: Wire) -> Option<F> {
        self.try_get_target(Target::Wire(wire))
    }

    fn contains(&self, target: Target) -> bool {
        self.try_get_target(target).is_some()
    }

    fn contains_all(&self, targets: &[Target]) -> bool {
        targets.iter().all(|&t| self.contains(t))
    }
}

#[derive(Clone, Debug)]
pub struct MatrixWitness<F: Field> {
    pub(crate) wire_values: Vec<Vec<F>>,
}

impl<F: Field> MatrixWitness<F> {
    pub fn get_wire(&self, gate: usize, input: usize) -> F {
        self.wire_values[input][gate]
    }
}

#[derive(Clone, Debug, Default)]
pub struct PartialWitness<F: Field> {
    pub target_values: HashMap<Target, F>,
}

impl<F: Field> PartialWitness<F> {
    pub fn new() -> Self {
        Self {
            target_values: HashMap::new(),
        }
    }
}

impl<F: Field> WitnessWrite<F> for PartialWitness<F> {
    fn set_target(&mut self, target: Target, value: F) -> Result<()> {
        let opt_old_value = self.target_values.insert(target, value);
        if let Some(old_value) = opt_old_value {
            if value != old_value {
                return Err(anyhow!(
                    "Target {:?} was set twice with different values: {} != {}",
                    target,
                    old_value,
                    value
                ));
            }
        }

        Ok(())
    }
}

impl<F: Field> Witness<F> for PartialWitness<F> {
    fn try_get_target(&self, target: Target) -> Option<F> {
        self.target_values.get(&target).copied()
    }
}

/// `PartitionWitness` holds a disjoint-set forest of the targets respecting a circuit's copy constraints.
/// The value of a target is defined to be the value of its root in the forest.
#[derive(Debug)]
pub struct PartitionWitness<'a, F: Field> {
    /// Optional target values. Dense witnesses keep this vector empty.
    pub values: Vec<Option<F>>,
    pub representative_map: &'a [usize],
    pub num_wires: usize,
    pub degree: usize,
    dense: Option<DenseStorage<F>>,
}

impl<'a, F: Field> PartitionWitness<'a, F> {
    pub fn new(num_wires: usize, degree: usize, representative_map: &'a [usize]) -> Self {
        Self {
            values: vec![None; representative_map.len()],
            representative_map,
            num_wires,
            degree,
            dense: None,
        }
    }

    /// Constructs a witness backed by dense values and assignment bytes.
    pub(super) fn new_dense(
        num_wires: usize,
        degree: usize,
        representative_map: &'a [usize],
    ) -> Self
    where
        F: PrimeField64,
    {
        Self {
            values: Vec::new(),
            representative_map,
            num_wires,
            degree,
            dense: Some(DenseStorage::new(representative_map.len())),
        }
    }

    /// Clears all assignments while preserving storage allocations and layout.
    /// Dense storage retains its values but marks them all unassigned.
    pub fn clear(&mut self) {
        match &mut self.dense {
            Some(dense) => dense.clear(),
            None => self.values.fill(None),
        }
    }

    /// Borrows dense values and assignment flags.
    /// Use representative indices from `representative_map` to access both slices.
    /// Values are stored as noncanonical `u64`s (`F::from_noncanonical_u64`) and are
    /// meaningful only where the assignment flag is nonzero. Both slices are
    /// atomics so they can be shared without copying; with exclusive access,
    /// `Ordering::Relaxed` loads suffice.
    /// Returns an error for witnesses using optional-value storage.
    #[cfg(target_has_atomic = "64")]
    pub fn dense_values_and_assignment_flags(&self) -> Result<(&[AtomicU64], &[AtomicU8])> {
        let dense = self
            .dense
            .as_ref()
            .ok_or_else(|| anyhow!("dense witness storage is required"))?;
        Ok(dense.values_and_assignment_flags())
    }

    /// Set a `Target`. On success, returns the representative index of the newly-set target. If the
    /// target was already set, returns `None`.
    pub fn set_target_returning_rep(&mut self, target: Target, value: F) -> Result<Option<usize>> {
        let rep_index = self.rep_index(target);
        if let Some(dense) = &mut self.dense {
            let was_assigned = dense.is_assigned(rep_index);
            dense.set(rep_index, value)?;
            return Ok((!was_assigned).then_some(rep_index));
        }
        self.set_optional_rep(target, rep_index, value)
    }

    /// Sets a resolved representative, encoding dense values inline.
    pub(super) fn set_rep(&mut self, target: Target, rep_index: usize, value: F) -> Result<()>
    where
        F: PrimeField64,
    {
        if let Some(dense) = &mut self.dense {
            return dense.set_encoded(rep_index, value, value.to_noncanonical_u64());
        }
        self.set_optional_rep(target, rep_index, value).map(|_| ())
    }

    fn set_optional_rep(
        &mut self,
        target: Target,
        rep_index: usize,
        value: F,
    ) -> Result<Option<usize>> {
        let rep_value = &mut self.values[rep_index];
        if let Some(old_value) = *rep_value {
            if value != old_value {
                return Err(anyhow!(
                    "Partition containing {:?} was set twice with different values: {} != {}",
                    target,
                    old_value,
                    value
                ));
            }

            Ok(None)
        } else {
            *rep_value = Some(value);
            Ok(Some(rep_index))
        }
    }

    pub(crate) fn target_index(&self, target: Target) -> usize {
        target.index(self.num_wires, self.degree)
    }

    pub fn full_witness(self) -> MatrixWitness<F> {
        let mut wire_values = vec![vec![F::ZERO; self.degree]; self.num_wires];
        for i in 0..self.degree {
            for j in 0..self.num_wires {
                let t = Target::Wire(Wire { row: i, column: j });
                if let Some(x) = self.try_get_target(t) {
                    wire_values[j][i] = x;
                }
            }
        }

        MatrixWitness { wire_values }
    }

    /// Resolves a target to its representative index.
    pub(super) fn rep_index(&self, target: Target) -> usize {
        self.representative_map[self.target_index(target)]
    }

    pub(super) fn contains_rep(&self, rep_index: usize) -> bool {
        match &self.dense {
            Some(dense) => dense.is_assigned(rep_index),
            None => self.values[rep_index].is_some(),
        }
    }

    /// Borrows mutable dense storage.
    pub(super) fn dense_mut(&mut self) -> &mut DenseStorage<F> {
        self.dense
            .as_mut()
            .expect("dense witness storage is required")
    }
}

#[cfg(all(feature = "std", feature = "parallel", target_has_atomic = "64"))]
impl<F: Field> PartitionWitness<'_, F> {
    pub(super) fn require_dense(&self) -> Result<()> {
        anyhow::ensure!(self.dense.is_some(), "dense witness storage is required");
        Ok(())
    }

    /// Sets a representative through shared access during scheduled dense generation.
    pub(super) fn set_rep_shared(&self, rep_index: usize, value: F) -> Result<()>
    where
        F: PrimeField64,
    {
        self.dense
            .as_ref()
            .expect("dense witness storage is required")
            .set_shared_encoded(rep_index, value, value.to_noncanonical_u64())
    }
}

impl<F: Field> Clone for PartitionWitness<'_, F> {
    /// Clones a non-dense witness, retaining its borrowed representative map.
    ///
    /// # Panics
    /// Panics if the witness uses dense storage.
    fn clone(&self) -> Self {
        assert!(self.dense.is_none(), "cannot clone a dense witness");
        Self {
            values: self.values.clone(),
            representative_map: self.representative_map,
            num_wires: self.num_wires,
            degree: self.degree,
            dense: None,
        }
    }
}

impl<F: Field> WitnessWrite<F> for PartitionWitness<'_, F> {
    fn set_target(&mut self, target: Target, value: F) -> Result<()> {
        self.set_target_returning_rep(target, value).map(|_| ())
    }
}

impl<F: Field> Witness<F> for PartitionWitness<'_, F> {
    fn try_get_target(&self, target: Target) -> Option<F> {
        let rep_index = self.representative_map[self.target_index(target)];
        match &self.dense {
            Some(dense) => dense.try_get(rep_index),
            None => self.values[rep_index],
        }
    }
}

#[cfg(test)]
mod tests {
    use plonky2_field::goldilocks_field::GoldilocksField;
    use plonky2_field::types::Field;

    use super::*;
    use crate::iop::generator::generate_partial_witness;
    use crate::plonk::circuit_builder::CircuitBuilder;
    use crate::plonk::circuit_data::CircuitConfig;
    use crate::plonk::config::PoseidonGoldilocksConfig;

    type F = GoldilocksField;
    type C = PoseidonGoldilocksConfig;
    const D: usize = 2;

    #[test]
    fn partition_witness_is_usable_under_a_field_bound() {
        fn round_trip<F: Field>(w: &mut PartitionWitness<'_, F>, t: Target, v: F) -> F {
            w.set_target(t, v).unwrap();
            w.clone().get_target(t)
        }
        let representative_map = [0, 1, 2];
        let mut witness = PartitionWitness::<F>::new(2, 1, &representative_map);
        let target = Target::VirtualTarget { index: 0 };
        assert_eq!(round_trip(&mut witness, target, F::TWO), F::TWO);
    }

    #[test]
    fn test_get_bool_target_valid_values() {
        let config = CircuitConfig::standard_recursion_config();
        let mut builder = CircuitBuilder::<F, D>::new(config);

        let bool_true = builder.add_virtual_bool_target_safe();
        let bool_false = builder.add_virtual_bool_target_safe();

        // Need at least one gate for a valid circuit
        let _ = builder.add_virtual_target();

        let mut pw = PartialWitness::new();
        pw.set_bool_target(bool_true, true).unwrap();
        pw.set_bool_target(bool_false, false).unwrap();

        let data = builder.build::<C>();
        let partition_witness =
            generate_partial_witness::<F, C, D>(pw, &data.prover_only, &data.common).unwrap();

        // Valid bool values should work
        assert_eq!(partition_witness.get_bool_target(bool_true).unwrap(), true);
        assert_eq!(
            partition_witness.get_bool_target(bool_false).unwrap(),
            false
        );
    }

    #[test]
    fn test_get_bool_target_invalid_value_returns_error() {
        let config = CircuitConfig::standard_recursion_config();
        let mut builder = CircuitBuilder::<F, D>::new(config);

        // Create a bare target (not constrained to be boolean)
        // and wrap it in BoolTarget to test the getter
        let target = builder.add_virtual_target();
        let bool_target = BoolTarget::new_unsafe(target);

        let mut pw = PartialWitness::new();
        // Set a non-boolean value
        pw.set_target(target, F::from_canonical_u64(42)).unwrap();

        let data = builder.build::<C>();
        let partition_witness =
            generate_partial_witness::<F, C, D>(pw, &data.prover_only, &data.common).unwrap();

        // Invalid bool value should return an error, not panic
        let result = partition_witness.get_bool_target(bool_target);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("non-boolean"));
    }

    #[test]
    fn non_dense_clone_preserves_aliases_and_has_independent_values() {
        let representatives = [0, 0, 2];
        let mut witness = PartitionWitness::<F>::new(3, 1, &representatives);
        witness.set_target(Target::wire(0, 0), F::ONE).unwrap();
        let mut cloned = witness.clone();
        assert!(core::ptr::eq(
            cloned.representative_map,
            witness.representative_map
        ));
        assert_eq!(cloned.num_wires, witness.num_wires);
        assert_eq!(cloned.degree, witness.degree);
        assert_eq!(cloned.values, witness.values);
        assert_eq!(cloned.get_target(Target::wire(0, 1)), F::ONE);
        cloned.set_target(Target::wire(0, 2), F::TWO).unwrap();
        assert!(!witness.contains(Target::wire(0, 2)));
    }

    #[test]
    #[should_panic(expected = "cannot clone a dense witness")]
    fn dense_witness_clone_is_rejected() {
        let representatives = [0];
        let witness = PartitionWitness::<F>::new_dense(1, 1, &representatives);
        let _ = witness.clone();
    }
}
