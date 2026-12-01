use anyhow::{ensure, Result};

use crate::field::extension::Extendable;
use crate::fri::proof::{FriProof, FriProofTarget};
use crate::hash::hash_types::RichField;
use crate::iop::witness::WitnessWrite;
use crate::plonk::config::AlgebraicHasher;

/// Set the targets in a `FriProofTarget` to their corresponding values in a `FriProof`.
pub fn set_fri_proof_target<F, W, H, const D: usize>(
    witness: &mut W,
    fri_proof_target: &FriProofTarget<D>,
    fri_proof: &FriProof<F, H, D>,
) -> Result<()>
where
    F: RichField + Extendable<D>,
    W: WitnessWrite<F> + ?Sized,
    H: AlgebraicHasher<F>,
{
    witness.set_target(fri_proof_target.pow_witness, fri_proof.pow_witness)?;

    witness.set_extension_targets(&fri_proof_target.final_poly.0, &fri_proof.final_poly.coeffs)?;

    let target_caps = &fri_proof_target.commit_phase_merkle_caps;
    let proof_caps = &fri_proof.commit_phase_merkle_caps;
    ensure!(
        target_caps.len() == proof_caps.len(),
        "fri_proof->commit_phase_merkle_caps target length ({}) does not match proof length ({})",
        target_caps.len(),
        proof_caps.len()
    );
    for (target_cap, proof_cap) in target_caps.iter().zip(proof_caps) {
        witness.set_cap_target(target_cap, proof_cap)?;
    }

    ensure!(
        fri_proof_target.query_round_proofs.len() == fri_proof.query_round_proofs.len(),
        "fri_proof->query_round_proofs target length ({}) does not match proof length ({})",
        fri_proof_target.query_round_proofs.len(),
        fri_proof.query_round_proofs.len()
    );
    for (query_round_index, (qt, q)) in fri_proof_target
        .query_round_proofs
        .iter()
        .zip(&fri_proof.query_round_proofs)
        .enumerate()
    {
        ensure!(
            qt.initial_trees_proof.evals_proofs.len() == q.initial_trees_proof.evals_proofs.len(),
            "fri_proof->query_round_proofs[{query_round_index}]->initial_trees_proof target length ({}) does not match proof length ({})",
            qt.initial_trees_proof.evals_proofs.len(),
            q.initial_trees_proof.evals_proofs.len()
        );
        for (oracle_index, (at, a)) in qt
            .initial_trees_proof
            .evals_proofs
            .iter()
            .zip(&q.initial_trees_proof.evals_proofs)
            .enumerate()
        {
            ensure!(
                at.0.len() == a.0.len(),
                "fri_proof->query_round_proofs[{query_round_index}]->initial_trees_proof->evals_proofs[{oracle_index}] target length ({}) does not match proof length ({})",
                at.0.len(),
                a.0.len()
            );
            witness.set_target_arr(&at.0, &a.0)?;

            ensure!(
                at.1.siblings.len() == a.1.siblings.len(),
                "fri_proof->query_round_proofs[{query_round_index}]->initial_trees_proof->evals_proofs[{oracle_index}]->siblings target length ({}) does not match proof length ({})",
                at.1.siblings.len(),
                a.1.siblings.len()
            );
            for (&target, &sibling) in at.1.siblings.iter().zip(&a.1.siblings) {
                witness.set_hash_target(target, sibling)?;
            }
        }

        ensure!(
            qt.steps.len() == q.steps.len(),
            "fri_proof->query_round_proofs[{query_round_index}]->steps target length ({}) does not match proof length ({})",
            qt.steps.len(),
            q.steps.len()
        );
        for (step_index, (st, s)) in qt.steps.iter().zip(&q.steps).enumerate() {
            ensure!(
                st.evals.len() == s.evals.len(),
                "fri_proof->query_round_proofs[{query_round_index}]->steps[{step_index}]->evals target length ({}) does not match proof length ({})",
                st.evals.len(),
                s.evals.len()
            );
            witness.set_extension_targets(&st.evals, &s.evals)?;

            ensure!(
                st.merkle_proof.siblings.len() == s.merkle_proof.siblings.len(),
                "fri_proof->query_round_proofs[{query_round_index}]->steps[{step_index}]->merkle_proof->siblings target length ({}) does not match proof length ({})",
                st.merkle_proof.siblings.len(),
                s.merkle_proof.siblings.len()
            );
            for (&target, &sibling) in st
                .merkle_proof
                .siblings
                .iter()
                .zip(&s.merkle_proof.siblings)
            {
                witness.set_hash_target(target, sibling)?;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::goldilocks_field::GoldilocksField;
    use crate::field::types::Field;
    use crate::hash::hash_types::{HashOut, HashOutTarget, MerkleCapTarget};
    use crate::hash::merkle_tree::MerkleCap;
    use crate::hash::poseidon::PoseidonHash;
    use crate::iop::ext_target::ExtensionTarget;
    use crate::iop::target::Target;
    use crate::iop::witness::PartialWitness;
    use crate::plonk::circuit_builder::CircuitBuilder;
    use crate::plonk::circuit_data::CircuitConfig;
    use crate::plonk::config::PoseidonGoldilocksConfig;

    type F = GoldilocksField;
    type H = PoseidonHash;
    type C = PoseidonGoldilocksConfig;
    const D: usize = 2;

    #[test]
    fn witness_setters_reject_length_mismatches() {
        let mut pw = PartialWitness::<F>::new();
        let cap_target = MerkleCapTarget(vec![HashOutTarget {
            elements: [Target::VirtualTarget { index: 0 }; 4],
        }]);
        let wrong_cap = MerkleCap::<F, H>(vec![HashOut::ZERO; 2]);
        assert!(pw.set_cap_target(&cap_target, &wrong_cap).is_err());

        let ext_targets = vec![ExtensionTarget([
            Target::VirtualTarget { index: 0 },
            Target::VirtualTarget { index: 1 },
        ])];
        assert!(pw.set_extension_targets(&ext_targets, &[]).is_err());
    }

    #[test]
    fn set_proof_target_rejects_compensating_opening_length_changes() {
        let config = CircuitConfig::standard_recursion_config();
        let mut inner_builder = CircuitBuilder::<F, D>::new(config.clone());
        let x = inner_builder.add_virtual_target();
        let y = inner_builder.mul(x, x);
        inner_builder.register_public_input(y);
        let inner_data = inner_builder.build::<C>();

        let mut inner_pw = PartialWitness::new();
        inner_pw.set_target(x, F::from_canonical_u64(7)).unwrap();
        let honest_proof = inner_data.prove(inner_pw).unwrap();
        inner_data.verify(honest_proof.clone()).unwrap();

        let mut outer_builder = CircuitBuilder::<F, D>::new(config);
        let proof_target = outer_builder.add_virtual_proof_with_pis(&inner_data.common);

        let mut valid_pw = PartialWitness::new();
        valid_pw
            .set_proof_with_pis_target(&proof_target, &honest_proof)
            .unwrap();

        let mut malformed = honest_proof.clone();
        let moved = malformed
            .proof
            .openings
            .constants
            .pop()
            .expect("circuit has constant openings");
        malformed.proof.openings.plonk_sigmas.insert(0, moved);
        assert!(inner_data.verify(malformed.clone()).is_err());

        let mut malformed_pw = PartialWitness::new();
        assert!(malformed_pw
            .set_proof_with_pis_target(&proof_target, &malformed)
            .is_err());
    }
}
