use anyhow::ensure;
use qp_plonky2_core::fri_validate_shape::check_fri_proof_counts;

use crate::field::extension::Extendable;
use crate::hash::hash_types::RichField;
use crate::plonk::circuit_data::CommonCircuitData;
use crate::plonk::config::GenericConfig;
use crate::plonk::proof::{OpeningSet, Proof, ProofWithPublicInputs};

pub(crate) fn validate_proof_with_pis_shape<F, C, const D: usize>(
    proof_with_pis: &ProofWithPublicInputs<F, C, D>,
    common_data: &CommonCircuitData<F, D>,
) -> anyhow::Result<()>
where
    F: RichField + Extendable<D>,
    C: GenericConfig<D, F = F>,
{
    let ProofWithPublicInputs {
        proof,
        public_inputs,
    } = proof_with_pis;
    validate_proof_shape(proof, common_data)?;
    ensure!(
        public_inputs.len() == common_data.num_public_inputs,
        "Number of public inputs doesn't match circuit data."
    );
    Ok(())
}

fn validate_proof_shape<F, C, const D: usize>(
    proof: &Proof<F, C, D>,
    common_data: &CommonCircuitData<F, D>,
) -> anyhow::Result<()>
where
    F: RichField + Extendable<D>,
    C: GenericConfig<D, F = F>,
{
    let config = &common_data.config;
    let Proof {
        wires_cap,
        plonk_zs_partial_products_cap,
        quotient_polys_cap,
        openings,
        opening_proof,
    } = proof;
    let OpeningSet {
        constants,
        plonk_sigmas,
        wires,
        plonk_zs,
        plonk_zs_next,
        partial_products,
        quotient_polys,
    } = openings;
    let fri_params = &common_data.fri_params;
    let cap_height = fri_params.config.cap_height;
    ensure!(wires_cap.has_height(cap_height));
    ensure!(plonk_zs_partial_products_cap.has_height(cap_height));
    ensure!(quotient_polys_cap.has_height(cap_height));
    ensure!(constants.len() == common_data.num_constants);
    ensure!(plonk_sigmas.len() == config.num_routed_wires);
    ensure!(wires.len() == config.num_wires);
    ensure!(plonk_zs.len() == config.num_challenges);
    ensure!(plonk_zs_next.len() == config.num_challenges);
    ensure!(partial_products.len() == config.num_challenges * common_data.num_partial_products);
    ensure!(quotient_polys.len() == common_data.num_quotient_polys());

    // Validate the parts of the FRI opening proof absorbed into the Fiat-Shamir transcript before
    // `get_challenges` hashes them; full per-query shape validation runs in `verify_fri_proof`.
    check_fri_proof_counts(
        opening_proof.commit_phase_merkle_caps.len(),
        opening_proof.query_round_proofs.len(),
        fri_params,
    )
    .map_err(anyhow::Error::msg)?;
    for cap in &opening_proof.commit_phase_merkle_caps {
        ensure!(cap.has_height(cap_height));
    }
    ensure!(opening_proof.final_poly.coeffs.len() == fri_params.final_poly_len());
    Ok(())
}
