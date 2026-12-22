import Plonky2Bridge.Generated.PublicWrapper86.Tree
import Plonky2Bridge.Generated.PublicWrapper86.Dispatch
import Plonky2Bridge.Generated.PublicWrapper86.FwdJoin
import Plonky2Bridge.Generated.PublicWrapper86.Fwd

namespace Plonky2Bridge.PublicWrapper86

open Plonky2Spec (band bnot Digest4)
open Plonky2Spec.Wiring
open Plonky2Spec.Generated
open Plonky2Spec.Poseidon2 (St)
open WormholeSpec (Digest Felt PrivateBatchOutput PublicBatchOutput ExitSlot RandomOracle RPublicBatch
  RPrivateBatch RPublicBatch_totalExitSlots isDummyInner)

variable {p : ℕ} [Fact p.Prime]

set_option maxRecDepth 200000
set_option maxHeartbeats 0

set_option maxHeartbeats 20000000 in
/-- **The recorded public-batch wrapper satisfies `RPublicBatch`.** Every satisfying
    assignment decodes to an `RPublicBatch` instance on the 86 inner outputs, the
    aggregator address and the aggregated output; the oracle is irrelevant (the wrapper
    hashes nothing). -/
theorem sound (ro : RandomOracle) (hpg : WormholeSpec.goldilocks ≤ p)
    (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hdummyAmt : ∀ o ∈ inners a, isDummyInner o → ∀ e ∈ o.exitSlots, e.amount = 0) :
    RPublicBatch ro (inners a) (addr a) (out a) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  refine public_batch_val ro (rows a) (k := 32) (blockRef := blockRef a) rfl
    (dummyAll a h) (decBlock a) (decNum a) (decAsset a) (decFee a)
    (decSlots a) (decNulls a) rfl rfl rfl rfl
    (assetAll a h) (feeAll a h) (blockAll a h) (numberAll a h)
    (zeroAsset a h) (zeroFee a h) (zeroBlock a h) (zeroNumber a h)
    (exitFwd a h) (nullFwd a h) (shapeAll a) (countAll a h hpg) ?_
    (fun t ht => hdummyAmt t.2 (List.mem_map_of_mem ht))
  show (a (.virt 17902)).val = 86 * 32
  rw [ktot]
  have hc : (2752 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  rw [← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


/-- **The public-batch capstone on the recorded wiring.** `public_batch_end_to_end` with its
    decode hypotheses discharged by `sound`: a satisfying assignment of the `n_inner = 86`
    public-batch wrapper whose recursion gadgets accepted every inner private-batch proof
    (i) satisfies `RPublicBatch`, (ii) has the slot-count header equal to the sum of the
    inners' slot counts and (iii) attests every inner's `RPrivateBatch` — through
    `proof_sound` on the good events `hgw` for the inner wrapper's proofs and `hgl` for the
    leaf proofs, and the wired wrapper bridges below it. -/
theorem end_to_end_wired (perm : St p → St p) (hpg : WormholeSpec.goldilocks ≤ p)
    (hgw : GoodEvents perm Wrapper8.tree) (hgl : GoodEvents perm LeafCircuit.tree)
    (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hacc : ∀ i : Fin 86, ProofAccepted perm Wrapper8.tree ((List.ofFn (innerPis i)).map a)) :
    RPublicBatch (spongeRO perm) (inners a) (addr a) (out a)
      ∧ (out a).totalExitSlots = ((inners a).map fun o => o.exitSlots.length).sum
      ∧ ∀ o ∈ inners a, ∃ leaves us, RPrivateBatch (spongeRO perm) leaves us o := by
  have hinner : ∀ o ∈ inners a, ∃ leaves us, RPrivateBatch (spongeRO perm) leaves us o := by
    intro o ho
    rw [show inners a = List.ofFn (inner a) from rfl] at ho
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp ho
    rw [inner_eq]
    exact Wrapper8.accepted_sound perm hpg hgw hgl (hacc i)
  have hdummyAmt : ∀ o ∈ inners a, isDummyInner o → ∀ e ∈ o.exitSlots, e.amount = 0 := by
    intro o ho hd
    obtain ⟨leaves, us, hpriv⟩ := hinner o ho
    exact dummy_inner_exit_amounts_zero hpriv hd
  have hR := sound (spongeRO perm) hpg a h hdummyAmt
  exact ⟨hR, RPublicBatch_totalExitSlots hR, hinner⟩
end Plonky2Bridge.PublicWrapper86
