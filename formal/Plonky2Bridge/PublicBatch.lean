/-
  The public-batch wrapper across the `.val` seam (PLAN.md Step 7a).

  `build_public_batch_constraints` (wormhole/aggregator/src/public_batch/circuit/
  circuit_logic.rs) does, per inner private-batch proof:
    * `is_dummy_i = bytes_digest_eq(block_hash_i, 0)`, `is_real_i = not(is_dummy_i)`;
    * witnessed public header references `(asset_id_ref, volume_fee_bps_ref, block_hash_ref,
      block_number_ref)` with multiplicative consistency `is_real_i * (field_i - ref) == 0`;
    * an `and`-fold `all_dummy = is_dummy_0 ∧ … ∧ is_dummy_{n-1}` with all-dummy zeroing
      `all_dummy * ref == 0` on every header reference;
    * `mul(is_real_i, ·)` on every exit-slot destination account limb and nullifier limb,
      with exit-slot amounts forwarded verbatim (valid dummy inners have zero exit amounts
      via `RPrivateBatch`), forwarded in order;
    * the constant `n_inner · slots_per_inner` as the slot-count header.

  This module lifts each of those through `ZMod.val` into the conjuncts of
  `WormholeSpec.RPublicBatch` (`public_batch_val`) and re-attests each inner's `RPrivateBatch`
  (`public_batch_end_to_end`). As in the private-batch bridge,
  the *decode* hypotheses (which public-input wire carries which spec value) are the explicit
  boundary; the dummy flag's meaning, the header reference, the consistency checks and the
  forwarding masks are all derived from the gadget lemmas rather than assumed.
-/
import Plonky2Bridge

namespace Plonky2Bridge

open Plonky2Spec (IsBool band bnot bor Digest4 real_block_matches IsEqual isEqual_isBool
  isEqual_iff digestEq bytesDigestEq_spec)
open WormholeSpec (Digest RandomOracle PrivateBatchOutput PublicBatchOutput RPublicBatch
  isDummyInner isRealInnerB forwardedSlots forwardedNullifiers innerReferenceFromFirstReal
  ExitSlot RPrivateBatch RPublicBatch_totalExitSlots)

variable {p : ℕ} [Fact p.Prime]

/-! ### Field witness for one inner proof -/

/-- The public-input wires of one inner private-batch proof that the public-batch wrapper
    reads, plus the `is_equal` witnesses (`equal` flag and auxiliary inverse per limb) of the
    `bytes_digest_eq(block_hash, 0)` dummy check. The dummy flag itself is not a field: it is
    the gadget's output, `InnerRow.isDummy`. -/
structure InnerRow (p : ℕ) where
  blockHash : Digest4 p
  dummyEq : Fin 4 → ZMod p
  dummyInv : Fin 4 → ZMod p
  blockNumber : ZMod p
  assetId : ZMod p
  fee : ZMod p
  slots : List (SlotF p)
  nulls : List (Digest4 p)

/-- `is_dummy = bytes_digest_eq(block_hash, 0)`: the `and`-tree of the per-limb flags. -/
def InnerRow.isDummy (r : InnerRow p) : ZMod p := digestEq r.dummyEq

/-- The constraints `bytes_digest_eq(block_hash, 0)` emits: one `is_equal` per limb against
    the zero sentinel. -/
def DummyCheck (r : InnerRow p) : Prop :=
  ∀ j, IsEqual (r.blockHash j) 0 (r.dummyEq j) (r.dummyInv j)

/-- One aligned witness row: the field wires and the decoded inner output. -/
abbrev InnerPair (p : ℕ) := InnerRow p × PrivateBatchOutput

/-- The all-zero digest sentinel the dummy check compares against. -/
def zeroDigest4 : Digest4 p := fun _ => 0

theorem valDigest_zeroDigest4 : valDigest (zeroDigest4 (p := p)) = Digest.zero := by
  simp [valDigest, zeroDigest4, Digest.zero]

/-- The dummy check's constraints force the flag boolean and `= 1` iff the block hash is the
    zero sentinel (`bytesDigestEq_spec`). -/
theorem dummyCheck_spec {r : InnerRow p} (h : DummyCheck r) :
    IsBool r.isDummy ∧ (r.isDummy = 1 ↔ r.blockHash = zeroDigest4) :=
  bytesDigestEq_spec (a := r.blockHash) (c := zeroDigest4) h

/-- The dummy flag, derived from its constraints, decodes to the spec's `isDummyInner`. -/
theorem innerDummy_val {t : InnerPair p} (h : DummyCheck t.1)
    (hdec : valDigest t.1.blockHash = t.2.blockHash) :
    t.1.isDummy = 1 ↔ isDummyInner t.2 := by
  rw [(dummyCheck_spec h).2]
  show t.1.blockHash = zeroDigest4 ↔ t.2.blockHash = Digest.zero
  rw [← hdec, ← valDigest_zeroDigest4 (p := p)]
  exact ⟨fun h => h ▸ rfl, fun h => valDigest_injective h⟩

theorem isRealInnerB_eq_true_iff {o : PrivateBatchOutput} :
    isRealInnerB o = true ↔ ¬ isDummyInner o := by
  simp [isRealInnerB]

theorem bnot_zero : bnot (0 : ZMod p) = 1 := by simp [bnot]
theorem bor_zero_left (x : ZMod p) : bor 0 x = x := by simp [bor]
theorem band_one_right (x : ZMod p) : band x 1 = x := by simp [band]

/-! ### Witnessed header references and multiplicative consistency -/

/-- Left `band`-fold of `isDummy` across the rows (`1` when every row is dummy). -/
def allDummyF (rows : List (InnerPair p)) : ZMod p :=
  match rows with
  | [] => 1
  | t :: rest => List.foldl band t.1.isDummy (rest.map fun q => q.1.isDummy)

theorem foldl_band_eq_one : ∀ (init : ZMod p) (xs : List (ZMod p)),
    init = 1 → (∀ x ∈ xs, x = 1) → List.foldl band init xs = 1
  | _, [], hinit, _ => hinit
  | init, x :: xs, hinit, hxs => by
      rw [List.foldl_cons, hinit, hxs x List.mem_cons_self]
      exact foldl_band_eq_one _ xs (by simp [band])
        (fun y hy => hxs y (List.mem_cons_of_mem _ hy))

theorem allDummyF_eq_one {rows : List (InnerPair p)}
    (hall : ∀ t ∈ rows, t.1.isDummy = 1) :
    allDummyF rows = 1 := by
  cases rows with
  | nil => rfl
  | cons t rest =>
      apply foldl_band_eq_one
      · exact hall t List.mem_cons_self
      · intro x hx
        obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hx
        exact hall q (List.mem_cons_of_mem _ hq)

/-- Multiplicative consistency `bnot is_dummy * (x - ref) = 0`: any real row (`is_dummy ≠ 1`)
    forces `x = ref`. -/
theorem mulConsistency_eq {is_dummy x ref : ZMod p} (hb : IsBool is_dummy)
    (hnd : is_dummy ≠ 1) (h : bnot is_dummy * (x - ref) = 0) : x = ref := by
  have h0 : is_dummy = 0 := hb.resolve_right hnd
  rw [h0, bnot_zero, one_mul] at h
  exact sub_eq_zero.mp h

/-- **Header bridge.** Witnessed header references forced equal to every real inner's header
    and zeroed when all inners are dummy satisfy `innerReferenceFromFirstReal`. -/
theorem innerReference_val_bridge (rows : List (InnerPair p)) {out : PublicBatchOutput}
    {assetRef feeRef numRef : ZMod p} {blockRef : Digest4 p}
    (hb : ∀ t ∈ rows, IsBool t.1.isDummy)
    (hd : ∀ t ∈ rows, t.1.isDummy = 1 ↔ isDummyInner t.2)
    (hdecBlock : ∀ t ∈ rows, valDigest t.1.blockHash = t.2.blockHash)
    (hdecNum : ∀ t ∈ rows, t.1.blockNumber.val = t.2.blockNumber)
    (hdecAsset : ∀ t ∈ rows, t.1.assetId.val = t.2.assetId)
    (hdecFee : ∀ t ∈ rows, t.1.fee.val = t.2.volumeFeeBps)
    (hblock : out.blockHash = valDigest blockRef)
    (hnum : out.blockNumber = numRef.val)
    (hasset : out.assetId = assetRef.val)
    (hfee : out.volumeFeeBps = feeRef.val)
    (hcAsset : ∀ t ∈ rows, bnot t.1.isDummy * (t.1.assetId - assetRef) = 0)
    (hcFee : ∀ t ∈ rows, bnot t.1.isDummy * (t.1.fee - feeRef) = 0)
    (hcBlock : ∀ t ∈ rows, ∀ j, bnot t.1.isDummy * (t.1.blockHash j - blockRef j) = 0)
    (hcNum : ∀ t ∈ rows, bnot t.1.isDummy * (t.1.blockNumber - numRef) = 0)
    (hzAsset : allDummyF rows * assetRef = 0)
    (hzFee : allDummyF rows * feeRef = 0)
    (hzBlock : ∀ j, allDummyF rows * blockRef j = 0)
    (hzNum : allDummyF rows * numRef = 0) :
    innerReferenceFromFirstReal (rows.map Prod.snd) out := by
  unfold innerReferenceFromFirstReal
  have hfm : (rows.map Prod.snd).find? isRealInnerB
      = (rows.find? fun t => isRealInnerB t.2).map Prod.snd := List.find?_map
  rw [hfm]
  cases hf : rows.find? (fun t => isRealInnerB t.2) with
  | none =>
      simp only [Option.map_none]
      have hall : ∀ t ∈ rows, t.1.isDummy = 1 := by
        intro t ht
        have hnf := List.find?_eq_none.mp hf t ht
        have hdum : isDummyInner t.2 := by
          by_contra hnr
          exact hnf (isRealInnerB_eq_true_iff.mpr hnr)
        exact (hd t ht).mpr hdum
      have had : allDummyF rows = 1 := allDummyF_eq_one hall
      rw [had, one_mul] at hzAsset hzFee hzNum
      have hzb : blockRef = zeroDigest4 := by
        funext j
        have hzj := hzBlock j
        rwa [had, one_mul] at hzj
      rw [hblock, hnum, hasset, hfee, hzb, hzNum, hzAsset, hzFee]
      exact ⟨valDigest_zeroDigest4, ZMod.val_zero, ZMod.val_zero, ZMod.val_zero⟩
  | some t =>
      have ht : t ∈ rows := List.mem_of_find?_eq_some hf
      have hreal : ¬ isDummyInner t.2 :=
        isRealInnerB_eq_true_iff.mp (List.find?_some (p := fun q : InnerPair p => isRealInnerB q.2) hf)
      have hnd : t.1.isDummy ≠ 1 := fun h1 => hreal ((hd t ht).mp h1)
      simp only [Option.map_some]
      refine ⟨?_, ?_, ?_, ?_⟩
      · rw [hblock, ← hdecBlock t ht]
        exact (congrArg valDigest
          (funext fun j => mulConsistency_eq (hb t ht) hnd (hcBlock t ht j))).symm
      · rw [hnum, ← hdecNum t ht]
        exact (congrArg ZMod.val (mulConsistency_eq (hb t ht) hnd (hcNum t ht))).symm
      · rw [hasset, ← hdecAsset t ht]
        exact (congrArg ZMod.val (mulConsistency_eq (hb t ht) hnd (hcAsset t ht))).symm
      · rw [hfee, ← hdecFee t ht]
        exact (congrArg ZMod.val (mulConsistency_eq (hb t ht) hnd (hcFee t ht))).symm

/-! ### Metadata consistency -/

/-- The constraints of one `or(is_dummy, is_equal(x, ref)) == 1` check: an `is_equal`
    witness (`m`, `inv`) for `x` against `ref`, and the `or` connected to `one`. -/
def ConsistencyCheck (is_dummy x ref : ZMod p) : Prop :=
  ∃ m inv : ZMod p, IsEqual x ref m inv ∧ bor is_dummy m = 1

theorem consistency_val {is_dummy x ref : ZMod p} (hb : IsBool is_dummy)
    (hnd : is_dummy ≠ 1) (h : ConsistencyCheck is_dummy x ref) : x.val = ref.val := by
  obtain ⟨m, inv, heq, hcons⟩ := h
  exact congrArg ZMod.val
    (real_block_matches hb (isEqual_isBool heq) hcons (isEqual_iff heq) hnd)

/-- The digest-valued check: `or(is_dummy, bytes_digest_eq(x, ref)) == 1`, with the four
    per-limb `is_equal` witnesses. -/
def DigestConsistencyCheck (is_dummy : ZMod p) (x ref : Digest4 p) : Prop :=
  ∃ e inv : Fin 4 → ZMod p,
    (∀ j, IsEqual (x j) (ref j) (e j) (inv j)) ∧ bor is_dummy (digestEq e) = 1

theorem digestConsistency_val {is_dummy : ZMod p} {x ref : Digest4 p} (hb : IsBool is_dummy)
    (hnd : is_dummy ≠ 1) (h : DigestConsistencyCheck is_dummy x ref) :
    valDigest x = valDigest ref := by
  obtain ⟨e, inv, heq, hcons⟩ := h
  obtain ⟨hm, hmEq⟩ := bytesDigestEq_spec heq
  exact congrArg valDigest (real_block_matches hb hm hcons hmEq hnd)

/-- **Metadata bridge.** Every non-dummy inner agrees with the witnessed header references. -/
theorem innerMetadata_val_bridge (rows : List (InnerPair p)) {out : PublicBatchOutput}
    {assetRef feeRef : ZMod p} {blockRef : Digest4 p}
    (hb : ∀ t ∈ rows, IsBool t.1.isDummy)
    (hd : ∀ t ∈ rows, t.1.isDummy = 1 ↔ isDummyInner t.2)
    (hdecBlock : ∀ t ∈ rows, valDigest t.1.blockHash = t.2.blockHash)
    (hdecAsset : ∀ t ∈ rows, t.1.assetId.val = t.2.assetId)
    (hdecFee : ∀ t ∈ rows, t.1.fee.val = t.2.volumeFeeBps)
    (hblock : out.blockHash = valDigest blockRef)
    (hasset : out.assetId = assetRef.val)
    (hfee : out.volumeFeeBps = feeRef.val)
    (hcAsset : ∀ t ∈ rows, bnot t.1.isDummy * (t.1.assetId - assetRef) = 0)
    (hcFee : ∀ t ∈ rows, bnot t.1.isDummy * (t.1.fee - feeRef) = 0)
    (hcBlock : ∀ t ∈ rows, ∀ j, bnot t.1.isDummy * (t.1.blockHash j - blockRef j) = 0) :
    ∀ o ∈ rows.map Prod.snd, ¬ isDummyInner o →
      o.assetId = out.assetId ∧ o.volumeFeeBps = out.volumeFeeBps ∧ o.blockHash = out.blockHash := by
  intro o ho hreal
  obtain ⟨t, ht, rfl⟩ := List.mem_map.1 ho
  have hnd : t.1.isDummy ≠ 1 := fun h1 => hreal ((hd t ht).mp h1)
  refine ⟨?_, ?_, ?_⟩
  · rw [hasset, ← hdecAsset t ht]
    exact congrArg ZMod.val (mulConsistency_eq (hb t ht) hnd (hcAsset t ht))
  · rw [hfee, ← hdecFee t ht]
    exact congrArg ZMod.val (mulConsistency_eq (hb t ht) hnd (hcFee t ht))
  · rw [hblock, ← hdecBlock t ht]
    exact congrArg valDigest
      (funext fun j => mulConsistency_eq (hb t ht) hnd (hcBlock t ht j))

/-! ### Forwarding -/

/-- The masked slot region the wrapper emits, in order. -/
def forwardedSlotsF (rows : List (InnerPair p)) : List (SlotF p) :=
  (rows.map fun t => t.1.slots.map (maskSlot t.1.isDummy)).flatten

/-- The masked nullifier region the wrapper emits, in order. -/
def forwardedNullsF (rows : List (InnerPair p)) : List (Digest4 p) :=
  (rows.map fun t => t.1.nulls.map fun x => fun j => bnot t.1.isDummy * x j).flatten

omit [Fact p.Prime] in
theorem maskedInputTotal_eq_zero {leaves : List WormholeSpec.LeafPublic}
    (hd : ∀ q ∈ leaves, WormholeSpec.isDummyPrivateBatch q) :
    WormholeSpec.maskedInputTotal leaves = 0 := by
  induction leaves with
  | nil => rfl
  | cons q rest ih =>
      simp only [WormholeSpec.maskedInputTotal, if_pos (hd q List.mem_cons_self)]
      rw [ih (fun r hr => hd r (List.mem_cons_of_mem _ hr))]

omit [Fact p.Prime] in
theorem slotsTotal_eq_zero_mem {slots : List ExitSlot}
    (hz : WormholeSpec.slotsTotal slots = 0) :
    ∀ s ∈ slots, s.amount = 0 := by
  induction slots with
  | nil => intro _ hs; exact absurd hs List.not_mem_nil
  | cons s rest ih =>
      obtain ⟨hhead, htail⟩ := Nat.add_eq_zero_iff.mp hz
      intro e he
      rcases List.mem_cons.1 he with rfl | hrest
      · exact hhead
      · exact ih htail e hrest

omit [Fact p.Prime] in
/-- Every valid dummy inner private batch has zero exit-slot amounts: `blockHash = 0` forces
    all its leaves to be dummies (`referenceFromFirstReal`), so its masked input total is `0`,
    and fee conservation (`RPrivateBatch_settlement_le_input`) forces every exit amount to `0`. -/
theorem dummy_inner_exit_amounts_zero {ro : RandomOracle}
    {leaves : List WormholeSpec.LeafPublic} {us : List (List WormholeSpec.Felt)}
    {o : PrivateBatchOutput} (h : RPrivateBatch ro leaves us o) (hd : isDummyInner o) :
    ∀ e ∈ o.exitSlots, e.amount = 0 := by
  have hall : ∀ q ∈ leaves, WormholeSpec.isDummyPrivateBatch q := by
    have href := h.2.1
    unfold WormholeSpec.referenceFromFirstReal at href
    cases hf : leaves.find? WormholeSpec.isRealB with
    | none =>
        intro q hq
        exact WormholeSpec.isRealB_false_iff.mp
          (Bool.eq_false_iff.mpr (List.find?_eq_none.mp hf q hq))
    | some q =>
        rw [hf] at href
        have hreal : ¬ WormholeSpec.isDummyPrivateBatch q :=
          WormholeSpec.isRealB_true_iff.mp (List.find?_some hf)
        exact absurd (href.1.symm.trans hd) hreal
  have hle := WormholeSpec.RPrivateBatch_settlement_le_input h
  rw [maskedInputTotal_eq_zero hall] at hle
  exact slotsTotal_eq_zero_mem (Nat.eq_zero_of_le_zero hle)

theorem forwardedSlotsF_val (rows : List (InnerPair p))
    (hb : ∀ t ∈ rows, IsBool t.1.isDummy)
    (hd : ∀ t ∈ rows, t.1.isDummy = 1 ↔ isDummyInner t.2)
    (hdec : ∀ t ∈ rows, t.1.slots.map valSlot = t.2.exitSlots)
    (hdummyAmt : ∀ t ∈ rows, isDummyInner t.2 → ∀ e ∈ t.2.exitSlots, e.amount = 0) :
    (forwardedSlotsF rows).map valSlot = ((rows.map Prod.snd).map forwardedSlots).flatten := by
  unfold forwardedSlotsF
  rw [List.map_flatten, List.map_map, List.map_map]
  congr 1
  apply List.map_congr_left
  intro t ht
  exact forwardedSlots_val_bridge _ (hb t ht) (hd t ht) (hdec t ht) (hdummyAmt t ht)

theorem forwardedNullsF_val (rows : List (InnerPair p))
    (hb : ∀ t ∈ rows, IsBool t.1.isDummy)
    (hd : ∀ t ∈ rows, t.1.isDummy = 1 ↔ isDummyInner t.2)
    (hdec : ∀ t ∈ rows, t.1.nulls.map valDigest = t.2.nullifiers) :
    (forwardedNullsF rows).map valDigest
      = ((rows.map Prod.snd).map forwardedNullifiers).flatten := by
  unfold forwardedNullsF
  rw [List.map_flatten, List.map_map, List.map_map]
  congr 1
  apply List.map_congr_left
  intro t ht
  exact forwardedNullifiers_val_bridge _ (hb t ht) (hd t ht) (hdec t ht)

/-- The slot-count header: `n_inner · slots_per_inner` is the forwarded region's length
    once every inner has the shape-checked `slots_per_inner` slots. -/
theorem forwardedSlotsF_length (rows : List (InnerPair p)) {k : ℕ}
    (hshape : ∀ t ∈ rows, t.1.slots.length = k) :
    (forwardedSlotsF rows).length = rows.length * k := by
  unfold forwardedSlotsF
  rw [List.length_flatten, List.map_map]
  have : (rows.map ((fun l : List (SlotF p) => l.length) ∘ fun t => t.1.slots.map (maskSlot t.1.isDummy)))
      = rows.map fun _ => k := by
    apply List.map_congr_left
    intro t ht
    simp only [Function.comp, List.length_map]
    exact hshape t ht
  rw [this, List.map_const', List.sum_replicate, smul_eq_mul]

/-! ### Composition -/

/-- **Wrapper-logic `.val` composition (public batch).** From the gadget *constraints* —
    the per-limb `is_equal` witnesses of each `bytes_digest_eq(block_hash_i, 0)` dummy check
    (`DummyCheck`), the multiplicative consistency constraints
    `bnot is_dummy * (field - ref) = 0`, and the all-dummy zeroing constraints
    `allDummyF rows * ref = 0` — plus the witnessed header outputs and the forwarded regions
    decoded from the masked field regions, the public-batch wrapper satisfies `RPublicBatch`.
    Booleanity of the dummy flags is derived (`bytesDigestEq_spec`), not assumed. -/
theorem public_batch_val (ro : RandomOracle) (rows : List (InnerPair p)) {addr : Digest}
    {out : PublicBatchOutput} {k : ℕ}
    {assetRef feeRef numRef : ZMod p} {blockRef : Digest4 p}
    (haddr : out.aggregatorAddress = addr)
    -- dummy checks: `bytes_digest_eq(block_hash_i, 0)` constraints
    (hdummy : ∀ t ∈ rows, DummyCheck t.1)
    -- inner public-input decodes
    (hdecBlock : ∀ t ∈ rows, valDigest t.1.blockHash = t.2.blockHash)
    (hdecNum : ∀ t ∈ rows, t.1.blockNumber.val = t.2.blockNumber)
    (hdecAsset : ∀ t ∈ rows, t.1.assetId.val = t.2.assetId)
    (hdecFee : ∀ t ∈ rows, t.1.fee.val = t.2.volumeFeeBps)
    (hdecSlots : ∀ t ∈ rows, t.1.slots.map valSlot = t.2.exitSlots)
    (hdecNulls : ∀ t ∈ rows, t.1.nulls.map valDigest = t.2.nullifiers)
    -- header outputs are the witnessed references
    (hblock : out.blockHash = valDigest blockRef)
    (hnum : out.blockNumber = numRef.val)
    (hasset : out.assetId = assetRef.val)
    (hfee : out.volumeFeeBps = feeRef.val)
    -- multiplicative consistency constraints
    (hcAsset : ∀ t ∈ rows, bnot t.1.isDummy * (t.1.assetId - assetRef) = 0)
    (hcFee : ∀ t ∈ rows, bnot t.1.isDummy * (t.1.fee - feeRef) = 0)
    (hcBlock : ∀ t ∈ rows, ∀ j, bnot t.1.isDummy * (t.1.blockHash j - blockRef j) = 0)
    (hcNum : ∀ t ∈ rows, bnot t.1.isDummy * (t.1.blockNumber - numRef) = 0)
    -- all-dummy zeroing constraints
    (hzAsset : allDummyF rows * assetRef = 0)
    (hzFee : allDummyF rows * feeRef = 0)
    (hzBlock : ∀ j, allDummyF rows * blockRef j = 0)
    (hzNum : allDummyF rows * numRef = 0)
    -- forwarded regions and the slot-count constants
    (hexits : out.exitSlots = (forwardedSlotsF rows).map valSlot)
    (hnulls : out.nullifiers = (forwardedNullsF rows).map valDigest)
    (hshape : ∀ t ∈ rows, t.1.slots.length = k)
    -- each inner's slot-count header is `connect`ed to the configured `slots_per_inner`
    (hcount : ∀ t ∈ rows, t.2.numExitSlots = k)
    (htot : out.totalExitSlots = rows.length * k)
    (hdummyAmt : ∀ t ∈ rows, isDummyInner t.2 → ∀ e ∈ t.2.exitSlots, e.amount = 0) :
    RPublicBatch ro (rows.map Prod.snd) addr out := by
  have hb : ∀ t ∈ rows, IsBool t.1.isDummy := fun t ht => (dummyCheck_spec (hdummy t ht)).1
  have hd : ∀ t ∈ rows, t.1.isDummy = 1 ↔ isDummyInner t.2 :=
    fun t ht => innerDummy_val (hdummy t ht) (hdecBlock t ht)
  refine ⟨haddr,
    innerReference_val_bridge rows hb hd hdecBlock hdecNum hdecAsset hdecFee hblock hnum hasset hfee
      hcAsset hcFee hcBlock hcNum hzAsset hzFee hzBlock hzNum,
    innerMetadata_val_bridge rows hb hd hdecBlock hdecAsset hdecFee hblock hasset hfee
      hcAsset hcFee hcBlock,
    ?_, ?_, ?_, ?_⟩
  · rw [hexits]; exact forwardedSlotsF_val rows hb hd hdecSlots hdummyAmt
  · rw [hnulls]; exact forwardedNullsF_val rows hb hd hdecNulls
  · intro o ho
    obtain ⟨t, ht, rfl⟩ := List.mem_map.1 ho
    rw [hcount t ht, ← hdecSlots t ht, List.length_map, hshape t ht]
  · rw [htot, hexits, List.length_map]; exact (forwardedSlotsF_length rows hshape).symm

/-- **End-to-end public-batch soundness.** A satisfied public-batch wrapper each of whose
    inners satisfies `RPrivateBatch` (i) satisfies `RPublicBatch`, (ii) has the slot-count
    header equal to the sum of the inners' slot counts, and (iii) re-attests every inner's
    `RPrivateBatch`. On the exported wiring the inners' `RPrivateBatch` is discharged from
    the accepted proofs by `Wrapper{2,4}.accepted_sound` through
    `Plonky2Bridge.proof_sound` (`PublicWrapper{2,4}.end_to_end_wired`); this theorem is
    standard-axioms-only. -/
theorem public_batch_end_to_end (ro : RandomOracle) (rows : List (InnerPair p)) {addr : Digest}
    {out : PublicBatchOutput} {k : ℕ}
    {assetRef feeRef numRef : ZMod p} {blockRef : Digest4 p}
    (haddr : out.aggregatorAddress = addr)
    (hdummy : ∀ t ∈ rows, DummyCheck t.1)
    (hdecBlock : ∀ t ∈ rows, valDigest t.1.blockHash = t.2.blockHash)
    (hdecNum : ∀ t ∈ rows, t.1.blockNumber.val = t.2.blockNumber)
    (hdecAsset : ∀ t ∈ rows, t.1.assetId.val = t.2.assetId)
    (hdecFee : ∀ t ∈ rows, t.1.fee.val = t.2.volumeFeeBps)
    (hdecSlots : ∀ t ∈ rows, t.1.slots.map valSlot = t.2.exitSlots)
    (hdecNulls : ∀ t ∈ rows, t.1.nulls.map valDigest = t.2.nullifiers)
    (hblock : out.blockHash = valDigest blockRef)
    (hnum : out.blockNumber = numRef.val)
    (hasset : out.assetId = assetRef.val)
    (hfee : out.volumeFeeBps = feeRef.val)
    (hcAsset : ∀ t ∈ rows, bnot t.1.isDummy * (t.1.assetId - assetRef) = 0)
    (hcFee : ∀ t ∈ rows, bnot t.1.isDummy * (t.1.fee - feeRef) = 0)
    (hcBlock : ∀ t ∈ rows, ∀ j, bnot t.1.isDummy * (t.1.blockHash j - blockRef j) = 0)
    (hcNum : ∀ t ∈ rows, bnot t.1.isDummy * (t.1.blockNumber - numRef) = 0)
    (hzAsset : allDummyF rows * assetRef = 0)
    (hzFee : allDummyF rows * feeRef = 0)
    (hzBlock : ∀ j, allDummyF rows * blockRef j = 0)
    (hzNum : allDummyF rows * numRef = 0)
    (hexits : out.exitSlots = (forwardedSlotsF rows).map valSlot)
    (hnulls : out.nullifiers = (forwardedNullsF rows).map valDigest)
    (hshape : ∀ t ∈ rows, t.1.slots.length = k)
    -- each inner's slot-count header is `connect`ed to the configured `slots_per_inner`
    (hcount : ∀ t ∈ rows, t.2.numExitSlots = k)
    (htot : out.totalExitSlots = rows.length * k)
    (hinner : ∀ o ∈ rows.map Prod.snd, ∃ leaves us, RPrivateBatch ro leaves us o) :
    RPublicBatch ro (rows.map Prod.snd) addr out
      ∧ out.totalExitSlots = ((rows.map Prod.snd).map fun o => o.exitSlots.length).sum
      ∧ ∀ o ∈ rows.map Prod.snd, ∃ leaves us, RPrivateBatch ro leaves us o := by
  have hdummyAmt : ∀ t ∈ rows, isDummyInner t.2 → ∀ e ∈ t.2.exitSlots, e.amount = 0 := by
    intro t ht hd
    obtain ⟨leaves, us, hpriv⟩ := hinner t.2 (List.mem_map_of_mem ht)
    exact dummy_inner_exit_amounts_zero hpriv hd
  have hR := public_batch_val ro rows haddr hdummy hdecBlock hdecNum hdecAsset hdecFee hdecSlots
    hdecNulls hblock hnum hasset hfee hcAsset hcFee hcBlock hcNum hzAsset hzFee hzBlock hzNum
    hexits hnulls hshape hcount htot hdummyAmt
  exact ⟨hR, RPublicBatch_totalExitSlots hR, hinner⟩

end Plonky2Bridge
