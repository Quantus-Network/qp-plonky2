/-
  The composition bridge (PLAN.md §6): instantiate the spec's random oracle with the
  concrete finite-field Poseidon2 sponge, and pin down the `.val` carrier seam.

  THE PAYOFF OF THE COLLISION-RESISTANCE REFACTOR.
  ------------------------------------------------
  Until `qp-zk-circuits/formal` dropped its baked-in `injective` field (the "option 2"
  refactor), `WormholeSpec.RandomOracle` was *uninhabited* over a finite field — an
  injective `H : List Felt → Digest` cannot exist when `Digest` is finite (pigeonhole),
  so this instance could not be written and every RO theorem was vacuous. Now the oracle
  is just `H`, and `Plonky2Spec.Sponge`'s real `hash_no_pad` is a perfectly good `H`.
  `spongeRO` below is that instance: the *literal* `WormholeSpec.RandomOracle`, realized
  by the Step-3b/3c verified sponge. This is the first object to actually join the two
  packages.

  THE `.val` SEAM (the interface between `Felt = ℕ` and `ZMod p`).
  ---------------------------------------------------------------
  The spec hashes over `Felt = ℕ`; the sponge computes over `ZMod p`. `spongeH` bridges:

      inputs:   `List ℕ`  ──(↑· : ℕ → ZMod p)──▶  `List (ZMod p)`   (NON-injective)
      outputs:  squeezed `ZMod p` lanes  ──ZMod.val──▶  `ℕ`          (injective)

  The output side is clean (`ZMod.val` is injective). The input side is *not*: the cast
  `ℕ → ZMod p` identifies `n` with `n + p`. The honest consequence — made explicit here —
  is that the realized oracle is **not** globally collision-resistant
  (`spongeRO_not_collisionResistant`: `[0]` and `[p]` collide). Collision resistance is
  meaningful only on **canonical** (`< p`) preimages, where the cast is injective
  (`castList_inj_on_canonical`) and a realized-oracle collision is exactly a field-level
  Poseidon2 collision (`spongeH_canonical_collision_is_field_collision`, and the converse
  `field_collision_gives_spongeH_collision`). That is the precise content the spec's
  abstract `CollisionResistant` hypothesis carries once discharged against the real hash,
  and it matches `WormholeSpec.Encoding`'s `{0, p}` non-canonical collision finding.

  This module imports BOTH packages and is deliberately kept out of `defaultTargets`, so
  the hermetic `Plonky2Spec` build (and its `wormholeSpec`-free CI job) is unaffected.

  TRUST BOUNDARY WITH `qp-zk-circuits/formal`.
  ------------------------------------------------
  The capstone (`private_batch_end_to_end`) composes *this* package's sponge/wrapper `.val`
  bridge with definitions and lemmas from the pinned `wormholeSpec` dependency
  (`RPrivateBatch`, `private_batch_bridge`, `RPrivateBatch_settlement_le_input`,
  `RPrivateBatch_settles_distinct_spends`, …). Those objects are stated and proved in
  qp-zk-circuits/formal at the commit pinned in `formal/lakefile.toml` — this package does
  not restate or re-verify them. The trusted base of the whole stack, proof-system
  soundness on the exported recursion tree, lives in `Plonky2Bridge/Trusted.lean`
  (`poseidon_transcript_oracle`, `fri_proximity_gap`, `algebraic_sampling`, and the
  obligations and `public_input_binding` under `verifier_algebra`, composed as
  `proof_sound`). What
  *is* here: `spongeRO`, the `.val` seam, and the gadget-level bridges (nullifier selection,
  uniqueness loop, fee comparator, public-batch forwarding masks) into
  `RPrivateBatch (spongeRO perm) …`.
-/
import Mathlib.Data.ZMod.Basic
import WormholeSpec
import Plonky2Spec.Sponge
import Plonky2Spec.Wrapper
import Plonky2Spec.FeeCheck

namespace Plonky2Bridge

open Plonky2Spec.Poseidon2 (St)
open Plonky2Spec.Sponge (spongeHash)
open WormholeSpec (Digest RandomOracle)

variable {p : ℕ}

/-! ### The realized oracle -/

/-- Embed a felt preimage into the native field (the input side of the seam). -/
def emb (l : List ℕ) : List (ZMod p) := l.map (fun a => (a : ZMod p))

@[simp] theorem emb_nil : emb (p := p) [] = [] := rfl

@[simp] theorem emb_cons (a : ℕ) (l : List ℕ) :
    emb (p := p) (a :: l) = (a : ZMod p) :: emb l := rfl

/-- Realize the spec's `H : List Felt → Digest` with the field sponge: cast the felt
    preimage into `ZMod p`, run `spongeHash`, read the 4 lanes back via `ZMod.val`. -/
def spongeH (perm : St p → St p) (l : List ℕ) : Digest :=
  let out := spongeHash perm (emb l)
  ⟨(out 0).val, (out 1).val, (out 2).val, (out 3).val⟩

/-- **The payoff.** The spec's random oracle, instantiated by the concrete finite-field
    Poseidon2 sponge — impossible under the old injective-`RandomOracle` (uninhabited over
    a finite field). Generic in the permutation; instantiate `perm := permState …` at the
    Goldilocks round constants for the real `Poseidon2Hash::hash_no_pad`. -/
def spongeRO (perm : St p → St p) : RandomOracle := { H := spongeH perm }

@[simp] theorem spongeRO_H (perm : St p → St p) (l : List ℕ) :
    (spongeRO perm).H l = spongeH perm l := rfl

/-- The realized oracle's dummy nullifier is *definitionally* the double sponge `H(H u)`,
    matching `Plonky2Spec.Sponge.dummyNull` and the Rust `hash_dummy_nullifier_pre_image`. -/
theorem spongeRO_dummyNull (perm : St p → St p) (u : List ℕ) :
    (spongeRO perm).dummyNull u = spongeH perm ((spongeH perm u).toList) := rfl

/-! ### The seam: the input cast is non-injective, so global CR fails -/

/-- The realized oracle is **not** globally collision-resistant: `[0]` and `[p]` are a
    collision, because `(↑p : ZMod p) = 0`. So `CollisionResistant` can only be asserted
    on canonical preimages (next section). This is the spec-side `{0, p}` collision made
    concrete on the real hash. -/
theorem spongeRO_not_collisionResistant [NeZero p] (perm : St p → St p) :
    ¬ (spongeRO perm).CollisionResistant := by
  intro cr
  have hcast : emb (p := p) [0] = emb (p := p) [p] := by
    simp [emb_cons, emb_nil]
  have hH : (spongeRO perm).H [0] = (spongeRO perm).H [p] := by
    show spongeH perm [0] = spongeH perm [p]
    unfold spongeH
    rw [hcast]
  have heq : ([0] : List ℕ) = [p] := cr [0] [p] hH
  rw [List.cons.injEq] at heq
  exact NeZero.ne p heq.1.symm

/-! ### The seam: on canonical inputs the cast is injective ⇒ field collisions -/

/-- Canonical felts (`< p`): exactly where the `ℕ → ZMod p` cast is injective. -/
def Canonical (v : ℕ) : Prop := v < p

/-- The cast is injective on canonical felts (`< p`). -/
theorem cast_inj_on_canonical {a b : ℕ} (ha : a < p) (hb : b < p)
    (h : (a : ZMod p) = (b : ZMod p)) : a = b := by
  have hv := congrArg ZMod.val h
  rwa [ZMod.val_natCast, ZMod.val_natCast, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at hv

/-- Lifting `cast_inj_on_canonical` to lists: canonical preimages with equal field
    embeddings are equal. -/
theorem castList_inj_on_canonical :
    ∀ {x y : List ℕ}, (∀ v ∈ x, v < p) → (∀ v ∈ y, v < p) →
      emb (p := p) x = emb (p := p) y → x = y
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, _, h => by simp [emb_nil, emb_cons] at h
  | _ :: _, [], _, _, h => by simp [emb_nil, emb_cons] at h
  | a :: x, b :: y, hx, hy, h => by
      rw [emb_cons, emb_cons, List.cons.injEq] at h
      have ha := hx a (by simp)
      have hb := hy b (by simp)
      have hrec := castList_inj_on_canonical (x := x) (y := y)
        (fun v hv => hx v (List.mem_cons_of_mem a hv))
        (fun v hv => hy v (List.mem_cons_of_mem b hv)) h.2
      rw [cast_inj_on_canonical ha hb h.1, hrec]

/-- **The seam bridge.** Restricted to canonical preimages, a collision of the realized
    oracle is exactly a Poseidon2 collision over the field: the field embeddings are
    distinct (the cast is injective on canonical inputs) yet the sponge maps them to the
    same state. So `spongeRO`-collision-resistance *on canonical felts* is precisely
    field-level Poseidon2 collision resistance. -/
theorem spongeH_canonical_collision_is_field_collision [NeZero p] (perm : St p → St p)
    {x y : List ℕ} (hx : ∀ v ∈ x, v < p) (hy : ∀ v ∈ y, v < p)
    (hne : x ≠ y) (hcol : spongeH perm x = spongeH perm y) :
    emb (p := p) x ≠ emb (p := p) y
      ∧ spongeHash perm (emb x) = spongeHash perm (emb y) := by
  refine ⟨fun hembeq => hne (castList_inj_on_canonical hx hy hembeq), ?_⟩
  have hd := hcol
  simp only [spongeH, Digest.mk.injEq] at hd
  funext i
  fin_cases i
  · exact ZMod.val_injective p hd.1
  · exact ZMod.val_injective p hd.2.1
  · exact ZMod.val_injective p hd.2.2.1
  · exact ZMod.val_injective p hd.2.2.2

/-- The converse direction of the seam: a field-level sponge collision yields a
    realized-oracle collision (`ZMod.val` carries it back). With the forward bridge above,
    `spongeH` collisions on canonical inputs and field sponge collisions are the same
    thing. -/
theorem field_collision_gives_spongeH_collision (perm : St p → St p) {x y : List ℕ}
    (h : spongeHash perm (emb x) = spongeHash perm (emb y)) :
    spongeH perm x = spongeH perm y := by
  simp only [spongeH, h]

/-! ## The wrapper-logic `.val` seam (`Plonky2Spec` gadgets ⟶ `WormholeSpec.RPrivateBatch`)

  `Plonky2Spec.Wrapper` / `FeeCheck` prove each private-batch wrapper
  *gadget* (`select` / `and` / `or` / `is_equal` / the first-real prefix scan / the
  three fee range checks) computes the right thing over
  `ZMod p`, while `WormholeSpec.AggregationBridge` proves `PrivateBatchCircuit ⟹
  RPrivateBatch` over `Felt = ℕ`. This section ties the two across the `ZMod.val ↔ Felt`
  boundary: a field gadget output, read back through `valDigest` / `ZMod.val`, equals the
  spec building block, with the dummy-nullifier digest realized by the verified sponge
  `spongeRO`. Composed, the nullifier path (selection + Poseidon), the uniqueness loop,
  and the fee comparator are discharged end to end, yielding a genuine
  `RPrivateBatch (spongeRO perm) …`.

  What stays abstract is only the public-input *decode* — which field wire carries which
  spec value (`hd`/`hdnull`/`hreal`/`hnull`/`hslots`/… below). That is the wiring/copy-
  constraint model (PLAN §9 gap (a)); here it is the explicit hypothesis boundary. -/

open Plonky2Spec (IsBool bselect band bnot nullifier_replacement match_contribution scanStep
  firstRealVal scanFirst_correct Digest4 FeeCheck feeCheck_sound)
open WormholeSpec (LeafPublic PrivateBatchOutput isDummyPrivateBatch buildNullifiers
  RPrivateBatch PrivateBatchCircuit private_batch_bridge
  metadataConsistent referenceFromFirstReal emittedNullifiersDistinct privateBatchFeeOk
  maskedInputTotal realLeaves realNullifiers rawInputTotal
  outputExitTotal RPrivateBatch_settlement_le_input RPrivateBatch_settles_distinct_spends
  LeafWitness Rleaf ExitSlot isDummyInner inRange
  forwardedSlots forwardedNullifiers)

variable [Fact p.Prime]

/-- Read four field lanes back as a spec `Digest` via `ZMod.val` (the output side of the
    seam — `ZMod.val` is injective, so this direction loses nothing). -/
def valDigest (f : Digest4 p) : Digest :=
  ⟨(f 0).val, (f 1).val, (f 2).val, (f 3).val⟩

theorem valDigest_injective : Function.Injective (valDigest (p := p)) := by
  intro f g h
  simp only [valDigest, Digest.mk.injEq] at h
  funext i
  fin_cases i
  · exact ZMod.val_injective p h.1
  · exact ZMod.val_injective p h.2.1
  · exact ZMod.val_injective p h.2.2.1
  · exact ZMod.val_injective p h.2.2.2

/-- A boolean digest-select read through `.val`: the lanewise lift of
    `Wrapper.nullifier_replacement`. Picks the `dnull` digest when the flag is set, else
    `real`. -/
theorem valDigest_bselect {is_dummy : ZMod p} {dnull real : Digest4 p}
    (hb : IsBool is_dummy) :
    valDigest (fun i => bselect is_dummy (dnull i) (real i))
      = if is_dummy = 1 then valDigest dnull else valDigest real := by
  by_cases h1 : is_dummy = 1
  · have hfun : (fun i => bselect is_dummy (dnull i) (real i)) = dnull := by
      funext i; rw [nullifier_replacement hb]; simp [h1]
    rw [hfun, if_pos h1]
  · have hfun : (fun i => bselect is_dummy (dnull i) (real i)) = real := by
      funext i; rw [nullifier_replacement hb]; simp [h1]
    rw [hfun, if_neg h1]

/-- The zeroing mask `select(is_dummy, 0, x)` on a digest, read through `.val`: the
    ingress mask (`maskedChildPairs`) and the public-batch forwarding zero
    (`forwardedSlots` / `forwardedNullifiers`). -/
theorem valDigest_mask {is_dummy : ZMod p} {x : Digest4 p} (hb : IsBool is_dummy) :
    valDigest (fun i => bselect is_dummy 0 (x i))
      = if is_dummy = 1 then Digest.zero else valDigest x := by
  rw [valDigest_bselect (dnull := fun _ => 0) hb]
  by_cases h1 : is_dummy = 1
  · rw [if_pos h1, if_pos h1]; simp [valDigest, Digest.zero]
  · rw [if_neg h1, if_neg h1]

/-- The zeroing mask on a scalar, read through `.val`. -/
theorem val_mask {is_dummy x : ZMod p} (hb : IsBool is_dummy) :
    (bselect is_dummy 0 x).val = if is_dummy = 1 then 0 else x.val := by
  rw [Plonky2Spec.ingress_mask hb]
  by_cases h1 : is_dummy = 1 <;> simp [h1]

/-! ### Nullifier slots: selection and Poseidon -/

/-- **The per-slot nullifier bridge.** A field nullifier slot — `select(is_dummy, dnull, real)`
    lanewise — read through `.val` equals the spec's per-slot body of `buildNullifiers`, with
    the dummy digest realized by the verified sponge oracle `spongeRO`. The hypotheses are the
    decode/gadget facts: `is_dummy` is boolean and decodes the private-batch dummy flag (`hd`),
    the `dnull` lanes are the sponge double-hash of the witnessed preimage (`hdnull`, the T3
    "gadget computes `H(H u)`" result — discharged by `spongeRO_dummyNull`), and the `real`
    lanes are the child's nullifier. -/
theorem nullifier_slot_bridge (perm : St p → St p) {is_dummy : ZMod p}
    {dnull real : Digest4 p} {pub : LeafPublic} {u : List ℕ}
    (hb : IsBool is_dummy)
    (hd : is_dummy = 1 ↔ isDummyPrivateBatch pub)
    (hdnull : valDigest dnull = (spongeRO perm).dummyNull u)
    (hreal : valDigest real = pub.nullifier) :
    valDigest (fun i => bselect is_dummy (dnull i) (real i))
      = if isDummyPrivateBatch pub then (spongeRO perm).dummyNull u else pub.nullifier := by
  rw [valDigest_bselect hb]
  by_cases h1 : is_dummy = 1
  · rw [if_pos h1, if_pos (hd.mp h1), hdnull]
  · rw [if_neg h1, if_neg (fun hh => h1 (hd.mpr hh)), hreal]

/-- Field witness for one nullifier slot, as the circuit lays it out: the boolean dummy
    flag, the dummy-nullifier lanes, and the real-nullifier lanes. -/
structure NullSlot (p : ℕ) where
  isDummy : ZMod p
  dnull : Digest4 p
  real : Digest4 p

/-- The selected nullifier of one slot (`select(is_dummy, dnull, real)` lanewise) — the
    field digest registered in the slot's position of the output nullifier region. -/
def NullSlot.sel (s : NullSlot p) : Digest4 p :=
  fun i => bselect s.isDummy (s.dnull i) (s.real i)

/-- The selected nullifier read back as a spec `Digest`. -/
def NullSlot.out (s : NullSlot p) : Digest := valDigest s.sel

/-- One aligned witness row: the field slot, the decoded child public inputs, and the
    dummy-nullifier preimage. -/
abbrev SlotRow (p : ℕ) := NullSlot p × LeafPublic × List WormholeSpec.Felt

omit [Fact p.Prime] in
/-- `buildNullifiers` over leaves/preimages drawn from the same aligned witness list reduces
    to a pointwise `map` of its per-slot body. -/
theorem buildNullifiers_map (ro : RandomOracle) (rows : List (SlotRow p)) :
    buildNullifiers ro (rows.map (fun t => t.2.1)) (rows.map (fun t => t.2.2))
      = rows.map (fun t =>
          if isDummyPrivateBatch t.2.1 then ro.dummyNull t.2.2 else t.2.1.nullifier) := by
  induction rows with
  | nil => rfl
  | cons t ts ih =>
      obtain ⟨s, pub, u⟩ := t
      simp only [List.map_cons, buildNullifiers]
      rw [ih]

/-- **List-level nullifier bridge.** Read through `.val`, the field selections of an aligned
    witness list are exactly `buildNullifiers (spongeRO perm) leaves us` (the output
    nullifier region `RPrivateBatch` relates slot by slot through `nullifiersReplaced`),
    justified slotwise by `nullifier_slot_bridge`. This discharges
    `PrivateBatchCircuit.nulls`. -/
theorem nullifiers_val_bridge (perm : St p → St p) (rows : List (SlotRow p))
    (hb : ∀ t ∈ rows, IsBool t.1.isDummy)
    (hd : ∀ t ∈ rows, t.1.isDummy = 1 ↔ isDummyPrivateBatch t.2.1)
    (hdnull : ∀ t ∈ rows, valDigest t.1.dnull = (spongeRO perm).dummyNull t.2.2)
    (hreal : ∀ t ∈ rows, valDigest t.1.real = t.2.1.nullifier) :
    (rows.map (fun t => t.1.sel)).map valDigest
      = buildNullifiers (spongeRO perm) (rows.map (fun t => t.2.1))
          (rows.map (fun t => t.2.2)) := by
  rw [buildNullifiers_map, List.map_map]
  apply List.map_congr_left
  intro t ht
  exact nullifier_slot_bridge perm (hb t ht) (hd t ht) (hdnull t ht) (hreal t ht)

/-! ### Emitted-nullifier uniqueness across `.val` -/

/-- **Uniqueness bridge.** The pairwise `bytes_digest_eq(emitted_i, emitted_j) = 0`
    constraints over all `i < j` (with each `digest_eq` flag correct, `bytesDigestEq_spec`)
    give the spec's `emittedNullifiersDistinct` (`out.nullifiers.Nodup`), since `valDigest`
    is injective. -/
theorem uniqueness_val_bridge (rows : List (SlotRow p)) {out : PrivateBatchOutput}
    (hnull : out.nullifiers = (rows.map (fun t => t.1.sel)).map valDigest)
    (hcol : ∀ (i j : ℕ) (hi : i < rows.length) (hj : j < rows.length), i < j →
      ∃ eq : ZMod p, (eq = 1 ↔ rows[i].1.sel = rows[j].1.sel) ∧ eq = 0) :
    emittedNullifiersDistinct out := by
  unfold emittedNullifiersDistinct List.Nodup
  rw [hnull, List.pairwise_iff_getElem]
  intro i j hi hj hij heqnull
  have hi' : i < rows.length := by simpa using hi
  have hj' : j < rows.length := by simpa using hj
  simp only [List.getElem_map] at heqnull
  obtain ⟨eq, heq, hcon⟩ := hcol i j hi' hj' hij
  have h1 : eq = 1 := heq.mpr (valDigest_injective heqnull)
  rw [hcon] at h1
  exact zero_ne_one h1

/-! ### The fee comparator across `.val` -/

/-- **Fee bridge.** The three fee range checks (`FeeCheck`), with the accumulator wires
    decoding to the dummy-masked input total and the exit-slot total and the fee wire to
    the output's fee, enforce `privateBatchFeeOk`. The `FeeCheck.Assumptions` are
    discharged from the spec's own bounds: the children's 32-bit input range checks, the
    slots' 32-bit amount range checks, the `≤ 64` leaf and slot caps, and the two-sided
    `2^52` bounds — which is where the Goldilocks modulus (`goldilocks ≤ p`) enters. -/
theorem fee_val_bridge (hpg : WormholeSpec.goldilocks ≤ p)
    {leaves : List LeafPublic} {out : PrivateBatchOutput} {fee totalIn totalOut : ZMod p}
    (hlen : leaves.length ≤ 64)
    (h32 : ∀ q ∈ leaves, inRange 32 q.inputAmount)
    (hslots : ∀ s ∈ out.exitSlots, inRange 32 s.amount)
    (hslotsLen : out.exitSlots.length ≤ 64)
    (hfee : fee.val = out.volumeFeeBps)
    (hin : totalIn.val = maskedInputTotal leaves)
    (hout : totalOut.val = outputExitTotal out)
    (h : FeeCheck fee totalIn totalOut) : privateBatchFeeOk leaves out := by
  have hp : 2 ^ 53 ≤ p := le_trans (by decide) hpg
  have ha : FeeCheck.Assumptions fee totalIn totalOut :=
    { rhsBound := by
        rw [hin, hfee]
        have := WormholeSpec.privateBatchFeeRhs_lt_two_pow_52 (out := out) hlen h32
        unfold WormholeSpec.feeDenominator at this
        exact this
      lhsBound := by
        rw [hout]
        have := WormholeSpec.privateBatchFeeLhs_add_two_pow_52_lt_modulus hslotsLen hslots
        unfold WormholeSpec.feeDenominator at this
        exact Nat.lt_of_lt_of_le this hpg }
  obtain ⟨h1, h2⟩ := feeCheck_sound hp ha h
  unfold privateBatchFeeOk WormholeSpec.feeDenominator
  rw [← hfee, ← hin, ← hout]
  exact ⟨h1, h2⟩

/-! ### Supporting `.val` lift for the reference scan -/

/-- The first-real prefix scan read through `.val`: `Wrapper.scanFirst_correct` over the seam.
    The scanned reference value equals the first real slot's value (the basis of
    `referenceFromFirstReal`, applied per block-hash limb and to the block number). -/
theorem scan_val (xs : List (ZMod p × ZMod p)) (init : ZMod p)
    (hb : ∀ rv ∈ xs, IsBool rv.1) :
    ((List.foldl scanStep (0, init) xs).2).val = (firstRealVal init xs).val :=
  congrArg ZMod.val (scanFirst_correct xs init hb)

/-! ## Wrapper-logic `.val` composition and end-to-end soundness (private batch) -/

/-- **Wrapper-logic `.val` composition (private batch).** Given the field witnesses for the
    nullifier slots (the nullifier + Poseidon path closed end to end), the pairwise uniqueness
    constraints, the fee comparator with its accumulator decodes and the exit slots' range
    checks, plus the remaining wrapper outputs as their `.val`-decoded spec values, the
    private-batch circuit satisfies `RPrivateBatch` for the verified-sponge oracle. The
    metadata / first-real-reference / slot-count equalities are the explicit decode
    hypotheses; their *gadget logic* is `Wrapper.{scanFirst_correct, real_block_matches,
    ingress_mask}` (lifted by `scan_val` / `valDigest_mask`), and wiring them out of the field
    witness is the decode model (PLAN §9 gap (a)). -/
theorem private_batch_val (perm : St p → St p) (hpg : WormholeSpec.goldilocks ≤ p)
    (rows : List (SlotRow p)) {out : PrivateBatchOutput}
    {fee totalIn totalOut : ZMod p}
    -- nullifier slots
    (hb : ∀ t ∈ rows, IsBool t.1.isDummy)
    (hd : ∀ t ∈ rows, t.1.isDummy = 1 ↔ isDummyPrivateBatch t.2.1)
    (hdnull : ∀ t ∈ rows, valDigest t.1.dnull = (spongeRO perm).dummyNull t.2.2)
    (hreal : ∀ t ∈ rows, valDigest t.1.real = t.2.1.nullifier)
    (hnull : out.nullifiers = (rows.map (fun t => t.1.sel)).map valDigest)
    -- uniqueness loop
    (hcol : ∀ (i j : ℕ) (hi : i < rows.length) (hj : j < rows.length), i < j →
      ∃ eq : ZMod p, (eq = 1 ↔ rows[i].1.sel = rows[j].1.sel) ∧ eq = 0)
    -- fee comparator and exit slots
    (hlen : rows.length ≤ 64)
    (h32 : ∀ q ∈ rows.map (fun t => t.2.1), inRange 32 q.inputAmount)
    (hslots : ∀ s ∈ out.exitSlots, inRange 32 s.amount)
    (hslotsLen : out.exitSlots.length ≤ 64)
    (hfee : fee.val = out.volumeFeeBps)
    (hin : totalIn.val = maskedInputTotal (rows.map (fun t => t.2.1)))
    (hout : totalOut.val = outputExitTotal out)
    (hfc : FeeCheck fee totalIn totalOut)
    -- remaining decoded wrapper outputs
    (hmeta : metadataConsistent (rows.map (fun t => t.2.1)) out)
    (href : referenceFromFirstReal (rows.map (fun t => t.2.1)) out)
    (hnum : out.numExitSlots = out.exitSlots.length) :
    RPrivateBatch (spongeRO perm) (rows.map (fun t => t.2.1)) (rows.map (fun t => t.2.2)) out :=
  private_batch_bridge
    { uslen := by simp [List.length_map]
      nulls := by rw [hnull]; exact nullifiers_val_bridge perm rows hb hd hdnull hreal
      slotsInRange := hslots
      feeOk := fee_val_bridge hpg (by simpa using hlen) h32 hslots hslotsLen hfee hin hout hfc
      metaOk := hmeta
      ref := href
      nullsDistinct := uniqueness_val_bridge rows hnull hcol
      numSlots := hnum }

/-! ## End-to-end private-batch soundness over the verified sponge (the trust stack, assembled)

  The capstone: for the *concrete* random oracle `spongeRO perm` (the Step-3b/3c verified
  Poseidon2 sponge), a satisfied private-batch aggregation circuit each of whose children
  satisfies the leaf relation

    (i)   satisfies the private-batch relation `RPrivateBatch` — rung (2)→(3), via
          `private_batch_val`, built on the exporter-verified gadget semantics;
    (ii)  settles no more than its real children burned
          (`RPrivateBatch_settlement_le_input`) — rung (4);
    (iii) settles only pairwise-distinct spends (`RPrivateBatch_settles_distinct_spends`) —
          the anti-replay property the uniqueness loop exists for;
    (iv)  re-attests every child's leaf relation `Rleaf`.

  The children's 32-bit input ranges that the fee comparator's no-wrap bounds rest on are
  not assumed: they are read off each child's `Rleaf` (its `collect_32_bit_targets` range
  checks). The exit amounts and the fee rate are batch witnesses; their bounds are the
  wrapper's own range checks (`hslots`, `FeeCheck.feeRange`), not anything upstream. The
  children's `Rleaf` itself is the hypothesis `hleaf`; on the exported wiring it is
  discharged from the accepted leaf proofs by `LeafCircuit.accepted_sound` through
  `Plonky2Bridge.proof_sound` (`Wrapper{2,4}.end_to_end_wired`).

  Two things sit *outside* the Lean hypotheses, by design:
  * **Fidelity to the Rust** — that `spongeRO`/the wrapper gadgets *are* the deployed circuit —
    is carried by the constraint exporter + differential tests, not re-proved here.
  * The public-input **decode** (`hd`/`hdnull`/`hreal`/`hnull`/`hmeta`/`href`/the
    fee accumulator decodes) is the wiring/copy-constraint model (PLAN §9 gap (a)).
  This theorem is standard-axioms-only. -/
theorem Rleaf_ranges {ro : RandomOracle} {q : LeafPublic} {w : LeafWitness}
    (h : Rleaf ro q w) : inRange 32 q.inputAmount :=
  h.1

theorem private_batch_end_to_end (perm : St p → St p) (hpg : WormholeSpec.goldilocks ≤ p)
    (rows : List (SlotRow p)) {out : PrivateBatchOutput}
    {fee totalIn totalOut : ZMod p}
    (hb : ∀ t ∈ rows, IsBool t.1.isDummy)
    (hd : ∀ t ∈ rows, t.1.isDummy = 1 ↔ isDummyPrivateBatch t.2.1)
    (hdnull : ∀ t ∈ rows, valDigest t.1.dnull = (spongeRO perm).dummyNull t.2.2)
    (hreal : ∀ t ∈ rows, valDigest t.1.real = t.2.1.nullifier)
    (hnull : out.nullifiers = (rows.map (fun t => t.1.sel)).map valDigest)
    (hcol : ∀ (i j : ℕ) (hi : i < rows.length) (hj : j < rows.length), i < j →
      ∃ eq : ZMod p, (eq = 1 ↔ rows[i].1.sel = rows[j].1.sel) ∧ eq = 0)
    (hlen : rows.length ≤ 64)
    (hslots : ∀ s ∈ out.exitSlots, inRange 32 s.amount)
    (hslotsLen : out.exitSlots.length ≤ 64)
    (hfee : fee.val = out.volumeFeeBps)
    (hin : totalIn.val = maskedInputTotal (rows.map (fun t => t.2.1)))
    (hout : totalOut.val = outputExitTotal out)
    (hfc : FeeCheck fee totalIn totalOut)
    (hmeta : metadataConsistent (rows.map (fun t => t.2.1)) out)
    (href : referenceFromFirstReal (rows.map (fun t => t.2.1)) out)
    (hnum : out.numExitSlots = out.exitSlots.length)
    (hleaf : ∀ pub ∈ rows.map (fun t => t.2.1), ∃ w : LeafWitness, Rleaf (spongeRO perm) pub w) :
    RPrivateBatch (spongeRO perm) (rows.map (fun t => t.2.1)) (rows.map (fun t => t.2.2)) out
      ∧ outputExitTotal out ≤ maskedInputTotal (rows.map (fun t => t.2.1))
      ∧ (outputExitTotal out ≤ rawInputTotal (realLeaves (rows.map (fun t => t.2.1)))
          ∧ (realNullifiers (rows.map (fun t => t.2.1))).Nodup)
      ∧ ∀ pub ∈ rows.map (fun t => t.2.1), ∃ w : LeafWitness, Rleaf (spongeRO perm) pub w := by
  have h32 : ∀ q ∈ rows.map (fun t => t.2.1), inRange 32 q.inputAmount := by
    intro q hq
    obtain ⟨w, hw⟩ := hleaf q hq
    exact Rleaf_ranges hw
  have hR := private_batch_val perm hpg rows hb hd hdnull hreal hnull hcol hlen h32 hslots
    hslotsLen hfee hin hout hfc hmeta href hnum
  exact ⟨hR, RPrivateBatch_settlement_le_input hR, RPrivateBatch_settles_distinct_spends hR, hleaf⟩

/-! ## Public-batch forwarding across `.val`

  The public-batch wrapper forwards each inner's exit-slot destination accounts and
  nullifiers through `mul(not(is_dummy_i), ·)`, and forwards exit-slot amounts verbatim
  (every valid dummy inner has zero exit amounts via `RPrivateBatch`). Read through `.val`,
  that is `forwardedSlots` / `forwardedNullifiers` — a `map` of the per-element mask, with
  the flag decoding `isDummyInner`. -/

/-- The zeroing multiplication mask `bnot d * x_i` on a digest, read through `.val`. -/
theorem valDigest_mul_mask {is_dummy : ZMod p} {x : Digest4 p} (hb : IsBool is_dummy) :
    valDigest (fun i => bnot is_dummy * x i)
      = if is_dummy = 1 then Digest.zero else valDigest x := by
  rcases hb with h0 | h1
  · rw [h0]; simp [bnot, valDigest]
  · rw [h1]; simp [bnot, valDigest, Digest.zero]

/-- A field exit slot `[sum, exit(4)]`. -/
abbrev SlotF (p : ℕ) := ZMod p × Digest4 p

/-- Read a field slot back as a spec `ExitSlot`. -/
def valSlot (s : SlotF p) : ExitSlot := ⟨s.1.val, valDigest s.2⟩

/-- The public-batch forwarding mask on one slot: amount forwarded verbatim, destination
    account masked by `bnot d * ·`. -/
def maskSlot (d : ZMod p) (s : SlotF p) : SlotF p :=
  (s.1, fun j => bnot d * s.2 j)

theorem valSlot_maskSlot {d : ZMod p} (hb : IsBool d) {s : SlotF p}
    (hdummy : d = 1 → s.1.val = 0) :
    valSlot (maskSlot d s) = if d = 1 then ⟨0, Digest.zero⟩ else valSlot s := by
  unfold valSlot maskSlot
  rw [valDigest_mul_mask hb]
  by_cases h1 : d = 1
  · simp [h1, hdummy h1]
  · simp [h1]

/-- **Forwarded exit slots.** An inner's slot region, with destination accounts masked by
    its (correct, boolean) dummy flag and amounts forwarded verbatim, read through `.val`,
    is `forwardedSlots` whenever dummy inners carry zero exit amounts. -/
theorem forwardedSlots_val_bridge {d : ZMod p} {o : PrivateBatchOutput} (slots : List (SlotF p))
    (hb : IsBool d) (hd : d = 1 ↔ isDummyInner o)
    (hdec : slots.map valSlot = o.exitSlots)
    (hdummyAmt : isDummyInner o → ∀ e ∈ o.exitSlots, e.amount = 0) :
    (slots.map (maskSlot d)).map valSlot = forwardedSlots o := by
  unfold forwardedSlots
  rw [← hdec, List.map_map, List.map_map]
  by_cases h1 : d = 1
  · have hdo : isDummyInner o := hd.mp h1
    rw [if_pos hdo]
    apply List.map_congr_left
    intro s hs
    have hs0 : s.1.val = 0 := by
      have hm : valSlot s ∈ o.exitSlots := hdec ▸ List.mem_map_of_mem hs
      exact hdummyAmt hdo (valSlot s) hm
    simp only [Function.comp, valSlot_maskSlot hb (fun _ => hs0), if_pos h1]
  · rw [if_neg (fun hh => h1 (hd.mpr hh))]
    apply List.map_congr_left
    intro s _
    simp only [Function.comp, valSlot_maskSlot hb (fun h => absurd h h1), if_neg h1]

/-- **Forwarded nullifiers.** Same for the nullifier region. -/
theorem forwardedNullifiers_val_bridge {d : ZMod p} {o : PrivateBatchOutput}
    (nulls : List (Digest4 p)) (hb : IsBool d) (hd : d = 1 ↔ isDummyInner o)
    (hdec : nulls.map valDigest = o.nullifiers) :
    (nulls.map (fun x => fun j => bnot d * x j)).map valDigest = forwardedNullifiers o := by
  unfold forwardedNullifiers
  rw [← hdec, List.map_map, List.map_map]
  by_cases h1 : d = 1
  · rw [if_pos (hd.mp h1)]
    apply List.map_congr_left
    intro x _
    simp only [Function.comp, valDigest_mul_mask hb, if_pos h1]
  · rw [if_neg (fun hh => h1 (hd.mpr hh))]
    apply List.map_congr_left
    intro x _
    simp only [Function.comp, valDigest_mul_mask hb, if_neg h1]

end Plonky2Bridge
