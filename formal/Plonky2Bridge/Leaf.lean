/-
  The leaf circuit across the `.val` seam (PLAN.md Step 9).

  `build_leaf_constraints` (wormhole/circuit/src/circuit.rs) is, in gadget calls:
  booleanity of the sixteen `active` flags and sixteen 2-bit `pos_bits` pairs; the
  unspendable-account double hash `H(H(salt ‖ secret))` pinned to `account_id`; four
  32-bit range checks and the leaf hash; the fifteen monotonicity constraints
  `active[i-1] ∧ active[i] = active[i]`; sixteen Merkle levels, each witnessing four
  children, selecting the child at `(lo, hi)` and connecting it to `cur`, hashing the
  four children and gating the update on `active[i]`; the block-number range check;
  the shared-target `connect`s (including `header.zk_tree_root = root_hash`); the dummy
  detection and burn `is_dummy * input_amount = 0`; and the `is_not_dummy`-gated
  nullifier, block-hash and Merkle-root bindings.

  This module gives each of those pieces its `WormholeSpec` meaning: monotonic boolean
  `active` flags as a depth and `i < depth` indicators, one witnessed-children Merkle
  level as `stepUp`, the gated walk as `computeRoot` over the first `depth` levels, the
  sponge calls as `spongeRO`'s `H`, and the dummy flag as `LeafPublic.isDummy`. Digests
  are passed component-wise (`D4 x0 x1 x2 x3`), the shape the generated per-call lemmas
  have. The exporter-generated `Plonky2Bridge/Generated/Leaf.lean` instantiates these on
  the recorded wiring and assembles `Rleaf`.

  The hash lemmas are stated on the spec's concrete `wormholeSalt` / `nullifierSalt`
  (`string_to_felts("wormhole")`, `string_to_felts("~nullif~")`); the exporter checks the
  circuit bakes in the same constants.
-/
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Tauto
import Plonky2Bridge.Complete

namespace Plonky2Bridge.Leaf

open Plonky2Spec (IsBool IsEqual bselect band rangeCheck rangeCheck_sound isEqual_iff
  isEqual_isBool bselect_true bselect_false band_eq_one)
open Plonky2Spec.Poseidon2 (St)
open Plonky2Spec.Sponge (spongeHash)
open WormholeSpec (Digest LeafPublic LeafWitness MerkleLevel RandomOracle stepUp computeRoot
  goldilocks wormholeSalt nullifierSalt)

variable {p : ℕ} [Fact p.Prime]

/-! ### Field bounds -/

omit [Fact p.Prime] in
theorem two_pow_32_le (hpg : goldilocks ≤ p) : 2 ^ 32 ≤ p :=
  le_trans (by decide) hpg

omit [Fact p.Prime] in
theorem lt_of_goldilocks (hpg : goldilocks ≤ p) {n : ℕ} (hn : n < 2 ^ 32) : n < p :=
  lt_of_lt_of_le hn (two_pow_32_le hpg)

/-- A 32-bit `range_check` is the spec's `inRange 32` on the canonical value. -/
theorem inRange32 (hpg : goldilocks ≤ p) {x : ZMod p} (h : rangeCheck x 32) :
    WormholeSpec.inRange 32 x.val :=
  rangeCheck_sound (two_pow_32_le hpg) h

/-- The canonical value of a small numeral. -/
theorem val_lit (hpg : goldilocks ≤ p) (n : ℕ) [n.AtLeastTwo] (hn : n < 2 ^ 32) :
    (OfNat.ofNat n : ZMod p).val = n :=
  ZMod.val_natCast_of_lt (lt_of_goldilocks hpg hn)

theorem val_one' (hpg : goldilocks ≤ p) : (1 : ZMod p).val = 1 :=
  ZMod.val_one_eq_one_mod p ▸ Nat.mod_eq_of_lt (lt_of_goldilocks hpg (by norm_num))

/-! ### Digests -/

/-- A digest read component-wise through `.val`. -/
def D4 (x0 x1 x2 x3 : ZMod p) : Digest := ⟨x0.val, x1.val, x2.val, x3.val⟩

omit [Fact p.Prime] in
theorem D4_toList (x0 x1 x2 x3 : ZMod p) :
    (D4 x0 x1 x2 x3).toList = [x0.val, x1.val, x2.val, x3.val] := rfl

theorem D4_eq_zero_iff {x0 x1 x2 x3 : ZMod p} :
    D4 x0 x1 x2 x3 = Digest.zero ↔ x0 = 0 ∧ x1 = 0 ∧ x2 = 0 ∧ x3 = 0 := by
  simp only [D4, WormholeSpec.Digest.zero, WormholeSpec.Digest.mk.injEq, ZMod.val_eq_zero]

theorem D4_eq_iff {x0 x1 x2 x3 y0 y1 y2 y3 : ZMod p} :
    D4 x0 x1 x2 x3 = D4 y0 y1 y2 y3 ↔ x0 = y0 ∧ x1 = y1 ∧ x2 = y2 ∧ x3 = y3 := by
  simp only [D4, WormholeSpec.Digest.mk.injEq, ZMod.val_injective p |>.eq_iff]

/-- Four `select`s on a flag that is the indicator of `P`. -/
theorem D4_gate {b : ZMod p} {P : Prop} [Decidable P] (hb : b = if P then 1 else 0)
    {x0 x1 x2 x3 y0 y1 y2 y3 z0 z1 z2 z3 : ZMod p}
    (h0 : z0 = bselect b x0 y0) (h1 : z1 = bselect b x1 y1)
    (h2 : z2 = bselect b x2 y2) (h3 : z3 = bselect b x3 y3) :
    D4 z0 z1 z2 z3 = if P then D4 x0 x1 x2 x3 else D4 y0 y1 y2 y3 := by
  split_ifs with hP
  · rw [if_pos hP] at hb
    rw [h0, h1, h2, h3, bselect_true hb, bselect_true hb, bselect_true hb, bselect_true hb]
  · rw [if_neg hP] at hb
    rw [h0, h1, h2, h3, bselect_false hb, bselect_false hb, bselect_false hb, bselect_false hb]

theorem emb_map_val : ∀ l : List (ZMod p), emb (l.map ZMod.val) = l
  | [] => rfl
  | a :: l => by simp only [List.map_cons, emb_cons, ZMod.natCast_zmod_val, emb_map_val l]

/-- A recorded sponge call (the exporter's four-conjunct shape), read through `.val`, is
    the realized oracle's `H` of the inputs' canonical values. -/
theorem spongeH_of_hash (perm : St p → St p) {inputs : List (ZMod p)} {o0 o1 o2 o3 : ZMod p}
    (h : o0 = spongeHash perm inputs 0 ∧ o1 = spongeHash perm inputs 1 ∧
      o2 = spongeHash perm inputs 2 ∧ o3 = spongeHash perm inputs 3) :
    D4 o0 o1 o2 o3 = spongeH perm (inputs.map ZMod.val) := by
  obtain ⟨h0, h1, h2, h3⟩ := h
  simp only [spongeH, emb_map_val, D4, h0, h1, h2, h3]

/-! ### Monotonic active flags -/

/-- Effective Merkle depth decoded from the `active` flags: the count of `1`s. For a
    monotonic boolean list this is the length of its leading `1` prefix. -/
noncomputable def activeDepth : List (ZMod p) → ℕ
  | [] => 0
  | x :: xs => (if x = 1 then 1 else 0) + activeDepth xs

/-- Every flag is boolean and no `1` follows a `0` (`prev ∧ curr = curr`). -/
def MonotonicBools : List (ZMod p) → Prop
  | [] => True
  | [x] => IsBool x
  | x :: y :: xs => IsBool x ∧ band x y = y ∧ MonotonicBools (y :: xs)

theorem activeDepth_le : ∀ xs : List (ZMod p), activeDepth xs ≤ xs.length
  | [] => le_rfl
  | x :: xs => by
    simp only [activeDepth, List.length_cons]
    have ih := activeDepth_le xs
    split_ifs <;> omega

theorem monotonicBools_zero : ∀ {xs : List (ZMod p)},
    MonotonicBools xs → (∀ h : xs ≠ [], xs.head h = 0) →
      activeDepth xs = 0 ∧ ∀ i (hi : i < xs.length), xs[i] = 0
  | [], _, _ => ⟨rfl, fun _ hi => absurd hi (Nat.not_lt_zero _)⟩
  | [x], _, hx => by
    have h0 : x = 0 := hx (by simp)
    refine ⟨by simp [activeDepth, h0], fun i hi => ?_⟩
    have hi0 : i = 0 := by simpa using hi
    subst hi0
    exact h0
  | x :: y :: xs, ⟨_, hband, hrest⟩, hx => by
    have h0 : x = 0 := hx (by simp)
    have hy0 : y = 0 := by
      rw [h0, band, zero_mul] at hband
      exact hband.symm
    obtain ⟨hd, hall⟩ := monotonicBools_zero hrest (fun _ => hy0)
    refine ⟨?_, fun i hi => ?_⟩
    · rw [activeDepth, h0, if_neg zero_ne_one, hd]
    · cases i with
      | zero => exact h0
      | succ j => exact hall j (by simpa using hi)

theorem active_eq_indicator : ∀ {xs : List (ZMod p)}, MonotonicBools xs →
    ∀ i (hi : i < xs.length), xs[i] = if i < activeDepth xs then 1 else 0
  | [], _, _, hi => absurd hi (Nat.not_lt_zero _)
  | [x], hx, i, hi => by
    have hi0 : i = 0 := by simpa using hi
    subst hi0
    rcases hx with rfl | rfl <;> simp [activeDepth]
  | x :: y :: xs, ⟨hx, hband, hrest⟩, i, hi => by
    rcases hx with rfl | rfl
    · obtain ⟨hd, hall⟩ :=
        monotonicBools_zero (xs := 0 :: y :: xs) ⟨Or.inl rfl, hband, hrest⟩ (fun _ => rfl)
      rw [hd, if_neg (Nat.not_lt_zero _)]
      exact hall i hi
    · cases i with
      | zero => simp [activeDepth]
      | succ j =>
        have ih := active_eq_indicator hrest j (by simpa using hi)
        have hlt : (j + 1 < activeDepth (1 :: y :: xs)) ↔ (j < activeDepth (y :: xs)) := by
          simp only [activeDepth, ↓reduceIte]
          omega
        simpa [hlt] using ih

/-! ### The dummy flag and the gated bindings -/

/-- `is_dummy = and(and(e0, e1), and(e2, e3))` over the `is_equal(·, 0)` flags of the
    block-hash limbs. The flag is boolean and is `1` exactly on the dummy sentinel. -/
theorem dummy_spec {h0 h1 h2 h3 e0 e1 e2 e3 i0 i1 i2 i3 a01 a23 d : ZMod p}
    (q0 : IsEqual h0 0 e0 i0) (q1 : IsEqual h1 0 e1 i1) (q2 : IsEqual h2 0 e2 i2)
    (q3 : IsEqual h3 0 e3 i3)
    (ha01 : a01 = band e0 e1) (ha23 : a23 = band e2 e3) (hd : d = band a01 a23) :
    IsBool d ∧ (d = 1 ↔ D4 h0 h1 h2 h3 = Digest.zero) := by
  have b0 := isEqual_isBool q0
  have b1 := isEqual_isBool q1
  have b2 := isEqual_isBool q2
  have b3 := isEqual_isBool q3
  have b01 : IsBool a01 := ha01 ▸ Plonky2Spec.band_isBool b0 b1
  have b23 : IsBool a23 := ha23 ▸ Plonky2Spec.band_isBool b2 b3
  refine ⟨hd ▸ Plonky2Spec.band_isBool b01 b23, ?_⟩
  rw [hd, band_eq_one b01 b23, ha01, ha23, band_eq_one b0 b1, band_eq_one b2 b3,
    isEqual_iff q0, isEqual_iff q1, isEqual_iff q2, isEqual_iff q3, D4_eq_zero_iff]
  tauto

/-- `is_not_dummy = 1 - is_dummy` is boolean and is `1` exactly off the dummy sentinel. -/
theorem notDummy_spec {h0 h1 h2 h3 e0 e1 e2 e3 i0 i1 i2 i3 a01 a23 d nd : ZMod p}
    (q0 : IsEqual h0 0 e0 i0) (q1 : IsEqual h1 0 e1 i1) (q2 : IsEqual h2 0 e2 i2)
    (q3 : IsEqual h3 0 e3 i3)
    (ha01 : a01 = band e0 e1) (ha23 : a23 = band e2 e3) (hd : d = band a01 a23)
    (hnd : nd = 1 - d) :
    IsBool nd ∧ (nd = 1 ↔ ¬ D4 h0 h1 h2 h3 = Digest.zero) := by
  obtain ⟨hdb, hd1⟩ := dummy_spec q0 q1 q2 q3 ha01 ha23 hd
  refine ⟨?_, ?_⟩
  · rw [hnd]; exact Plonky2Spec.bnot_isBool hdb
  · rw [hnd, ← hd1]
    rcases hdb with h | h <;> rw [h] <;> norm_num

/-- The dummy burn constraint `is_dummy * input_amount = 0`: a dummy leaf's `input_amount`
    decodes to `0`. -/
theorem dummyBurn_spec {h0 h1 h2 h3 e0 e1 e2 e3 i0 i1 i2 i3 a01 a23 d x prod : ZMod p}
    (q0 : IsEqual h0 0 e0 i0) (q1 : IsEqual h1 0 e1 i1) (q2 : IsEqual h2 0 e2 i2)
    (q3 : IsEqual h3 0 e3 i3)
    (ha01 : a01 = band e0 e1) (ha23 : a23 = band e2 e3) (hd : d = band a01 a23)
    (hm : prod = d * x) (hz : prod = 0) :
    D4 h0 h1 h2 h3 = Digest.zero → x.val = 0 := by
  intro hsent
  obtain ⟨-, hd1⟩ := dummy_spec q0 q1 q2 q3 ha01 ha23 hd
  rw [hd1.mpr hsent, one_mul] at hm
  rw [ZMod.val_eq_zero]
  exact hm.symm.trans hz

/-- `(x - y) * flag` connected to zero, with the flag `1`: `x = y`. -/
theorem bind_of_gate {x y diff prod flag : ZMod p} (hd : diff = x - y) (hm : prod = diff * flag)
    (hz : prod = 0) (hf : flag = 1) : x = y := by
  rw [hf, mul_one, hd] at hm
  exact sub_eq_zero.mp (hm.symm.trans hz)

/-! ### The hash derivations -/

theorem WA_of_hashes (perm : St p → St p) (hpg : goldilocks ≤ p)
    {s0 s1 s2 s3 m0 m1 m2 m3 o0 o1 o2 o3 : ZMod p}
    (hm : m0 = spongeHash perm [1836216183, 1701605224, 1, s0, s1, s2, s3] 0 ∧
      m1 = spongeHash perm [1836216183, 1701605224, 1, s0, s1, s2, s3] 1 ∧
      m2 = spongeHash perm [1836216183, 1701605224, 1, s0, s1, s2, s3] 2 ∧
      m3 = spongeHash perm [1836216183, 1701605224, 1, s0, s1, s2, s3] 3)
    (ho : o0 = spongeHash perm [m0, m1, m2, m3] 0 ∧ o1 = spongeHash perm [m0, m1, m2, m3] 1 ∧
      o2 = spongeHash perm [m0, m1, m2, m3] 2 ∧ o3 = spongeHash perm [m0, m1, m2, m3] 3) :
    D4 o0 o1 o2 o3 = (spongeRO perm).WA (D4 s0 s1 s2 s3) := by
  have hm' := spongeH_of_hash perm hm
  simp only [List.map_cons, List.map_nil, val_lit hpg 1836216183 (by norm_num),
    val_lit hpg 1701605224 (by norm_num), val_one' hpg] at hm'
  rw [RandomOracle.WA, RandomOracle.hh, spongeRO_H, spongeRO_H, wormholeSalt, D4_toList,
    spongeH_of_hash perm ho, List.cons_append, List.cons_append, List.cons_append,
    List.nil_append, ← hm', D4_toList]
  simp only [List.map_cons, List.map_nil]

theorem Null_of_hashes (perm : St p → St p) (hpg : goldilocks ≤ p)
    {s0 s1 s2 s3 t0 t1 m0 m1 m2 m3 o0 o1 o2 o3 : ZMod p}
    (hm : m0 = spongeHash perm [1819635326, 2120640876, 1, s0, s1, s2, s3, t0, t1] 0 ∧
      m1 = spongeHash perm [1819635326, 2120640876, 1, s0, s1, s2, s3, t0, t1] 1 ∧
      m2 = spongeHash perm [1819635326, 2120640876, 1, s0, s1, s2, s3, t0, t1] 2 ∧
      m3 = spongeHash perm [1819635326, 2120640876, 1, s0, s1, s2, s3, t0, t1] 3)
    (ho : o0 = spongeHash perm [m0, m1, m2, m3] 0 ∧ o1 = spongeHash perm [m0, m1, m2, m3] 1 ∧
      o2 = spongeHash perm [m0, m1, m2, m3] 2 ∧ o3 = spongeHash perm [m0, m1, m2, m3] 3) :
    D4 o0 o1 o2 o3 = (spongeRO perm).Null (D4 s0 s1 s2 s3) [t0.val, t1.val] := by
  have hm' := spongeH_of_hash perm hm
  simp only [List.map_cons, List.map_nil, val_lit hpg 1819635326 (by norm_num),
    val_lit hpg 2120640876 (by norm_num), val_one' hpg] at hm'
  rw [RandomOracle.Null, RandomOracle.hh, spongeRO_H, spongeRO_H, nullifierSalt, D4_toList,
    spongeH_of_hash perm ho]
  simp only [List.cons_append, List.nil_append]
  rw [← hm', D4_toList]
  simp only [List.map_cons, List.map_nil]

theorem leafHash_of_hash (perm : St p → St p)
    {t0 t1 t2 t3 c0 c1 asset amt o0 o1 o2 o3 : ZMod p}
    (h : o0 = spongeHash perm [t0, t1, t2, t3, c0, c1, asset, amt] 0 ∧
      o1 = spongeHash perm [t0, t1, t2, t3, c0, c1, asset, amt] 1 ∧
      o2 = spongeHash perm [t0, t1, t2, t3, c0, c1, asset, amt] 2 ∧
      o3 = spongeHash perm [t0, t1, t2, t3, c0, c1, asset, amt] 3) :
    D4 o0 o1 o2 o3 =
      (spongeRO perm).leafHash (D4 t0 t1 t2 t3) [c0.val, c1.val] asset.val amt.val := by
  rw [RandomOracle.leafHash, spongeRO_H, D4_toList, spongeH_of_hash perm h]
  simp only [List.map_cons, List.map_nil, List.cons_append, List.nil_append]

/-- `spongeH` of a recorded call whose inputs are spelled out, for the header hash: the
    generated proof states the flattened `headerPreimage` list and closes by `rfl`. -/
theorem H_of_hash (perm : St p → St p) {inputs : List (ZMod p)} {o0 o1 o2 o3 : ZMod p}
    (h : o0 = spongeHash perm inputs 0 ∧ o1 = spongeHash perm inputs 1 ∧
      o2 = spongeHash perm inputs 2 ∧ o3 = spongeHash perm inputs 3) :
    D4 o0 o1 o2 o3 = (spongeRO perm).H (inputs.map ZMod.val) := by
  rw [spongeRO_H, spongeH_of_hash perm h]

/-! ### One Merkle level -/

theorem bselect_one (x y : ZMod p) : bselect 1 x y = x := bselect_true rfl
theorem bselect_zero (x y : ZMod p) : bselect 0 x y = y := bselect_false rfl

/-- Decode a 2-bit child index `(lo, hi)` (LSB first) into `0..3`. -/
noncomputable def posOfBits (lo hi : ZMod p) : ℕ :=
  (if lo = 1 then 1 else 0) + 2 * (if hi = 1 then 1 else 0)

/-- The `MerkleLevel` decoded from `(lo, hi)` and the four witnessed children:
    position `posOfBits lo hi` with the other three children as siblings in order. -/
noncomputable def levelOfChildren (lo hi : ZMod p) (c0 c1 c2 c3 : Digest) : MerkleLevel :=
  match posOfBits lo hi with
  | 0 => ⟨0, c1, c2, c3⟩
  | 1 => ⟨1, c0, c2, c3⟩
  | 2 => ⟨2, c0, c1, c3⟩
  | _ => ⟨3, c0, c1, c2⟩

theorem levelOfChildren_pos_lt (lo hi : ZMod p) (c0 c1 c2 c3 : Digest) :
    (levelOfChildren lo hi c0 c1 c2 c3).pos < 4 := by
  unfold levelOfChildren
  split <;> simp

/-- `ZkMerkleProofData::constraints`, one level: selecting the child at `(lo, hi)` from the
    four witnessed children and connecting it to `cur` pins `cur` into slot `posOfBits lo hi`,
    so the 16-felt hash of the four children is `stepUp`. -/
theorem stepUp_of_children (perm : St p → St p)
    {lo hi u0 u1 u2 u3 : ZMod p}
    {a0 a1 a2 a3 b0 b1 b2 b3 c0 c1 c2 c3 d0 d1 d2 d3 : ZMod p}
    {m01_0 m23_0 ch_0 m01_1 m23_1 ch_1 m01_2 m23_2 ch_2 m01_3 m23_3 ch_3 h0 h1 h2 h3 : ZMod p}
    (hlo : IsBool lo) (hhi : IsBool hi)
    (hm01_0 : m01_0 = bselect lo b0 a0) (hm23_0 : m23_0 = bselect lo d0 c0)
    (hch_0 : ch_0 = bselect hi m23_0 m01_0) (hconn_0 : ch_0 = u0)
    (hm01_1 : m01_1 = bselect lo b1 a1) (hm23_1 : m23_1 = bselect lo d1 c1)
    (hch_1 : ch_1 = bselect hi m23_1 m01_1) (hconn_1 : ch_1 = u1)
    (hm01_2 : m01_2 = bselect lo b2 a2) (hm23_2 : m23_2 = bselect lo d2 c2)
    (hch_2 : ch_2 = bselect hi m23_2 m01_2) (hconn_2 : ch_2 = u2)
    (hm01_3 : m01_3 = bselect lo b3 a3) (hm23_3 : m23_3 = bselect lo d3 c3)
    (hch_3 : ch_3 = bselect hi m23_3 m01_3) (hconn_3 : ch_3 = u3)
    (hh : h0 = spongeHash perm [a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3] 0 ∧
      h1 = spongeHash perm [a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3] 1 ∧
      h2 = spongeHash perm [a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3] 2 ∧
      h3 = spongeHash perm [a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3] 3) :
    D4 h0 h1 h2 h3 = stepUp (spongeRO perm) (D4 u0 u1 u2 u3)
      (levelOfChildren lo hi
        (D4 a0 a1 a2 a3) (D4 b0 b1 b2 b3) (D4 c0 c1 c2 c3) (D4 d0 d1 d2 d3)) := by
  rw [spongeH_of_hash perm hh]
  rcases hlo with rfl | rfl <;> rcases hhi with rfl | rfl <;>
    simp only [posOfBits, levelOfChildren, stepUp, RandomOracle.nodeHash, spongeRO_H, D4_toList,
      zero_ne_one, ↓reduceIte, mul_zero, mul_one, add_zero, zero_add] at * <;>
    simp only [bselect_one, bselect_zero] at * <;>
    subst hm01_0 hm23_0 hch_0 hm01_1 hm23_1 hch_1 hm01_2 hm23_2 hch_2 hm01_3 hm23_3 hch_3 <;>
    rw [hconn_0, hconn_1, hconn_2, hconn_3] <;>
    simp only [List.map_cons, List.map_nil, List.cons_append, List.nil_append]

/-! ### The gated walk -/

/-- The Merkle walk over all `MAX_DEPTH` levels, level `i` applied only when `i < d`. -/
def gatedWalk (ro : RandomOracle) (d : ℕ) : ℕ → Digest → List MerkleLevel → Digest
  | _, cur, [] => cur
  | i, cur, l :: ls => gatedWalk ro d (i + 1) (if i < d then stepUp ro cur l else cur) ls

theorem gatedWalk_nil (ro : RandomOracle) (d i : ℕ) (cur : Digest) :
    gatedWalk ro d i cur [] = cur := rfl

theorem gatedWalk_cons (ro : RandomOracle) (d i : ℕ) (cur : Digest) (l : MerkleLevel)
    (ls : List MerkleLevel) :
    gatedWalk ro d i cur (l :: ls) =
      gatedWalk ro d (i + 1) (if i < d then stepUp ro cur l else cur) ls := rfl

theorem gatedWalk_step (ro : RandomOracle) (d i : ℕ) {cur nxt : Digest} (l : MerkleLevel)
    (ls : List MerkleLevel) (h : nxt = if i < d then stepUp ro cur l else cur) :
    gatedWalk ro d i cur (l :: ls) = gatedWalk ro d (i + 1) nxt ls := by
  rw [gatedWalk_cons, h]

/-- The gated walk from level `i` is `computeRoot` over the next `d - i` levels. -/
theorem gatedWalk_eq (ro : RandomOracle) (d : ℕ) :
    ∀ (ls : List MerkleLevel) (i : ℕ) (cur : Digest),
      gatedWalk ro d i cur ls = computeRoot ro cur (ls.take (d - i))
  | [], _, _ => by simp [gatedWalk_nil, computeRoot]
  | l :: ls, i, cur => by
    rw [gatedWalk_cons, gatedWalk_eq ro d ls (i + 1)]
    by_cases h : i < d
    · rw [if_pos h]
      obtain ⟨k, hk⟩ : ∃ k, d - i = k + 1 := ⟨d - i - 1, by omega⟩
      rw [hk, List.take_succ_cons, show d - (i + 1) = k by omega]
      simp only [computeRoot, List.foldl_cons]
    · rw [if_neg h, show d - i = 0 by omega, show d - (i + 1) = 0 by omega, List.take_zero,
        List.take_zero]

/-- One gated level: the `active` select on top of `stepUp_of_children`. -/
theorem gatedStep (ro : RandomOracle) {d i : ℕ} {act : ZMod p} (hact : act = if i < d then 1 else 0)
    {cur nxt : Digest} {c0 c1 c2 c3 h0 h1 h2 h3 n0 n1 n2 n3 : ZMod p}
    (hcur : cur = D4 c0 c1 c2 c3) (hnxt : nxt = D4 n0 n1 n2 n3) {lvl : MerkleLevel}
    (hstep : D4 h0 h1 h2 h3 = stepUp ro cur lvl)
    (hs0 : n0 = bselect act h0 c0) (hs1 : n1 = bselect act h1 c1)
    (hs2 : n2 = bselect act h2 c2) (hs3 : n3 = bselect act h3 c3) :
    nxt = (if i < d then stepUp ro cur lvl else cur) := by
  rw [hnxt, D4_gate hact hs0 hs1 hs2 hs3, hstep, hcur]

/-- Levels beyond `depth` do not matter: `take d` of the sixteen recorded levels. -/
theorem levels_length {ls : List MerkleLevel} {d : ℕ} (hl : ls.length = 16) (hd : d ≤ 16) :
    (ls.take d).length = d := by
  rw [List.length_take, hl]; omega

theorem levels_pos {ls : List MerkleLevel} (h : ∀ lvl ∈ ls, lvl.pos < 4) (d : ℕ) :
    ∀ lvl ∈ ls.take d, lvl.pos < 4 :=
  fun lvl hm => h lvl (List.mem_of_mem_take hm)

end Plonky2Bridge.Leaf
