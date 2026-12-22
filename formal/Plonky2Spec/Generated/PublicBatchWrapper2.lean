/-
  AUTO-GENERATED — do not edit by hand.

  Produced by `qp-plonky2-constraint-exporter` (`gadget.rs`) from the `n_inner = 2` public-batch wrapper trace
  (`qp-zk-circuits/formal/traces/public_batch_wrapper_n2.json`, recorded by
  `TracingBuilder` while `build_public_batch_constraints` ran on the real builder): the
  pre-`build` constraint system and the gadget calls recorded while building it.
  Each theorem's proof is generated too, one block per recorded gadget call, from
  the ops and copy constraints the builder emitted for it.
  Regenerate with:

      cargo run -p qp-plonky2-constraint-exporter --bin export-constraints
-/
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.LinearCombination
import Plonky2Spec.WiringGadgets

namespace Plonky2Spec.Generated

open Plonky2Spec.Wiring

set_option linter.all false

variable {p : ℕ} [Fact p.Prime]

/-- `publicBatchWrapper2.copies`, items `0..32`. -/
noncomputable def publicBatchWrapper2.copies0 : List (Target × Target) := [
    (.virt 0, .virt 29),
    (.virt 30, .virt 29),
    (.virt 28, .wire 1 0),
    (.virt 28, .wire 1 1),
    (.virt 67, .wire 1 2),
    (.virt 67, .wire 0 48),
    (.virt 3, .wire 0 49),
    (.virt 67, .wire 0 50),
    (.virt 3, .wire 0 52),
    (.virt 68, .wire 0 53),
    (.virt 3, .wire 0 54),
    (.wire 0 55, .wire 1 4),
    (.virt 28, .wire 1 5),
    (.wire 1 3, .wire 1 6),
    (.wire 0 51, .virt 26),
    (.wire 1 7, .virt 26),
    (.virt 28, .wire 1 8),
    (.virt 28, .wire 1 9),
    (.virt 69, .wire 1 10),
    (.virt 69, .wire 0 56),
    (.virt 4, .wire 0 57),
    (.virt 69, .wire 0 58),
    (.virt 4, .wire 0 60),
    (.virt 70, .wire 0 61),
    (.virt 4, .wire 0 62),
    (.wire 0 63, .wire 1 12),
    (.virt 28, .wire 1 13),
    (.wire 1 11, .wire 1 14),
    (.wire 0 59, .virt 26),
    (.wire 1 15, .virt 26),
    (.virt 28, .wire 1 16),
    (.virt 28, .wire 1 17)
  ]

/-- `publicBatchWrapper2.copies`, items `32..64`. -/
noncomputable def publicBatchWrapper2.copies1 : List (Target × Target) := [
    (.virt 71, .wire 1 18),
    (.virt 71, .wire 0 64),
    (.virt 5, .wire 0 65),
    (.virt 71, .wire 0 66),
    (.virt 5, .wire 0 68),
    (.virt 72, .wire 0 69),
    (.virt 5, .wire 0 70),
    (.wire 0 71, .wire 1 20),
    (.virt 28, .wire 1 21),
    (.wire 1 19, .wire 1 22),
    (.wire 0 67, .virt 26),
    (.wire 1 23, .virt 26),
    (.virt 28, .wire 1 24),
    (.virt 28, .wire 1 25),
    (.virt 73, .wire 1 26),
    (.virt 73, .wire 0 72),
    (.virt 6, .wire 0 73),
    (.virt 73, .wire 0 74),
    (.virt 6, .wire 0 76),
    (.virt 74, .wire 0 77),
    (.virt 6, .wire 0 78),
    (.wire 0 79, .wire 1 28),
    (.virt 28, .wire 1 29),
    (.wire 1 27, .wire 1 30),
    (.wire 0 75, .virt 26),
    (.wire 1 31, .virt 26),
    (.virt 67, .wire 2 0),
    (.virt 69, .wire 2 1),
    (.virt 67, .wire 2 2),
    (.virt 71, .wire 2 4),
    (.virt 73, .wire 2 5),
    (.virt 71, .wire 2 6)
  ]

/-- `publicBatchWrapper2.copies`, items `64..96`. -/
noncomputable def publicBatchWrapper2.copies2 : List (Target × Target) := [
    (.wire 2 3, .wire 2 8),
    (.wire 2 7, .wire 2 9),
    (.wire 2 3, .wire 2 10),
    (.virt 28, .wire 1 32),
    (.virt 28, .wire 1 33),
    (.wire 2 11, .wire 1 34),
    (.virt 28, .wire 1 36),
    (.virt 28, .wire 1 37),
    (.virt 75, .wire 1 38),
    (.virt 75, .wire 2 12),
    (.virt 33, .wire 2 13),
    (.virt 75, .wire 2 14),
    (.virt 33, .wire 2 16),
    (.virt 76, .wire 2 17),
    (.virt 33, .wire 2 18),
    (.wire 2 19, .wire 1 40),
    (.virt 28, .wire 1 41),
    (.wire 1 39, .wire 1 42),
    (.wire 2 15, .virt 26),
    (.wire 1 43, .virt 26),
    (.virt 28, .wire 1 44),
    (.virt 28, .wire 1 45),
    (.virt 77, .wire 1 46),
    (.virt 77, .wire 2 20),
    (.virt 34, .wire 2 21),
    (.virt 77, .wire 2 22),
    (.virt 34, .wire 2 24),
    (.virt 78, .wire 2 25),
    (.virt 34, .wire 2 26),
    (.wire 2 27, .wire 1 48),
    (.virt 28, .wire 1 49),
    (.wire 1 47, .wire 1 50)
  ]

/-- `publicBatchWrapper2.copies`, items `96..128`. -/
noncomputable def publicBatchWrapper2.copies3 : List (Target × Target) := [
    (.wire 2 23, .virt 26),
    (.wire 1 51, .virt 26),
    (.virt 28, .wire 1 52),
    (.virt 28, .wire 1 53),
    (.virt 79, .wire 1 54),
    (.virt 79, .wire 2 28),
    (.virt 35, .wire 2 29),
    (.virt 79, .wire 2 30),
    (.virt 35, .wire 2 32),
    (.virt 80, .wire 2 33),
    (.virt 35, .wire 2 34),
    (.wire 2 35, .wire 1 56),
    (.virt 28, .wire 1 57),
    (.wire 1 55, .wire 1 58),
    (.wire 2 31, .virt 26),
    (.wire 1 59, .virt 26),
    (.virt 28, .wire 1 60),
    (.virt 28, .wire 1 61),
    (.virt 81, .wire 1 62),
    (.virt 81, .wire 2 36),
    (.virt 36, .wire 2 37),
    (.virt 81, .wire 2 38),
    (.virt 36, .wire 2 40),
    (.virt 82, .wire 2 41),
    (.virt 36, .wire 2 42),
    (.wire 2 43, .wire 1 64),
    (.virt 28, .wire 1 65),
    (.wire 1 63, .wire 1 66),
    (.wire 2 39, .virt 26),
    (.wire 1 67, .virt 26),
    (.virt 75, .wire 2 44),
    (.virt 77, .wire 2 45)
  ]

/-- `publicBatchWrapper2.copies`, items `128..160`. -/
noncomputable def publicBatchWrapper2.copies4 : List (Target × Target) := [
    (.virt 75, .wire 2 46),
    (.virt 79, .wire 2 48),
    (.virt 81, .wire 2 49),
    (.virt 79, .wire 2 50),
    (.wire 2 47, .wire 2 52),
    (.wire 2 51, .wire 2 53),
    (.wire 2 47, .wire 2 54),
    (.virt 28, .wire 1 68),
    (.virt 28, .wire 1 69),
    (.wire 2 55, .wire 1 70),
    (.virt 1, .wire 1 72),
    (.virt 28, .wire 1 73),
    (.virt 60, .wire 1 74),
    (.wire 1 35, .wire 2 56),
    (.wire 1 75, .wire 2 57),
    (.wire 1 35, .wire 2 58),
    (.wire 2 59, .virt 26),
    (.virt 2, .wire 1 76),
    (.virt 28, .wire 1 77),
    (.virt 61, .wire 1 78),
    (.wire 1 35, .wire 2 60),
    (.wire 1 79, .wire 2 61),
    (.wire 1 35, .wire 2 62),
    (.wire 2 63, .virt 26),
    (.virt 3, .wire 3 0),
    (.virt 28, .wire 3 1),
    (.virt 62, .wire 3 2),
    (.wire 1 35, .wire 2 64),
    (.wire 3 3, .wire 2 65),
    (.wire 1 35, .wire 2 66),
    (.wire 2 67, .virt 26),
    (.virt 4, .wire 3 4)
  ]

/-- `publicBatchWrapper2.copies`, items `160..192`. -/
noncomputable def publicBatchWrapper2.copies5 : List (Target × Target) := [
    (.virt 28, .wire 3 5),
    (.virt 63, .wire 3 6),
    (.wire 1 35, .wire 2 68),
    (.wire 3 7, .wire 2 69),
    (.wire 1 35, .wire 2 70),
    (.wire 2 71, .virt 26),
    (.virt 5, .wire 3 8),
    (.virt 28, .wire 3 9),
    (.virt 64, .wire 3 10),
    (.wire 1 35, .wire 2 72),
    (.wire 3 11, .wire 2 73),
    (.wire 1 35, .wire 2 74),
    (.wire 2 75, .virt 26),
    (.virt 6, .wire 3 12),
    (.virt 28, .wire 3 13),
    (.virt 65, .wire 3 14),
    (.wire 1 35, .wire 2 76),
    (.wire 3 15, .wire 2 77),
    (.wire 1 35, .wire 2 78),
    (.wire 2 79, .virt 26),
    (.virt 7, .wire 3 16),
    (.virt 28, .wire 3 17),
    (.virt 66, .wire 3 18),
    (.wire 1 35, .wire 4 0),
    (.wire 3 19, .wire 4 1),
    (.wire 1 35, .wire 4 2),
    (.wire 4 3, .virt 26),
    (.virt 31, .wire 3 20),
    (.virt 28, .wire 3 21),
    (.virt 60, .wire 3 22),
    (.wire 1 71, .wire 4 4),
    (.wire 3 23, .wire 4 5)
  ]

/-- `publicBatchWrapper2.copies`, items `192..224`. -/
noncomputable def publicBatchWrapper2.copies6 : List (Target × Target) := [
    (.wire 1 71, .wire 4 6),
    (.wire 4 7, .virt 26),
    (.virt 32, .wire 3 24),
    (.virt 28, .wire 3 25),
    (.virt 61, .wire 3 26),
    (.wire 1 71, .wire 4 8),
    (.wire 3 27, .wire 4 9),
    (.wire 1 71, .wire 4 10),
    (.wire 4 11, .virt 26),
    (.virt 33, .wire 3 28),
    (.virt 28, .wire 3 29),
    (.virt 62, .wire 3 30),
    (.wire 1 71, .wire 4 12),
    (.wire 3 31, .wire 4 13),
    (.wire 1 71, .wire 4 14),
    (.wire 4 15, .virt 26),
    (.virt 34, .wire 3 32),
    (.virt 28, .wire 3 33),
    (.virt 63, .wire 3 34),
    (.wire 1 71, .wire 4 16),
    (.wire 3 35, .wire 4 17),
    (.wire 1 71, .wire 4 18),
    (.wire 4 19, .virt 26),
    (.virt 35, .wire 3 36),
    (.virt 28, .wire 3 37),
    (.virt 64, .wire 3 38),
    (.wire 1 71, .wire 4 20),
    (.wire 3 39, .wire 4 21),
    (.wire 1 71, .wire 4 22),
    (.wire 4 23, .virt 26),
    (.virt 36, .wire 3 40),
    (.virt 28, .wire 3 41)
  ]

/-- `publicBatchWrapper2.copies`, items `224..256`. -/
noncomputable def publicBatchWrapper2.copies7 : List (Target × Target) := [
    (.virt 65, .wire 3 42),
    (.wire 1 71, .wire 4 24),
    (.wire 3 43, .wire 4 25),
    (.wire 1 71, .wire 4 26),
    (.wire 4 27, .virt 26),
    (.virt 37, .wire 3 44),
    (.virt 28, .wire 3 45),
    (.virt 66, .wire 3 46),
    (.wire 1 71, .wire 4 28),
    (.wire 3 47, .wire 4 29),
    (.wire 1 71, .wire 4 30),
    (.wire 4 31, .virt 26),
    (.wire 2 11, .wire 4 32),
    (.wire 2 55, .wire 4 33),
    (.wire 2 11, .wire 4 34),
    (.wire 4 35, .wire 4 36),
    (.virt 60, .wire 4 37),
    (.wire 4 35, .wire 4 38),
    (.wire 4 39, .virt 26),
    (.wire 4 35, .wire 4 40),
    (.virt 61, .wire 4 41),
    (.wire 4 35, .wire 4 42),
    (.wire 4 43, .virt 26),
    (.wire 4 35, .wire 4 44),
    (.virt 62, .wire 4 45),
    (.wire 4 35, .wire 4 46),
    (.wire 4 47, .virt 26),
    (.wire 4 35, .wire 4 48),
    (.virt 63, .wire 4 49),
    (.wire 4 35, .wire 4 50),
    (.wire 4 51, .virt 26),
    (.wire 4 35, .wire 4 52)
  ]

/-- `publicBatchWrapper2.copies`, items `256..288`. -/
noncomputable def publicBatchWrapper2.copies8 : List (Target × Target) := [
    (.virt 64, .wire 4 53),
    (.wire 4 35, .wire 4 54),
    (.wire 4 55, .virt 26),
    (.wire 4 35, .wire 4 56),
    (.virt 65, .wire 4 57),
    (.wire 4 35, .wire 4 58),
    (.wire 4 59, .virt 26),
    (.wire 4 35, .wire 4 60),
    (.virt 66, .wire 4 61),
    (.wire 4 35, .wire 4 62),
    (.wire 4 63, .virt 26),
    (.wire 1 35, .wire 4 64),
    (.virt 8, .wire 4 65),
    (.wire 1 35, .wire 4 66),
    (.wire 1 35, .wire 4 68),
    (.virt 9, .wire 4 69),
    (.wire 1 35, .wire 4 70),
    (.wire 1 35, .wire 4 72),
    (.virt 10, .wire 4 73),
    (.wire 1 35, .wire 4 74),
    (.wire 1 35, .wire 4 76),
    (.virt 11, .wire 4 77),
    (.wire 1 35, .wire 4 78),
    (.wire 1 35, .wire 5 0),
    (.virt 12, .wire 5 1),
    (.wire 1 35, .wire 5 2),
    (.wire 1 35, .wire 5 4),
    (.virt 13, .wire 5 5),
    (.wire 1 35, .wire 5 6),
    (.wire 1 35, .wire 5 8),
    (.virt 14, .wire 5 9),
    (.wire 1 35, .wire 5 10)
  ]

/-- `publicBatchWrapper2.copies`, items `288..320`. -/
noncomputable def publicBatchWrapper2.copies9 : List (Target × Target) := [
    (.wire 1 35, .wire 5 12),
    (.virt 15, .wire 5 13),
    (.wire 1 35, .wire 5 14),
    (.wire 1 35, .wire 5 16),
    (.virt 16, .wire 5 17),
    (.wire 1 35, .wire 5 18),
    (.wire 1 35, .wire 5 20),
    (.virt 17, .wire 5 21),
    (.wire 1 35, .wire 5 22),
    (.wire 1 71, .wire 5 24),
    (.virt 38, .wire 5 25),
    (.wire 1 71, .wire 5 26),
    (.wire 1 71, .wire 5 28),
    (.virt 39, .wire 5 29),
    (.wire 1 71, .wire 5 30),
    (.wire 1 71, .wire 5 32),
    (.virt 40, .wire 5 33),
    (.wire 1 71, .wire 5 34),
    (.wire 1 71, .wire 5 36),
    (.virt 41, .wire 5 37),
    (.wire 1 71, .wire 5 38),
    (.wire 1 71, .wire 5 40),
    (.virt 42, .wire 5 41),
    (.wire 1 71, .wire 5 42),
    (.wire 1 71, .wire 5 44),
    (.virt 43, .wire 5 45),
    (.wire 1 71, .wire 5 46),
    (.wire 1 71, .wire 5 48),
    (.virt 44, .wire 5 49),
    (.wire 1 71, .wire 5 50),
    (.wire 1 71, .wire 5 52),
    (.virt 45, .wire 5 53)
  ]

/-- `publicBatchWrapper2.copies`, items `320..352`. -/
noncomputable def publicBatchWrapper2.copies10 : List (Target × Target) := [
    (.wire 1 71, .wire 5 54),
    (.wire 1 71, .wire 5 56),
    (.virt 46, .wire 5 57),
    (.wire 1 71, .wire 5 58),
    (.wire 1 71, .wire 5 60),
    (.virt 47, .wire 5 61),
    (.wire 1 71, .wire 5 62),
    (.wire 1 35, .wire 5 64),
    (.virt 18, .wire 5 65),
    (.wire 1 35, .wire 5 66),
    (.wire 1 35, .wire 5 68),
    (.virt 19, .wire 5 69),
    (.wire 1 35, .wire 5 70),
    (.wire 1 35, .wire 5 72),
    (.virt 20, .wire 5 73),
    (.wire 1 35, .wire 5 74),
    (.wire 1 35, .wire 5 76),
    (.virt 21, .wire 5 77),
    (.wire 1 35, .wire 5 78),
    (.wire 1 35, .wire 6 0),
    (.virt 22, .wire 6 1),
    (.wire 1 35, .wire 6 2),
    (.wire 1 35, .wire 6 4),
    (.virt 23, .wire 6 5),
    (.wire 1 35, .wire 6 6),
    (.wire 1 35, .wire 6 8),
    (.virt 24, .wire 6 9),
    (.wire 1 35, .wire 6 10),
    (.wire 1 35, .wire 6 12),
    (.virt 25, .wire 6 13),
    (.wire 1 35, .wire 6 14),
    (.wire 1 71, .wire 6 16)
  ]

/-- `publicBatchWrapper2.copies`, items `352..375`. -/
noncomputable def publicBatchWrapper2.copies11 : List (Target × Target) := [
    (.virt 48, .wire 6 17),
    (.wire 1 71, .wire 6 18),
    (.wire 1 71, .wire 6 20),
    (.virt 49, .wire 6 21),
    (.wire 1 71, .wire 6 22),
    (.wire 1 71, .wire 6 24),
    (.virt 50, .wire 6 25),
    (.wire 1 71, .wire 6 26),
    (.wire 1 71, .wire 6 28),
    (.virt 51, .wire 6 29),
    (.wire 1 71, .wire 6 30),
    (.wire 1 71, .wire 6 32),
    (.virt 52, .wire 6 33),
    (.wire 1 71, .wire 6 34),
    (.wire 1 71, .wire 6 36),
    (.virt 53, .wire 6 37),
    (.wire 1 71, .wire 6 38),
    (.wire 1 71, .wire 6 40),
    (.virt 54, .wire 6 41),
    (.wire 1 71, .wire 6 42),
    (.wire 1 71, .wire 6 44),
    (.virt 55, .wire 6 45),
    (.wire 1 71, .wire 6 46)
  ]

/-- The public-batch aggregation wrapper at `n_inner = 2` over the inner private-batch shape named by its recursion gadgets, without the inner verifiers (`wormhole/aggregator/src/public_batch/circuit/circuit_logic.rs`): inner public inputs `inner_pis_0..1`, the `aggregator_address` witness, and the aggregated public inputs. -/
noncomputable def publicBatchWrapper2 (p : ℕ) : Circuit p where
  rows := [
    ⟨.arithmetic 20, [1, 0]⟩,  -- row 0
    ⟨.arithmetic 20, [1, (-1)]⟩,  -- row 1
    ⟨.arithmetic 20, [1, 0]⟩,  -- row 2
    ⟨.arithmetic 20, [1, (-1)]⟩,  -- row 3
    ⟨.arithmetic 20, [1, 0]⟩,  -- row 4
    ⟨.arithmetic 20, [1, 0]⟩,  -- row 5
    ⟨.arithmetic 20, [1, 0]⟩  -- row 6
  ]
  copies := (((publicBatchWrapper2.copies0 ++ (publicBatchWrapper2.copies1 ++ publicBatchWrapper2.copies2)) ++ (publicBatchWrapper2.copies3 ++ (publicBatchWrapper2.copies4 ++ publicBatchWrapper2.copies5))) ++ ((publicBatchWrapper2.copies6 ++ (publicBatchWrapper2.copies7 ++ publicBatchWrapper2.copies8)) ++ (publicBatchWrapper2.copies9 ++ (publicBatchWrapper2.copies10 ++ publicBatchWrapper2.copies11))))
  constants := [
    (.virt 26, 0),
    (.virt 27, 4),
    (.virt 28, 1),
    (.virt 29, 2)
  ]
  publicInputs := [
    .virt 56,
    .virt 57,
    .virt 58,
    .virt 59,
    .virt 60,
    .virt 61,
    .virt 62,
    .virt 63,
    .virt 64,
    .virt 65,
    .virt 66,
    .virt 27,
    .wire 4 67,
    .wire 4 71,
    .wire 4 75,
    .wire 4 79,
    .wire 5 3,
    .wire 5 7,
    .wire 5 11,
    .wire 5 15,
    .wire 5 19,
    .wire 5 23,
    .wire 5 27,
    .wire 5 31,
    .wire 5 35,
    .wire 5 39,
    .wire 5 43,
    .wire 5 47,
    .wire 5 51,
    .wire 5 55,
    .wire 5 59,
    .wire 5 63,
    .wire 5 67,
    .wire 5 71,
    .wire 5 75,
    .wire 5 79,
    .wire 6 3,
    .wire 6 7,
    .wire 6 11,
    .wire 6 15,
    .wire 6 19,
    .wire 6 23,
    .wire 6 27,
    .wire 6 31,
    .wire 6 35,
    .wire 6 39,
    .wire 6 43,
    .wire 6 47
  ]

/-- Named targets `inner_pis_0`. -/
def publicBatchWrapper2.inner_pis_0 : Fin 26 → Target :=
  ![.virt 0, .virt 1, .virt 2, .virt 3, .virt 4, .virt 5, .virt 6, .virt 7, .virt 8, .virt 9, .virt 10, .virt 11, .virt 12, .virt 13, .virt 14, .virt 15, .virt 16, .virt 17, .virt 18, .virt 19, .virt 20, .virt 21, .virt 22, .virt 23, .virt 24, .virt 25]

/-- Named targets `inner_pis_1`. -/
def publicBatchWrapper2.inner_pis_1 : Fin 26 → Target :=
  ![.virt 30, .virt 31, .virt 32, .virt 33, .virt 34, .virt 35, .virt 36, .virt 37, .virt 38, .virt 39, .virt 40, .virt 41, .virt 42, .virt 43, .virt 44, .virt 45, .virt 46, .virt 47, .virt 48, .virt 49, .virt 50, .virt 51, .virt 52, .virt 53, .virt 54, .virt 55]

/-- Named targets `aggregator_address`. -/
def publicBatchWrapper2.aggregator_address : Fin 4 → Target :=
  ![.virt 56, .virt 57, .virt 58, .virt 59]

/-- Named target `asset_id_ref`. -/
def publicBatchWrapper2.asset_id_ref : Target := .virt 60

/-- Named target `volume_fee_bps_ref`. -/
def publicBatchWrapper2.volume_fee_bps_ref : Target := .virt 61

/-- Named targets `block_hash_ref`. -/
def publicBatchWrapper2.block_hash_ref : Fin 4 → Target :=
  ![.virt 62, .virt 63, .virt 64, .virt 65]

/-- Named target `block_number_ref`. -/
def publicBatchWrapper2.block_number_ref : Target := .virt 66

/-- The `verify_proof` gadgets the rows above do not contain: the child circuit's trace
    name and the targets carrying its public inputs (`Recursive.children`). -/
noncomputable def publicBatchWrapper2.verifiers : List (String × List Target) :=
  [
    ("private_batch_wrapper_n2", [.virt 0, .virt 1, .virt 2, .virt 3, .virt 4, .virt 5, .virt 6, .virt 7, .virt 8, .virt 9, .virt 10, .virt 11, .virt 12, .virt 13, .virt 14, .virt 15, .virt 16, .virt 17, .virt 18, .virt 19, .virt 20, .virt 21, .virt 22, .virt 23, .virt 24, .virt 25]),
    ("private_batch_wrapper_n2", [.virt 30, .virt 31, .virt 32, .virt 33, .virt 34, .virt 35, .virt 36, .virt 37, .virt 38, .virt 39, .virt 40, .virt 41, .virt 42, .virt 43, .virt 44, .virt 45, .virt 46, .virt 47, .virt 48, .virt 49, .virt 50, .virt 51, .virt 52, .virt 53, .virt 54, .virt 55])
  ]

theorem publicBatchWrapper2_copies0 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.virt 0) = a (.virt 29) ∧ a (.virt 30) = a (.virt 29) ∧ a (.virt 28) = a (.wire 1 0) ∧ a (.virt 28) = a (.wire 1 1) ∧ a (.virt 67) = a (.wire 1 2) ∧ a (.virt 67) = a (.wire 0 48) ∧ a (.virt 3) = a (.wire 0 49) ∧ a (.virt 67) = a (.wire 0 50) ∧ a (.virt 3) = a (.wire 0 52) ∧ a (.virt 68) = a (.wire 0 53) ∧ a (.virt 3) = a (.wire 0 54) ∧ a (.wire 0 55) = a (.wire 1 4) ∧ a (.virt 28) = a (.wire 1 5) ∧ a (.wire 1 3) = a (.wire 1 6) ∧ a (.wire 0 51) = a (.virt 26) ∧ a (.wire 1 7) = a (.virt 26) ∧ a (.virt 28) = a (.wire 1 8) ∧ a (.virt 28) = a (.wire 1 9) ∧ a (.virt 69) = a (.wire 1 10) ∧ a (.virt 69) = a (.wire 0 56) ∧ a (.virt 4) = a (.wire 0 57) ∧ a (.virt 69) = a (.wire 0 58) ∧ a (.virt 4) = a (.wire 0 60) ∧ a (.virt 70) = a (.wire 0 61) ∧ a (.virt 4) = a (.wire 0 62) ∧ a (.wire 0 63) = a (.wire 1 12) ∧ a (.virt 28) = a (.wire 1 13) ∧ a (.wire 1 11) = a (.wire 1 14) ∧ a (.wire 0 59) = a (.virt 26) ∧ a (.wire 1 15) = a (.virt 26) ∧ a (.virt 28) = a (.wire 1 16) ∧ a (.virt 28) = a (.wire 1 17) := by
  have hc : ∀ q ∈ publicBatchWrapper2.copies0, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq)))
  simp only [publicBatchWrapper2.copies0, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper2_copies1 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.virt 71) = a (.wire 1 18) ∧ a (.virt 71) = a (.wire 0 64) ∧ a (.virt 5) = a (.wire 0 65) ∧ a (.virt 71) = a (.wire 0 66) ∧ a (.virt 5) = a (.wire 0 68) ∧ a (.virt 72) = a (.wire 0 69) ∧ a (.virt 5) = a (.wire 0 70) ∧ a (.wire 0 71) = a (.wire 1 20) ∧ a (.virt 28) = a (.wire 1 21) ∧ a (.wire 1 19) = a (.wire 1 22) ∧ a (.wire 0 67) = a (.virt 26) ∧ a (.wire 1 23) = a (.virt 26) ∧ a (.virt 28) = a (.wire 1 24) ∧ a (.virt 28) = a (.wire 1 25) ∧ a (.virt 73) = a (.wire 1 26) ∧ a (.virt 73) = a (.wire 0 72) ∧ a (.virt 6) = a (.wire 0 73) ∧ a (.virt 73) = a (.wire 0 74) ∧ a (.virt 6) = a (.wire 0 76) ∧ a (.virt 74) = a (.wire 0 77) ∧ a (.virt 6) = a (.wire 0 78) ∧ a (.wire 0 79) = a (.wire 1 28) ∧ a (.virt 28) = a (.wire 1 29) ∧ a (.wire 1 27) = a (.wire 1 30) ∧ a (.wire 0 75) = a (.virt 26) ∧ a (.wire 1 31) = a (.virt 26) ∧ a (.virt 67) = a (.wire 2 0) ∧ a (.virt 69) = a (.wire 2 1) ∧ a (.virt 67) = a (.wire 2 2) ∧ a (.virt 71) = a (.wire 2 4) ∧ a (.virt 73) = a (.wire 2 5) ∧ a (.virt 71) = a (.wire 2 6) := by
  have hc : ∀ q ∈ publicBatchWrapper2.copies1, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))
  simp only [publicBatchWrapper2.copies1, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper2_copies2 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 3) = a (.wire 2 8) ∧ a (.wire 2 7) = a (.wire 2 9) ∧ a (.wire 2 3) = a (.wire 2 10) ∧ a (.virt 28) = a (.wire 1 32) ∧ a (.virt 28) = a (.wire 1 33) ∧ a (.wire 2 11) = a (.wire 1 34) ∧ a (.virt 28) = a (.wire 1 36) ∧ a (.virt 28) = a (.wire 1 37) ∧ a (.virt 75) = a (.wire 1 38) ∧ a (.virt 75) = a (.wire 2 12) ∧ a (.virt 33) = a (.wire 2 13) ∧ a (.virt 75) = a (.wire 2 14) ∧ a (.virt 33) = a (.wire 2 16) ∧ a (.virt 76) = a (.wire 2 17) ∧ a (.virt 33) = a (.wire 2 18) ∧ a (.wire 2 19) = a (.wire 1 40) ∧ a (.virt 28) = a (.wire 1 41) ∧ a (.wire 1 39) = a (.wire 1 42) ∧ a (.wire 2 15) = a (.virt 26) ∧ a (.wire 1 43) = a (.virt 26) ∧ a (.virt 28) = a (.wire 1 44) ∧ a (.virt 28) = a (.wire 1 45) ∧ a (.virt 77) = a (.wire 1 46) ∧ a (.virt 77) = a (.wire 2 20) ∧ a (.virt 34) = a (.wire 2 21) ∧ a (.virt 77) = a (.wire 2 22) ∧ a (.virt 34) = a (.wire 2 24) ∧ a (.virt 78) = a (.wire 2 25) ∧ a (.virt 34) = a (.wire 2 26) ∧ a (.wire 2 27) = a (.wire 1 48) ∧ a (.virt 28) = a (.wire 1 49) ∧ a (.wire 1 47) = a (.wire 1 50) := by
  have hc : ∀ q ∈ publicBatchWrapper2.copies2, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq))))
  simp only [publicBatchWrapper2.copies2, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper2_copies3 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 23) = a (.virt 26) ∧ a (.wire 1 51) = a (.virt 26) ∧ a (.virt 28) = a (.wire 1 52) ∧ a (.virt 28) = a (.wire 1 53) ∧ a (.virt 79) = a (.wire 1 54) ∧ a (.virt 79) = a (.wire 2 28) ∧ a (.virt 35) = a (.wire 2 29) ∧ a (.virt 79) = a (.wire 2 30) ∧ a (.virt 35) = a (.wire 2 32) ∧ a (.virt 80) = a (.wire 2 33) ∧ a (.virt 35) = a (.wire 2 34) ∧ a (.wire 2 35) = a (.wire 1 56) ∧ a (.virt 28) = a (.wire 1 57) ∧ a (.wire 1 55) = a (.wire 1 58) ∧ a (.wire 2 31) = a (.virt 26) ∧ a (.wire 1 59) = a (.virt 26) ∧ a (.virt 28) = a (.wire 1 60) ∧ a (.virt 28) = a (.wire 1 61) ∧ a (.virt 81) = a (.wire 1 62) ∧ a (.virt 81) = a (.wire 2 36) ∧ a (.virt 36) = a (.wire 2 37) ∧ a (.virt 81) = a (.wire 2 38) ∧ a (.virt 36) = a (.wire 2 40) ∧ a (.virt 82) = a (.wire 2 41) ∧ a (.virt 36) = a (.wire 2 42) ∧ a (.wire 2 43) = a (.wire 1 64) ∧ a (.virt 28) = a (.wire 1 65) ∧ a (.wire 1 63) = a (.wire 1 66) ∧ a (.wire 2 39) = a (.virt 26) ∧ a (.wire 1 67) = a (.virt 26) ∧ a (.virt 75) = a (.wire 2 44) ∧ a (.virt 77) = a (.wire 2 45) := by
  have hc : ∀ q ∈ publicBatchWrapper2.copies3, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))
  simp only [publicBatchWrapper2.copies3, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper2_copies4 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.virt 75) = a (.wire 2 46) ∧ a (.virt 79) = a (.wire 2 48) ∧ a (.virt 81) = a (.wire 2 49) ∧ a (.virt 79) = a (.wire 2 50) ∧ a (.wire 2 47) = a (.wire 2 52) ∧ a (.wire 2 51) = a (.wire 2 53) ∧ a (.wire 2 47) = a (.wire 2 54) ∧ a (.virt 28) = a (.wire 1 68) ∧ a (.virt 28) = a (.wire 1 69) ∧ a (.wire 2 55) = a (.wire 1 70) ∧ a (.virt 1) = a (.wire 1 72) ∧ a (.virt 28) = a (.wire 1 73) ∧ a (.virt 60) = a (.wire 1 74) ∧ a (.wire 1 35) = a (.wire 2 56) ∧ a (.wire 1 75) = a (.wire 2 57) ∧ a (.wire 1 35) = a (.wire 2 58) ∧ a (.wire 2 59) = a (.virt 26) ∧ a (.virt 2) = a (.wire 1 76) ∧ a (.virt 28) = a (.wire 1 77) ∧ a (.virt 61) = a (.wire 1 78) ∧ a (.wire 1 35) = a (.wire 2 60) ∧ a (.wire 1 79) = a (.wire 2 61) ∧ a (.wire 1 35) = a (.wire 2 62) ∧ a (.wire 2 63) = a (.virt 26) ∧ a (.virt 3) = a (.wire 3 0) ∧ a (.virt 28) = a (.wire 3 1) ∧ a (.virt 62) = a (.wire 3 2) ∧ a (.wire 1 35) = a (.wire 2 64) ∧ a (.wire 3 3) = a (.wire 2 65) ∧ a (.wire 1 35) = a (.wire 2 66) ∧ a (.wire 2 67) = a (.virt 26) ∧ a (.virt 4) = a (.wire 3 4) := by
  have hc : ∀ q ∈ publicBatchWrapper2.copies4, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq))))
  simp only [publicBatchWrapper2.copies4, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper2_copies5 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.virt 28) = a (.wire 3 5) ∧ a (.virt 63) = a (.wire 3 6) ∧ a (.wire 1 35) = a (.wire 2 68) ∧ a (.wire 3 7) = a (.wire 2 69) ∧ a (.wire 1 35) = a (.wire 2 70) ∧ a (.wire 2 71) = a (.virt 26) ∧ a (.virt 5) = a (.wire 3 8) ∧ a (.virt 28) = a (.wire 3 9) ∧ a (.virt 64) = a (.wire 3 10) ∧ a (.wire 1 35) = a (.wire 2 72) ∧ a (.wire 3 11) = a (.wire 2 73) ∧ a (.wire 1 35) = a (.wire 2 74) ∧ a (.wire 2 75) = a (.virt 26) ∧ a (.virt 6) = a (.wire 3 12) ∧ a (.virt 28) = a (.wire 3 13) ∧ a (.virt 65) = a (.wire 3 14) ∧ a (.wire 1 35) = a (.wire 2 76) ∧ a (.wire 3 15) = a (.wire 2 77) ∧ a (.wire 1 35) = a (.wire 2 78) ∧ a (.wire 2 79) = a (.virt 26) ∧ a (.virt 7) = a (.wire 3 16) ∧ a (.virt 28) = a (.wire 3 17) ∧ a (.virt 66) = a (.wire 3 18) ∧ a (.wire 1 35) = a (.wire 4 0) ∧ a (.wire 3 19) = a (.wire 4 1) ∧ a (.wire 1 35) = a (.wire 4 2) ∧ a (.wire 4 3) = a (.virt 26) ∧ a (.virt 31) = a (.wire 3 20) ∧ a (.virt 28) = a (.wire 3 21) ∧ a (.virt 60) = a (.wire 3 22) ∧ a (.wire 1 71) = a (.wire 4 4) ∧ a (.wire 3 23) = a (.wire 4 5) := by
  have hc : ∀ q ∈ publicBatchWrapper2.copies5, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq))))
  simp only [publicBatchWrapper2.copies5, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper2_copies6 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 1 71) = a (.wire 4 6) ∧ a (.wire 4 7) = a (.virt 26) ∧ a (.virt 32) = a (.wire 3 24) ∧ a (.virt 28) = a (.wire 3 25) ∧ a (.virt 61) = a (.wire 3 26) ∧ a (.wire 1 71) = a (.wire 4 8) ∧ a (.wire 3 27) = a (.wire 4 9) ∧ a (.wire 1 71) = a (.wire 4 10) ∧ a (.wire 4 11) = a (.virt 26) ∧ a (.virt 33) = a (.wire 3 28) ∧ a (.virt 28) = a (.wire 3 29) ∧ a (.virt 62) = a (.wire 3 30) ∧ a (.wire 1 71) = a (.wire 4 12) ∧ a (.wire 3 31) = a (.wire 4 13) ∧ a (.wire 1 71) = a (.wire 4 14) ∧ a (.wire 4 15) = a (.virt 26) ∧ a (.virt 34) = a (.wire 3 32) ∧ a (.virt 28) = a (.wire 3 33) ∧ a (.virt 63) = a (.wire 3 34) ∧ a (.wire 1 71) = a (.wire 4 16) ∧ a (.wire 3 35) = a (.wire 4 17) ∧ a (.wire 1 71) = a (.wire 4 18) ∧ a (.wire 4 19) = a (.virt 26) ∧ a (.virt 35) = a (.wire 3 36) ∧ a (.virt 28) = a (.wire 3 37) ∧ a (.virt 64) = a (.wire 3 38) ∧ a (.wire 1 71) = a (.wire 4 20) ∧ a (.wire 3 39) = a (.wire 4 21) ∧ a (.wire 1 71) = a (.wire 4 22) ∧ a (.wire 4 23) = a (.virt 26) ∧ a (.virt 36) = a (.wire 3 40) ∧ a (.virt 28) = a (.wire 3 41) := by
  have hc : ∀ q ∈ publicBatchWrapper2.copies6, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))
  simp only [publicBatchWrapper2.copies6, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper2_copies7 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.virt 65) = a (.wire 3 42) ∧ a (.wire 1 71) = a (.wire 4 24) ∧ a (.wire 3 43) = a (.wire 4 25) ∧ a (.wire 1 71) = a (.wire 4 26) ∧ a (.wire 4 27) = a (.virt 26) ∧ a (.virt 37) = a (.wire 3 44) ∧ a (.virt 28) = a (.wire 3 45) ∧ a (.virt 66) = a (.wire 3 46) ∧ a (.wire 1 71) = a (.wire 4 28) ∧ a (.wire 3 47) = a (.wire 4 29) ∧ a (.wire 1 71) = a (.wire 4 30) ∧ a (.wire 4 31) = a (.virt 26) ∧ a (.wire 2 11) = a (.wire 4 32) ∧ a (.wire 2 55) = a (.wire 4 33) ∧ a (.wire 2 11) = a (.wire 4 34) ∧ a (.wire 4 35) = a (.wire 4 36) ∧ a (.virt 60) = a (.wire 4 37) ∧ a (.wire 4 35) = a (.wire 4 38) ∧ a (.wire 4 39) = a (.virt 26) ∧ a (.wire 4 35) = a (.wire 4 40) ∧ a (.virt 61) = a (.wire 4 41) ∧ a (.wire 4 35) = a (.wire 4 42) ∧ a (.wire 4 43) = a (.virt 26) ∧ a (.wire 4 35) = a (.wire 4 44) ∧ a (.virt 62) = a (.wire 4 45) ∧ a (.wire 4 35) = a (.wire 4 46) ∧ a (.wire 4 47) = a (.virt 26) ∧ a (.wire 4 35) = a (.wire 4 48) ∧ a (.virt 63) = a (.wire 4 49) ∧ a (.wire 4 35) = a (.wire 4 50) ∧ a (.wire 4 51) = a (.virt 26) ∧ a (.wire 4 35) = a (.wire 4 52) := by
  have hc : ∀ q ∈ publicBatchWrapper2.copies7, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))
  simp only [publicBatchWrapper2.copies7, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper2_copies8 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.virt 64) = a (.wire 4 53) ∧ a (.wire 4 35) = a (.wire 4 54) ∧ a (.wire 4 55) = a (.virt 26) ∧ a (.wire 4 35) = a (.wire 4 56) ∧ a (.virt 65) = a (.wire 4 57) ∧ a (.wire 4 35) = a (.wire 4 58) ∧ a (.wire 4 59) = a (.virt 26) ∧ a (.wire 4 35) = a (.wire 4 60) ∧ a (.virt 66) = a (.wire 4 61) ∧ a (.wire 4 35) = a (.wire 4 62) ∧ a (.wire 4 63) = a (.virt 26) ∧ a (.wire 1 35) = a (.wire 4 64) ∧ a (.virt 8) = a (.wire 4 65) ∧ a (.wire 1 35) = a (.wire 4 66) ∧ a (.wire 1 35) = a (.wire 4 68) ∧ a (.virt 9) = a (.wire 4 69) ∧ a (.wire 1 35) = a (.wire 4 70) ∧ a (.wire 1 35) = a (.wire 4 72) ∧ a (.virt 10) = a (.wire 4 73) ∧ a (.wire 1 35) = a (.wire 4 74) ∧ a (.wire 1 35) = a (.wire 4 76) ∧ a (.virt 11) = a (.wire 4 77) ∧ a (.wire 1 35) = a (.wire 4 78) ∧ a (.wire 1 35) = a (.wire 5 0) ∧ a (.virt 12) = a (.wire 5 1) ∧ a (.wire 1 35) = a (.wire 5 2) ∧ a (.wire 1 35) = a (.wire 5 4) ∧ a (.virt 13) = a (.wire 5 5) ∧ a (.wire 1 35) = a (.wire 5 6) ∧ a (.wire 1 35) = a (.wire 5 8) ∧ a (.virt 14) = a (.wire 5 9) ∧ a (.wire 1 35) = a (.wire 5 10) := by
  have hc : ∀ q ∈ publicBatchWrapper2.copies8, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq))))
  simp only [publicBatchWrapper2.copies8, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper2_copies9 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 1 35) = a (.wire 5 12) ∧ a (.virt 15) = a (.wire 5 13) ∧ a (.wire 1 35) = a (.wire 5 14) ∧ a (.wire 1 35) = a (.wire 5 16) ∧ a (.virt 16) = a (.wire 5 17) ∧ a (.wire 1 35) = a (.wire 5 18) ∧ a (.wire 1 35) = a (.wire 5 20) ∧ a (.virt 17) = a (.wire 5 21) ∧ a (.wire 1 35) = a (.wire 5 22) ∧ a (.wire 1 71) = a (.wire 5 24) ∧ a (.virt 38) = a (.wire 5 25) ∧ a (.wire 1 71) = a (.wire 5 26) ∧ a (.wire 1 71) = a (.wire 5 28) ∧ a (.virt 39) = a (.wire 5 29) ∧ a (.wire 1 71) = a (.wire 5 30) ∧ a (.wire 1 71) = a (.wire 5 32) ∧ a (.virt 40) = a (.wire 5 33) ∧ a (.wire 1 71) = a (.wire 5 34) ∧ a (.wire 1 71) = a (.wire 5 36) ∧ a (.virt 41) = a (.wire 5 37) ∧ a (.wire 1 71) = a (.wire 5 38) ∧ a (.wire 1 71) = a (.wire 5 40) ∧ a (.virt 42) = a (.wire 5 41) ∧ a (.wire 1 71) = a (.wire 5 42) ∧ a (.wire 1 71) = a (.wire 5 44) ∧ a (.virt 43) = a (.wire 5 45) ∧ a (.wire 1 71) = a (.wire 5 46) ∧ a (.wire 1 71) = a (.wire 5 48) ∧ a (.virt 44) = a (.wire 5 49) ∧ a (.wire 1 71) = a (.wire 5 50) ∧ a (.wire 1 71) = a (.wire 5 52) ∧ a (.virt 45) = a (.wire 5 53) := by
  have hc : ∀ q ∈ publicBatchWrapper2.copies9, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))
  simp only [publicBatchWrapper2.copies9, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper2_copies10 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 1 71) = a (.wire 5 54) ∧ a (.wire 1 71) = a (.wire 5 56) ∧ a (.virt 46) = a (.wire 5 57) ∧ a (.wire 1 71) = a (.wire 5 58) ∧ a (.wire 1 71) = a (.wire 5 60) ∧ a (.virt 47) = a (.wire 5 61) ∧ a (.wire 1 71) = a (.wire 5 62) ∧ a (.wire 1 35) = a (.wire 5 64) ∧ a (.virt 18) = a (.wire 5 65) ∧ a (.wire 1 35) = a (.wire 5 66) ∧ a (.wire 1 35) = a (.wire 5 68) ∧ a (.virt 19) = a (.wire 5 69) ∧ a (.wire 1 35) = a (.wire 5 70) ∧ a (.wire 1 35) = a (.wire 5 72) ∧ a (.virt 20) = a (.wire 5 73) ∧ a (.wire 1 35) = a (.wire 5 74) ∧ a (.wire 1 35) = a (.wire 5 76) ∧ a (.virt 21) = a (.wire 5 77) ∧ a (.wire 1 35) = a (.wire 5 78) ∧ a (.wire 1 35) = a (.wire 6 0) ∧ a (.virt 22) = a (.wire 6 1) ∧ a (.wire 1 35) = a (.wire 6 2) ∧ a (.wire 1 35) = a (.wire 6 4) ∧ a (.virt 23) = a (.wire 6 5) ∧ a (.wire 1 35) = a (.wire 6 6) ∧ a (.wire 1 35) = a (.wire 6 8) ∧ a (.virt 24) = a (.wire 6 9) ∧ a (.wire 1 35) = a (.wire 6 10) ∧ a (.wire 1 35) = a (.wire 6 12) ∧ a (.virt 25) = a (.wire 6 13) ∧ a (.wire 1 35) = a (.wire 6 14) ∧ a (.wire 1 71) = a (.wire 6 16) := by
  have hc : ∀ q ∈ publicBatchWrapper2.copies10, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq))))
  simp only [publicBatchWrapper2.copies10, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper2_copies11 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.virt 48) = a (.wire 6 17) ∧ a (.wire 1 71) = a (.wire 6 18) ∧ a (.wire 1 71) = a (.wire 6 20) ∧ a (.virt 49) = a (.wire 6 21) ∧ a (.wire 1 71) = a (.wire 6 22) ∧ a (.wire 1 71) = a (.wire 6 24) ∧ a (.virt 50) = a (.wire 6 25) ∧ a (.wire 1 71) = a (.wire 6 26) ∧ a (.wire 1 71) = a (.wire 6 28) ∧ a (.virt 51) = a (.wire 6 29) ∧ a (.wire 1 71) = a (.wire 6 30) ∧ a (.wire 1 71) = a (.wire 6 32) ∧ a (.virt 52) = a (.wire 6 33) ∧ a (.wire 1 71) = a (.wire 6 34) ∧ a (.wire 1 71) = a (.wire 6 36) ∧ a (.virt 53) = a (.wire 6 37) ∧ a (.wire 1 71) = a (.wire 6 38) ∧ a (.wire 1 71) = a (.wire 6 40) ∧ a (.virt 54) = a (.wire 6 41) ∧ a (.wire 1 71) = a (.wire 6 42) ∧ a (.wire 1 71) = a (.wire 6 44) ∧ a (.virt 55) = a (.wire 6 45) ∧ a (.wire 1 71) = a (.wire 6 46) := by
  have hc : ∀ q ∈ publicBatchWrapper2.copies11, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq))))
  simp only [publicBatchWrapper2.copies11, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper2_row0 : (publicBatchWrapper2 p).rows[0]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper2_row1 : (publicBatchWrapper2 p).rows[1]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper2_row2 : (publicBatchWrapper2 p).rows[2]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper2_row3 : (publicBatchWrapper2 p).rows[3]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper2_row4 : (publicBatchWrapper2 p).rows[4]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper2_row5 : (publicBatchWrapper2 p).rows[5]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper2_row6 : (publicBatchWrapper2 p).rows[6]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper2_consts (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    (a (.virt 26) = 0 ∧ a (.virt 27) = 4 ∧ a (.virt 28) = 1 ∧ a (.virt 29) = 2) := by
  have hconst := h.2.2
  simp only [publicBatchWrapper2, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hconst
  obtain ⟨k0, k1, k2, k3⟩ := hconst
  exact ⟨k0, k1, k2, k3⟩

theorem publicBatchWrapper2_f0 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.virt 0) = a (.virt 29) := by
  have c0 := (publicBatchWrapper2_copies0 a h).1
  exact c0

theorem publicBatchWrapper2_f1 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.virt 30) = a (.virt 29) := by
  have c1 := (publicBatchWrapper2_copies0 a h).2.1
  exact c1

theorem publicBatchWrapper2_f2 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    IsEqual (a (.virt 3)) (a (.virt 26)) (a (.virt 67)) (a (.virt 68)) := by
  have c2 := (publicBatchWrapper2_copies0 a h).2.2.1
  have c3 := (publicBatchWrapper2_copies0 a h).2.2.2.1
  have c4 := (publicBatchWrapper2_copies0 a h).2.2.2.2.1
  have c5 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.1
  have c6 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.1
  have c7 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.1
  have c8 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.1
  have c9 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.1
  have c10 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_0_12 := arithEq_of_rows h (i := 12) publicBatchWrapper2_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_12
  simp only [← c5, ← c6, ← c7] at e_0_12
  have e_0_13 := arithEq_of_rows h (i := 13) publicBatchWrapper2_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_13
  simp only [← c8, ← c9, ← c10] at e_0_13
  have e_1_0 := arithEq_of_rows h (i := 0) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_0
  simp only [← c2, k2, ← c3, k2, ← c4] at e_1_0
  have e_1_1 := arithEq_of_rows h (i := 1) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_1
  simp only [← c11, ← c12, k2, ← c13] at e_1_1
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_0_12
    linear_combination c14.trans k0 - hc
  · have hc := e_1_1
    simp only [e_1_0, e_0_13] at hc
    linear_combination c15.trans k0 - hc

theorem publicBatchWrapper2_f3 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    IsEqual (a (.virt 4)) (a (.virt 26)) (a (.virt 69)) (a (.virt 70)) := by
  have c16 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_0_14 := arithEq_of_rows h (i := 14) publicBatchWrapper2_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_14
  simp only [← c19, ← c20, ← c21] at e_0_14
  have e_0_15 := arithEq_of_rows h (i := 15) publicBatchWrapper2_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_15
  simp only [← c22, ← c23, ← c24] at e_0_15
  have e_1_2 := arithEq_of_rows h (i := 2) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_2
  simp only [← c16, k2, ← c17, k2, ← c18] at e_1_2
  have e_1_3 := arithEq_of_rows h (i := 3) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_3
  simp only [← c25, ← c26, k2, ← c27] at e_1_3
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_0_14
    linear_combination c28.trans k0 - hc
  · have hc := e_1_3
    simp only [e_1_2, e_0_15] at hc
    linear_combination c29.trans k0 - hc

theorem publicBatchWrapper2_f4 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    IsEqual (a (.virt 5)) (a (.virt 26)) (a (.virt 71)) (a (.virt 72)) := by
  have c30 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31 := (publicBatchWrapper2_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32 := (publicBatchWrapper2_copies1 a h).1
  have c33 := (publicBatchWrapper2_copies1 a h).2.1
  have c34 := (publicBatchWrapper2_copies1 a h).2.2.1
  have c35 := (publicBatchWrapper2_copies1 a h).2.2.2.1
  have c36 := (publicBatchWrapper2_copies1 a h).2.2.2.2.1
  have c37 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.1
  have c38 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.1
  have c39 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.1
  have c40 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.1
  have c41 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.1
  have c42 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_0_16 := arithEq_of_rows h (i := 16) publicBatchWrapper2_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_16
  simp only [← c33, ← c34, ← c35] at e_0_16
  have e_0_17 := arithEq_of_rows h (i := 17) publicBatchWrapper2_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_17
  simp only [← c36, ← c37, ← c38] at e_0_17
  have e_1_4 := arithEq_of_rows h (i := 4) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_4
  simp only [← c30, k2, ← c31, k2, ← c32] at e_1_4
  have e_1_5 := arithEq_of_rows h (i := 5) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_5
  simp only [← c39, ← c40, k2, ← c41] at e_1_5
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_0_16
    linear_combination c42.trans k0 - hc
  · have hc := e_1_5
    simp only [e_1_4, e_0_17] at hc
    linear_combination c43.trans k0 - hc

theorem publicBatchWrapper2_f5 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    IsEqual (a (.virt 6)) (a (.virt 26)) (a (.virt 73)) (a (.virt 74)) := by
  have c44 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_0_18 := arithEq_of_rows h (i := 18) publicBatchWrapper2_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_18
  simp only [← c47, ← c48, ← c49] at e_0_18
  have e_0_19 := arithEq_of_rows h (i := 19) publicBatchWrapper2_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_19
  simp only [← c50, ← c51, ← c52] at e_0_19
  have e_1_6 := arithEq_of_rows h (i := 6) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_6
  simp only [← c44, k2, ← c45, k2, ← c46] at e_1_6
  have e_1_7 := arithEq_of_rows h (i := 7) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_7
  simp only [← c53, ← c54, k2, ← c55] at e_1_7
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_0_18
    linear_combination c56.trans k0 - hc
  · have hc := e_1_7
    simp only [e_1_6, e_0_19] at hc
    linear_combination c57.trans k0 - hc

theorem publicBatchWrapper2_f6 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 3) = band (a (.virt 67)) (a (.virt 69)) := by
  have c58 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_2_0 := arithEq_of_rows h (i := 0) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_0
  simp only [← c58, ← c59, ← c60] at e_2_0
  have hr := e_2_0
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper2_f7 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 7) = band (a (.virt 71)) (a (.virt 73)) := by
  have c61 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63 := (publicBatchWrapper2_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_2_1 := arithEq_of_rows h (i := 1) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_1
  simp only [← c61, ← c62, ← c63] at e_2_1
  have hr := e_2_1
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper2_f8 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 11) = band (a (.wire 2 3)) (a (.wire 2 7)) := by
  have c64 := (publicBatchWrapper2_copies2 a h).1
  have c65 := (publicBatchWrapper2_copies2 a h).2.1
  have c66 := (publicBatchWrapper2_copies2 a h).2.2.1
  have e_2_2 := arithEq_of_rows h (i := 2) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_2
  simp only [← c64, ← c65, ← c66] at e_2_2
  have hr := e_2_2
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper2_f9 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 1 35) = bnot (a (.wire 2 11)) := by
  have c67 := (publicBatchWrapper2_copies2 a h).2.2.2.1
  have c68 := (publicBatchWrapper2_copies2 a h).2.2.2.2.1
  have c69 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_1_8 := arithEq_of_rows h (i := 8) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_8
  simp only [← c67, k2, ← c68, k2, ← c69] at e_1_8
  have hr := e_1_8
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper2_f10 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    IsEqual (a (.virt 33)) (a (.virt 26)) (a (.virt 75)) (a (.virt 76)) := by
  have c70 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.1
  have c71 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.1
  have c72 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.1
  have c73 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.1
  have c74 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.1
  have c75 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c76 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c77 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c78 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c79 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c80 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c81 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c82 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c83 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_1_9 := arithEq_of_rows h (i := 9) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_9
  simp only [← c70, k2, ← c71, k2, ← c72] at e_1_9
  have e_1_10 := arithEq_of_rows h (i := 10) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_10
  simp only [← c79, ← c80, k2, ← c81] at e_1_10
  have e_2_3 := arithEq_of_rows h (i := 3) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_3
  simp only [← c73, ← c74, ← c75] at e_2_3
  have e_2_4 := arithEq_of_rows h (i := 4) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_4
  simp only [← c76, ← c77, ← c78] at e_2_4
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_2_3
    linear_combination c82.trans k0 - hc
  · have hc := e_1_10
    simp only [e_1_9, e_2_4] at hc
    linear_combination c83.trans k0 - hc

theorem publicBatchWrapper2_f11 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    IsEqual (a (.virt 34)) (a (.virt 26)) (a (.virt 77)) (a (.virt 78)) := by
  have c84 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c85 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c86 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c87 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c88 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c89 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c90 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c91 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c92 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c93 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c94 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c95 := (publicBatchWrapper2_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c96 := (publicBatchWrapper2_copies3 a h).1
  have c97 := (publicBatchWrapper2_copies3 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_1_11 := arithEq_of_rows h (i := 11) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_11
  simp only [← c84, k2, ← c85, k2, ← c86] at e_1_11
  have e_1_12 := arithEq_of_rows h (i := 12) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_12
  simp only [← c93, ← c94, k2, ← c95] at e_1_12
  have e_2_5 := arithEq_of_rows h (i := 5) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_5
  simp only [← c87, ← c88, ← c89] at e_2_5
  have e_2_6 := arithEq_of_rows h (i := 6) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_6
  simp only [← c90, ← c91, ← c92] at e_2_6
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_2_5
    linear_combination c96.trans k0 - hc
  · have hc := e_1_12
    simp only [e_1_11, e_2_6] at hc
    linear_combination c97.trans k0 - hc

theorem publicBatchWrapper2_f12 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    IsEqual (a (.virt 35)) (a (.virt 26)) (a (.virt 79)) (a (.virt 80)) := by
  have c98 := (publicBatchWrapper2_copies3 a h).2.2.1
  have c99 := (publicBatchWrapper2_copies3 a h).2.2.2.1
  have c100 := (publicBatchWrapper2_copies3 a h).2.2.2.2.1
  have c101 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.1
  have c102 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.1
  have c103 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.1
  have c104 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.1
  have c105 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.1
  have c106 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.1
  have c107 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c108 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c109 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c110 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c111 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_1_13 := arithEq_of_rows h (i := 13) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_13
  simp only [← c98, k2, ← c99, k2, ← c100] at e_1_13
  have e_1_14 := arithEq_of_rows h (i := 14) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_14
  simp only [← c107, ← c108, k2, ← c109] at e_1_14
  have e_2_7 := arithEq_of_rows h (i := 7) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_7
  simp only [← c101, ← c102, ← c103] at e_2_7
  have e_2_8 := arithEq_of_rows h (i := 8) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_8
  simp only [← c104, ← c105, ← c106] at e_2_8
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_2_7
    linear_combination c110.trans k0 - hc
  · have hc := e_1_14
    simp only [e_1_13, e_2_8] at hc
    linear_combination c111.trans k0 - hc

theorem publicBatchWrapper2_f13 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    IsEqual (a (.virt 36)) (a (.virt 26)) (a (.virt 81)) (a (.virt 82)) := by
  have c112 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c113 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c114 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c115 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c116 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c117 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c118 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c119 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c120 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c121 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c122 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c123 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c124 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c125 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_1_15 := arithEq_of_rows h (i := 15) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_15
  simp only [← c112, k2, ← c113, k2, ← c114] at e_1_15
  have e_1_16 := arithEq_of_rows h (i := 16) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_16
  simp only [← c121, ← c122, k2, ← c123] at e_1_16
  have e_2_9 := arithEq_of_rows h (i := 9) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_9
  simp only [← c115, ← c116, ← c117] at e_2_9
  have e_2_10 := arithEq_of_rows h (i := 10) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_10
  simp only [← c118, ← c119, ← c120] at e_2_10
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_2_9
    linear_combination c124.trans k0 - hc
  · have hc := e_1_16
    simp only [e_1_15, e_2_10] at hc
    linear_combination c125.trans k0 - hc

theorem publicBatchWrapper2_f14 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 47) = band (a (.virt 75)) (a (.virt 77)) := by
  have c126 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c127 := (publicBatchWrapper2_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c128 := (publicBatchWrapper2_copies4 a h).1
  have e_2_11 := arithEq_of_rows h (i := 11) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_11
  simp only [← c126, ← c127, ← c128] at e_2_11
  have hr := e_2_11
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper2_f15 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 51) = band (a (.virt 79)) (a (.virt 81)) := by
  have c129 := (publicBatchWrapper2_copies4 a h).2.1
  have c130 := (publicBatchWrapper2_copies4 a h).2.2.1
  have c131 := (publicBatchWrapper2_copies4 a h).2.2.2.1
  have e_2_12 := arithEq_of_rows h (i := 12) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_12
  simp only [← c129, ← c130, ← c131] at e_2_12
  have hr := e_2_12
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper2_f16 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 55) = band (a (.wire 2 47)) (a (.wire 2 51)) := by
  have c132 := (publicBatchWrapper2_copies4 a h).2.2.2.2.1
  have c133 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.1
  have c134 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.1
  have e_2_13 := arithEq_of_rows h (i := 13) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_13
  simp only [← c132, ← c133, ← c134] at e_2_13
  have hr := e_2_13
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper2_f17 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 1 71) = bnot (a (.wire 2 55)) := by
  have c135 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.1
  have c136 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.1
  have c137 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_1_17 := arithEq_of_rows h (i := 17) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_17
  simp only [← c135, k2, ← c136, k2, ← c137] at e_1_17
  have hr := e_1_17
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper2_f18 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 1 75) = a (.virt 1) - a (.virt 60) := by
  have c138 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.1
  have c139 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c140 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_1_18 := arithEq_of_rows h (i := 18) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_18
  simp only [← c138, ← c139, k2, ← c140] at e_1_18
  have hr := e_1_18
  linear_combination hr

theorem publicBatchWrapper2_f19 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 59) = a (.wire 1 35) * a (.wire 1 75) := by
  have c141 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c142 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c143 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_2_14 := arithEq_of_rows h (i := 14) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_14
  simp only [← c141, ← c142, ← c143] at e_2_14
  have hr := e_2_14
  linear_combination hr

theorem publicBatchWrapper2_f20 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 59) = a (.virt 26) := by
  have c144 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c144

theorem publicBatchWrapper2_f21 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 1 79) = a (.virt 2) - a (.virt 61) := by
  have c145 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c146 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c147 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_1_19 := arithEq_of_rows h (i := 19) publicBatchWrapper2_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_19
  simp only [← c145, ← c146, k2, ← c147] at e_1_19
  have hr := e_1_19
  linear_combination hr

theorem publicBatchWrapper2_f22 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 63) = a (.wire 1 35) * a (.wire 1 79) := by
  have c148 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c149 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c150 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_2_15 := arithEq_of_rows h (i := 15) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_15
  simp only [← c148, ← c149, ← c150] at e_2_15
  have hr := e_2_15
  linear_combination hr

theorem publicBatchWrapper2_f23 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 63) = a (.virt 26) := by
  have c151 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c151

theorem publicBatchWrapper2_f24 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 3 3) = a (.virt 3) - a (.virt 62) := by
  have c152 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c153 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c154 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_3_0 := arithEq_of_rows h (i := 0) publicBatchWrapper2_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_0
  simp only [← c152, ← c153, k2, ← c154] at e_3_0
  have hr := e_3_0
  linear_combination hr

theorem publicBatchWrapper2_f25 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 67) = a (.wire 1 35) * a (.wire 3 3) := by
  have c155 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c156 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c157 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_2_16 := arithEq_of_rows h (i := 16) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_16
  simp only [← c155, ← c156, ← c157] at e_2_16
  have hr := e_2_16
  linear_combination hr

theorem publicBatchWrapper2_f26 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 67) = a (.virt 26) := by
  have c158 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c158

theorem publicBatchWrapper2_f27 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 3 7) = a (.virt 4) - a (.virt 63) := by
  have c159 := (publicBatchWrapper2_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c160 := (publicBatchWrapper2_copies5 a h).1
  have c161 := (publicBatchWrapper2_copies5 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_3_1 := arithEq_of_rows h (i := 1) publicBatchWrapper2_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_1
  simp only [← c159, ← c160, k2, ← c161] at e_3_1
  have hr := e_3_1
  linear_combination hr

theorem publicBatchWrapper2_f28 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 71) = a (.wire 1 35) * a (.wire 3 7) := by
  have c162 := (publicBatchWrapper2_copies5 a h).2.2.1
  have c163 := (publicBatchWrapper2_copies5 a h).2.2.2.1
  have c164 := (publicBatchWrapper2_copies5 a h).2.2.2.2.1
  have e_2_17 := arithEq_of_rows h (i := 17) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_17
  simp only [← c162, ← c163, ← c164] at e_2_17
  have hr := e_2_17
  linear_combination hr

theorem publicBatchWrapper2_f29 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 71) = a (.virt 26) := by
  have c165 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.1
  exact c165

theorem publicBatchWrapper2_f30 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 3 11) = a (.virt 5) - a (.virt 64) := by
  have c166 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.1
  have c167 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.1
  have c168 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_3_2 := arithEq_of_rows h (i := 2) publicBatchWrapper2_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_2
  simp only [← c166, ← c167, k2, ← c168] at e_3_2
  have hr := e_3_2
  linear_combination hr

theorem publicBatchWrapper2_f31 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 75) = a (.wire 1 35) * a (.wire 3 11) := by
  have c169 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.1
  have c170 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.1
  have c171 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_2_18 := arithEq_of_rows h (i := 18) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_18
  simp only [← c169, ← c170, ← c171] at e_2_18
  have hr := e_2_18
  linear_combination hr

theorem publicBatchWrapper2_f32 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 75) = a (.virt 26) := by
  have c172 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c172

theorem publicBatchWrapper2_f33 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 3 15) = a (.virt 6) - a (.virt 65) := by
  have c173 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c174 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c175 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_3_3 := arithEq_of_rows h (i := 3) publicBatchWrapper2_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_3
  simp only [← c173, ← c174, k2, ← c175] at e_3_3
  have hr := e_3_3
  linear_combination hr

theorem publicBatchWrapper2_f34 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 79) = a (.wire 1 35) * a (.wire 3 15) := by
  have c176 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c177 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c178 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_2_19 := arithEq_of_rows h (i := 19) publicBatchWrapper2_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_19
  simp only [← c176, ← c177, ← c178] at e_2_19
  have hr := e_2_19
  linear_combination hr

theorem publicBatchWrapper2_f35 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 2 79) = a (.virt 26) := by
  have c179 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c179

theorem publicBatchWrapper2_f36 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 3 19) = a (.virt 7) - a (.virt 66) := by
  have c180 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c181 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c182 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_3_4 := arithEq_of_rows h (i := 4) publicBatchWrapper2_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_4
  simp only [← c180, ← c181, k2, ← c182] at e_3_4
  have hr := e_3_4
  linear_combination hr

theorem publicBatchWrapper2_f37 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 3) = a (.wire 1 35) * a (.wire 3 19) := by
  have c183 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c184 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c185 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_0 := arithEq_of_rows h (i := 0) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_0
  simp only [← c183, ← c184, ← c185] at e_4_0
  have hr := e_4_0
  linear_combination hr

theorem publicBatchWrapper2_f38 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 3) = a (.virt 26) := by
  have c186 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c186

theorem publicBatchWrapper2_f39 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 3 23) = a (.virt 31) - a (.virt 60) := by
  have c187 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c188 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c189 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_3_5 := arithEq_of_rows h (i := 5) publicBatchWrapper2_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_5
  simp only [← c187, ← c188, k2, ← c189] at e_3_5
  have hr := e_3_5
  linear_combination hr

theorem publicBatchWrapper2_f40 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 7) = a (.wire 1 71) * a (.wire 3 23) := by
  have c190 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c191 := (publicBatchWrapper2_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c192 := (publicBatchWrapper2_copies6 a h).1
  have e_4_1 := arithEq_of_rows h (i := 1) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_1
  simp only [← c190, ← c191, ← c192] at e_4_1
  have hr := e_4_1
  linear_combination hr

theorem publicBatchWrapper2_f41 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 7) = a (.virt 26) := by
  have c193 := (publicBatchWrapper2_copies6 a h).2.1
  exact c193

theorem publicBatchWrapper2_f42 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 3 27) = a (.virt 32) - a (.virt 61) := by
  have c194 := (publicBatchWrapper2_copies6 a h).2.2.1
  have c195 := (publicBatchWrapper2_copies6 a h).2.2.2.1
  have c196 := (publicBatchWrapper2_copies6 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_3_6 := arithEq_of_rows h (i := 6) publicBatchWrapper2_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_6
  simp only [← c194, ← c195, k2, ← c196] at e_3_6
  have hr := e_3_6
  linear_combination hr

theorem publicBatchWrapper2_f43 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 11) = a (.wire 1 71) * a (.wire 3 27) := by
  have c197 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.1
  have c198 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.1
  have c199 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.1
  have e_4_2 := arithEq_of_rows h (i := 2) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_2
  simp only [← c197, ← c198, ← c199] at e_4_2
  have hr := e_4_2
  linear_combination hr

theorem publicBatchWrapper2_f44 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 11) = a (.virt 26) := by
  have c200 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.1
  exact c200

theorem publicBatchWrapper2_f45 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 3 31) = a (.virt 33) - a (.virt 62) := by
  have c201 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.1
  have c202 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.1
  have c203 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_3_7 := arithEq_of_rows h (i := 7) publicBatchWrapper2_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_7
  simp only [← c201, ← c202, k2, ← c203] at e_3_7
  have hr := e_3_7
  linear_combination hr

theorem publicBatchWrapper2_f46 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 15) = a (.wire 1 71) * a (.wire 3 31) := by
  have c204 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c205 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c206 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_3 := arithEq_of_rows h (i := 3) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_3
  simp only [← c204, ← c205, ← c206] at e_4_3
  have hr := e_4_3
  linear_combination hr

theorem publicBatchWrapper2_f47 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 15) = a (.virt 26) := by
  have c207 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c207

theorem publicBatchWrapper2_f48 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 3 35) = a (.virt 34) - a (.virt 63) := by
  have c208 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c209 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c210 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_3_8 := arithEq_of_rows h (i := 8) publicBatchWrapper2_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_8
  simp only [← c208, ← c209, k2, ← c210] at e_3_8
  have hr := e_3_8
  linear_combination hr

theorem publicBatchWrapper2_f49 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 19) = a (.wire 1 71) * a (.wire 3 35) := by
  have c211 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c212 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c213 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_4 := arithEq_of_rows h (i := 4) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_4
  simp only [← c211, ← c212, ← c213] at e_4_4
  have hr := e_4_4
  linear_combination hr

theorem publicBatchWrapper2_f50 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 19) = a (.virt 26) := by
  have c214 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c214

theorem publicBatchWrapper2_f51 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 3 39) = a (.virt 35) - a (.virt 64) := by
  have c215 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c216 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c217 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_3_9 := arithEq_of_rows h (i := 9) publicBatchWrapper2_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_9
  simp only [← c215, ← c216, k2, ← c217] at e_3_9
  have hr := e_3_9
  linear_combination hr

theorem publicBatchWrapper2_f52 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 23) = a (.wire 1 71) * a (.wire 3 39) := by
  have c218 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c219 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c220 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_5 := arithEq_of_rows h (i := 5) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_5
  simp only [← c218, ← c219, ← c220] at e_4_5
  have hr := e_4_5
  linear_combination hr

theorem publicBatchWrapper2_f53 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 23) = a (.virt 26) := by
  have c221 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c221

theorem publicBatchWrapper2_f54 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 3 43) = a (.virt 36) - a (.virt 65) := by
  have c222 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c223 := (publicBatchWrapper2_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c224 := (publicBatchWrapper2_copies7 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_3_10 := arithEq_of_rows h (i := 10) publicBatchWrapper2_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_10
  simp only [← c222, ← c223, k2, ← c224] at e_3_10
  have hr := e_3_10
  linear_combination hr

theorem publicBatchWrapper2_f55 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 27) = a (.wire 1 71) * a (.wire 3 43) := by
  have c225 := (publicBatchWrapper2_copies7 a h).2.1
  have c226 := (publicBatchWrapper2_copies7 a h).2.2.1
  have c227 := (publicBatchWrapper2_copies7 a h).2.2.2.1
  have e_4_6 := arithEq_of_rows h (i := 6) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_6
  simp only [← c225, ← c226, ← c227] at e_4_6
  have hr := e_4_6
  linear_combination hr

theorem publicBatchWrapper2_f56 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 27) = a (.virt 26) := by
  have c228 := (publicBatchWrapper2_copies7 a h).2.2.2.2.1
  exact c228

theorem publicBatchWrapper2_f57 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 3 47) = a (.virt 37) - a (.virt 66) := by
  have c229 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.1
  have c230 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.1
  have c231 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper2_consts a h
  have e_3_11 := arithEq_of_rows h (i := 11) publicBatchWrapper2_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_11
  simp only [← c229, ← c230, k2, ← c231] at e_3_11
  have hr := e_3_11
  linear_combination hr

theorem publicBatchWrapper2_f58 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 31) = a (.wire 1 71) * a (.wire 3 47) := by
  have c232 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.1
  have c233 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.1
  have c234 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_4_7 := arithEq_of_rows h (i := 7) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_7
  simp only [← c232, ← c233, ← c234] at e_4_7
  have hr := e_4_7
  linear_combination hr

theorem publicBatchWrapper2_f59 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 31) = a (.virt 26) := by
  have c235 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c235

theorem publicBatchWrapper2_f60 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 35) = band (a (.wire 2 11)) (a (.wire 2 55)) := by
  have c236 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c237 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c238 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_8 := arithEq_of_rows h (i := 8) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_8
  simp only [← c236, ← c237, ← c238] at e_4_8
  have hr := e_4_8
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper2_f61 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 39) = a (.wire 4 35) * a (.virt 60) := by
  have c239 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c240 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c241 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_9 := arithEq_of_rows h (i := 9) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_9
  simp only [← c239, ← c240, ← c241] at e_4_9
  have hr := e_4_9
  linear_combination hr

theorem publicBatchWrapper2_f62 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 39) = a (.virt 26) := by
  have c242 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c242

theorem publicBatchWrapper2_f63 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 43) = a (.wire 4 35) * a (.virt 61) := by
  have c243 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c244 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c245 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_10 := arithEq_of_rows h (i := 10) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_10
  simp only [← c243, ← c244, ← c245] at e_4_10
  have hr := e_4_10
  linear_combination hr

theorem publicBatchWrapper2_f64 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 43) = a (.virt 26) := by
  have c246 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c246

theorem publicBatchWrapper2_f65 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 47) = a (.wire 4 35) * a (.virt 62) := by
  have c247 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c248 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c249 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_11 := arithEq_of_rows h (i := 11) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_11
  simp only [← c247, ← c248, ← c249] at e_4_11
  have hr := e_4_11
  linear_combination hr

theorem publicBatchWrapper2_f66 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 47) = a (.virt 26) := by
  have c250 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c250

theorem publicBatchWrapper2_f67 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 51) = a (.wire 4 35) * a (.virt 63) := by
  have c251 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c252 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c253 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_12 := arithEq_of_rows h (i := 12) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_12
  simp only [← c251, ← c252, ← c253] at e_4_12
  have hr := e_4_12
  linear_combination hr

theorem publicBatchWrapper2_f68 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 51) = a (.virt 26) := by
  have c254 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c254

theorem publicBatchWrapper2_f69 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 55) = a (.wire 4 35) * a (.virt 64) := by
  have c255 := (publicBatchWrapper2_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c256 := (publicBatchWrapper2_copies8 a h).1
  have c257 := (publicBatchWrapper2_copies8 a h).2.1
  have e_4_13 := arithEq_of_rows h (i := 13) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_13
  simp only [← c255, ← c256, ← c257] at e_4_13
  have hr := e_4_13
  linear_combination hr

theorem publicBatchWrapper2_f70 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 55) = a (.virt 26) := by
  have c258 := (publicBatchWrapper2_copies8 a h).2.2.1
  exact c258

theorem publicBatchWrapper2_f71 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 59) = a (.wire 4 35) * a (.virt 65) := by
  have c259 := (publicBatchWrapper2_copies8 a h).2.2.2.1
  have c260 := (publicBatchWrapper2_copies8 a h).2.2.2.2.1
  have c261 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.1
  have e_4_14 := arithEq_of_rows h (i := 14) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_14
  simp only [← c259, ← c260, ← c261] at e_4_14
  have hr := e_4_14
  linear_combination hr

theorem publicBatchWrapper2_f72 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 59) = a (.virt 26) := by
  have c262 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.1
  exact c262

theorem publicBatchWrapper2_f73 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 63) = a (.wire 4 35) * a (.virt 66) := by
  have c263 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.1
  have c264 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.1
  have c265 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.1
  have e_4_15 := arithEq_of_rows h (i := 15) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_15
  simp only [← c263, ← c264, ← c265] at e_4_15
  have hr := e_4_15
  linear_combination hr

theorem publicBatchWrapper2_f74 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 63) = a (.virt 26) := by
  have c266 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c266

theorem publicBatchWrapper2_f75 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 67) = a (.wire 1 35) * a (.virt 8) := by
  have c267 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c268 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c269 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_16 := arithEq_of_rows h (i := 16) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_16
  simp only [← c267, ← c268, ← c269] at e_4_16
  have hr := e_4_16
  linear_combination hr

theorem publicBatchWrapper2_f76 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 71) = a (.wire 1 35) * a (.virt 9) := by
  have c270 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c271 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c272 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_17 := arithEq_of_rows h (i := 17) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_17
  simp only [← c270, ← c271, ← c272] at e_4_17
  have hr := e_4_17
  linear_combination hr

theorem publicBatchWrapper2_f77 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 75) = a (.wire 1 35) * a (.virt 10) := by
  have c273 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c274 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c275 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_18 := arithEq_of_rows h (i := 18) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_18
  simp only [← c273, ← c274, ← c275] at e_4_18
  have hr := e_4_18
  linear_combination hr

theorem publicBatchWrapper2_f78 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 4 79) = a (.wire 1 35) * a (.virt 11) := by
  have c276 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c277 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c278 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_19 := arithEq_of_rows h (i := 19) publicBatchWrapper2_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_19
  simp only [← c276, ← c277, ← c278] at e_4_19
  have hr := e_4_19
  linear_combination hr

theorem publicBatchWrapper2_f79 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 3) = a (.wire 1 35) * a (.virt 12) := by
  have c279 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c280 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c281 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_5_0 := arithEq_of_rows h (i := 0) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_0
  simp only [← c279, ← c280, ← c281] at e_5_0
  have hr := e_5_0
  linear_combination hr

theorem publicBatchWrapper2_f80 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 7) = a (.wire 1 35) * a (.virt 13) := by
  have c282 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c283 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c284 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_5_1 := arithEq_of_rows h (i := 1) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_1
  simp only [← c282, ← c283, ← c284] at e_5_1
  have hr := e_5_1
  linear_combination hr

theorem publicBatchWrapper2_f81 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 11) = a (.wire 1 35) * a (.virt 14) := by
  have c285 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c286 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c287 := (publicBatchWrapper2_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_5_2 := arithEq_of_rows h (i := 2) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_2
  simp only [← c285, ← c286, ← c287] at e_5_2
  have hr := e_5_2
  linear_combination hr

theorem publicBatchWrapper2_f82 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 15) = a (.wire 1 35) * a (.virt 15) := by
  have c288 := (publicBatchWrapper2_copies9 a h).1
  have c289 := (publicBatchWrapper2_copies9 a h).2.1
  have c290 := (publicBatchWrapper2_copies9 a h).2.2.1
  have e_5_3 := arithEq_of_rows h (i := 3) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_3
  simp only [← c288, ← c289, ← c290] at e_5_3
  have hr := e_5_3
  linear_combination hr

theorem publicBatchWrapper2_f83 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 19) = a (.wire 1 35) * a (.virt 16) := by
  have c291 := (publicBatchWrapper2_copies9 a h).2.2.2.1
  have c292 := (publicBatchWrapper2_copies9 a h).2.2.2.2.1
  have c293 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.1
  have e_5_4 := arithEq_of_rows h (i := 4) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_4
  simp only [← c291, ← c292, ← c293] at e_5_4
  have hr := e_5_4
  linear_combination hr

theorem publicBatchWrapper2_f84 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 23) = a (.wire 1 35) * a (.virt 17) := by
  have c294 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.1
  have c295 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.1
  have c296 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.1
  have e_5_5 := arithEq_of_rows h (i := 5) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_5
  simp only [← c294, ← c295, ← c296] at e_5_5
  have hr := e_5_5
  linear_combination hr

theorem publicBatchWrapper2_f85 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 27) = a (.wire 1 71) * a (.virt 38) := by
  have c297 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.1
  have c298 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.1
  have c299 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_5_6 := arithEq_of_rows h (i := 6) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_6
  simp only [← c297, ← c298, ← c299] at e_5_6
  have hr := e_5_6
  linear_combination hr

theorem publicBatchWrapper2_f86 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 31) = a (.wire 1 71) * a (.virt 39) := by
  have c300 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c301 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c302 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_5_7 := arithEq_of_rows h (i := 7) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_7
  simp only [← c300, ← c301, ← c302] at e_5_7
  have hr := e_5_7
  linear_combination hr

theorem publicBatchWrapper2_f87 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 35) = a (.wire 1 71) * a (.virt 40) := by
  have c303 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c304 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c305 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_5_8 := arithEq_of_rows h (i := 8) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_8
  simp only [← c303, ← c304, ← c305] at e_5_8
  have hr := e_5_8
  linear_combination hr

theorem publicBatchWrapper2_f88 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 39) = a (.wire 1 71) * a (.virt 41) := by
  have c306 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c307 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c308 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_5_9 := arithEq_of_rows h (i := 9) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_9
  simp only [← c306, ← c307, ← c308] at e_5_9
  have hr := e_5_9
  linear_combination hr

theorem publicBatchWrapper2_f89 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 43) = a (.wire 1 71) * a (.virt 42) := by
  have c309 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c310 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c311 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_5_10 := arithEq_of_rows h (i := 10) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_10
  simp only [← c309, ← c310, ← c311] at e_5_10
  have hr := e_5_10
  linear_combination hr

theorem publicBatchWrapper2_f90 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 47) = a (.wire 1 71) * a (.virt 43) := by
  have c312 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c313 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c314 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_5_11 := arithEq_of_rows h (i := 11) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_11
  simp only [← c312, ← c313, ← c314] at e_5_11
  have hr := e_5_11
  linear_combination hr

theorem publicBatchWrapper2_f91 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 51) = a (.wire 1 71) * a (.virt 44) := by
  have c315 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c316 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c317 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_5_12 := arithEq_of_rows h (i := 12) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_12
  simp only [← c315, ← c316, ← c317] at e_5_12
  have hr := e_5_12
  linear_combination hr

theorem publicBatchWrapper2_f92 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 55) = a (.wire 1 71) * a (.virt 45) := by
  have c318 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c319 := (publicBatchWrapper2_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c320 := (publicBatchWrapper2_copies10 a h).1
  have e_5_13 := arithEq_of_rows h (i := 13) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_13
  simp only [← c318, ← c319, ← c320] at e_5_13
  have hr := e_5_13
  linear_combination hr

theorem publicBatchWrapper2_f93 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 59) = a (.wire 1 71) * a (.virt 46) := by
  have c321 := (publicBatchWrapper2_copies10 a h).2.1
  have c322 := (publicBatchWrapper2_copies10 a h).2.2.1
  have c323 := (publicBatchWrapper2_copies10 a h).2.2.2.1
  have e_5_14 := arithEq_of_rows h (i := 14) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_14
  simp only [← c321, ← c322, ← c323] at e_5_14
  have hr := e_5_14
  linear_combination hr

theorem publicBatchWrapper2_f94 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 63) = a (.wire 1 71) * a (.virt 47) := by
  have c324 := (publicBatchWrapper2_copies10 a h).2.2.2.2.1
  have c325 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.1
  have c326 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.1
  have e_5_15 := arithEq_of_rows h (i := 15) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_15
  simp only [← c324, ← c325, ← c326] at e_5_15
  have hr := e_5_15
  linear_combination hr

theorem publicBatchWrapper2_f95 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 67) = a (.wire 1 35) * a (.virt 18) := by
  have c327 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.1
  have c328 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.1
  have c329 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.1
  have e_5_16 := arithEq_of_rows h (i := 16) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_16
  simp only [← c327, ← c328, ← c329] at e_5_16
  have hr := e_5_16
  linear_combination hr

theorem publicBatchWrapper2_f96 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 71) = a (.wire 1 35) * a (.virt 19) := by
  have c330 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.1
  have c331 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c332 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_5_17 := arithEq_of_rows h (i := 17) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_17
  simp only [← c330, ← c331, ← c332] at e_5_17
  have hr := e_5_17
  linear_combination hr

theorem publicBatchWrapper2_f97 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 75) = a (.wire 1 35) * a (.virt 20) := by
  have c333 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c334 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c335 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_5_18 := arithEq_of_rows h (i := 18) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_18
  simp only [← c333, ← c334, ← c335] at e_5_18
  have hr := e_5_18
  linear_combination hr

theorem publicBatchWrapper2_f98 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 5 79) = a (.wire 1 35) * a (.virt 21) := by
  have c336 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c337 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c338 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_5_19 := arithEq_of_rows h (i := 19) publicBatchWrapper2_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_19
  simp only [← c336, ← c337, ← c338] at e_5_19
  have hr := e_5_19
  linear_combination hr

theorem publicBatchWrapper2_f99 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 6 3) = a (.wire 1 35) * a (.virt 22) := by
  have c339 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c340 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c341 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_0 := arithEq_of_rows h (i := 0) publicBatchWrapper2_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_0
  simp only [← c339, ← c340, ← c341] at e_6_0
  have hr := e_6_0
  linear_combination hr

theorem publicBatchWrapper2_f100 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 6 7) = a (.wire 1 35) * a (.virt 23) := by
  have c342 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c343 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c344 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_1 := arithEq_of_rows h (i := 1) publicBatchWrapper2_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_1
  simp only [← c342, ← c343, ← c344] at e_6_1
  have hr := e_6_1
  linear_combination hr

theorem publicBatchWrapper2_f101 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 6 11) = a (.wire 1 35) * a (.virt 24) := by
  have c345 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c346 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c347 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_2 := arithEq_of_rows h (i := 2) publicBatchWrapper2_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_2
  simp only [← c345, ← c346, ← c347] at e_6_2
  have hr := e_6_2
  linear_combination hr

theorem publicBatchWrapper2_f102 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 6 15) = a (.wire 1 35) * a (.virt 25) := by
  have c348 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c349 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c350 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_3 := arithEq_of_rows h (i := 3) publicBatchWrapper2_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_3
  simp only [← c348, ← c349, ← c350] at e_6_3
  have hr := e_6_3
  linear_combination hr

theorem publicBatchWrapper2_f103 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 6 19) = a (.wire 1 71) * a (.virt 48) := by
  have c351 := (publicBatchWrapper2_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c352 := (publicBatchWrapper2_copies11 a h).1
  have c353 := (publicBatchWrapper2_copies11 a h).2.1
  have e_6_4 := arithEq_of_rows h (i := 4) publicBatchWrapper2_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_4
  simp only [← c351, ← c352, ← c353] at e_6_4
  have hr := e_6_4
  linear_combination hr

theorem publicBatchWrapper2_f104 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 6 23) = a (.wire 1 71) * a (.virt 49) := by
  have c354 := (publicBatchWrapper2_copies11 a h).2.2.1
  have c355 := (publicBatchWrapper2_copies11 a h).2.2.2.1
  have c356 := (publicBatchWrapper2_copies11 a h).2.2.2.2.1
  have e_6_5 := arithEq_of_rows h (i := 5) publicBatchWrapper2_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_5
  simp only [← c354, ← c355, ← c356] at e_6_5
  have hr := e_6_5
  linear_combination hr

theorem publicBatchWrapper2_f105 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 6 27) = a (.wire 1 71) * a (.virt 50) := by
  have c357 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.1
  have c358 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.1
  have c359 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.1
  have e_6_6 := arithEq_of_rows h (i := 6) publicBatchWrapper2_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_6
  simp only [← c357, ← c358, ← c359] at e_6_6
  have hr := e_6_6
  linear_combination hr

theorem publicBatchWrapper2_f106 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 6 31) = a (.wire 1 71) * a (.virt 51) := by
  have c360 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.1
  have c361 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.1
  have c362 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_6_7 := arithEq_of_rows h (i := 7) publicBatchWrapper2_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_7
  simp only [← c360, ← c361, ← c362] at e_6_7
  have hr := e_6_7
  linear_combination hr

theorem publicBatchWrapper2_f107 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 6 35) = a (.wire 1 71) * a (.virt 52) := by
  have c363 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c364 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c365 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_8 := arithEq_of_rows h (i := 8) publicBatchWrapper2_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_8
  simp only [← c363, ← c364, ← c365] at e_6_8
  have hr := e_6_8
  linear_combination hr

theorem publicBatchWrapper2_f108 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 6 39) = a (.wire 1 71) * a (.virt 53) := by
  have c366 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c367 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c368 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_9 := arithEq_of_rows h (i := 9) publicBatchWrapper2_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_9
  simp only [← c366, ← c367, ← c368] at e_6_9
  have hr := e_6_9
  linear_combination hr

theorem publicBatchWrapper2_f109 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 6 43) = a (.wire 1 71) * a (.virt 54) := by
  have c369 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c370 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c371 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_10 := arithEq_of_rows h (i := 10) publicBatchWrapper2_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_10
  simp only [← c369, ← c370, ← c371] at e_6_10
  have hr := e_6_10
  linear_combination hr

theorem publicBatchWrapper2_f110 (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    a (.wire 6 47) = a (.wire 1 71) * a (.virt 55) := by
  have c372 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c373 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c374 := (publicBatchWrapper2_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_6_11 := arithEq_of_rows h (i := 11) publicBatchWrapper2_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_11
  simp only [← c372, ← c373, ← c374] at e_6_11
  have hr := e_6_11
  linear_combination hr

set_option maxHeartbeats 4000000 in
/-- Every satisfying assignment of `publicBatchWrapper2` has the meaning of each recorded gadget call. Generated at gadget-call granularity; see `gadget.rs`. -/
theorem publicBatchWrapper2_decode (a : Assignment p) (h : Satisfies (publicBatchWrapper2 p) a) :
    (a (.virt 0) = a (.virt 29) ∧
    a (.virt 30) = a (.virt 29) ∧
    IsEqual (a (.virt 3)) (a (.virt 26)) (a (.virt 67)) (a (.virt 68)) ∧
    IsEqual (a (.virt 4)) (a (.virt 26)) (a (.virt 69)) (a (.virt 70)) ∧
    IsEqual (a (.virt 5)) (a (.virt 26)) (a (.virt 71)) (a (.virt 72)) ∧
    IsEqual (a (.virt 6)) (a (.virt 26)) (a (.virt 73)) (a (.virt 74)) ∧
    a (.wire 2 3) = band (a (.virt 67)) (a (.virt 69)) ∧
    a (.wire 2 7) = band (a (.virt 71)) (a (.virt 73)) ∧
    a (.wire 2 11) = band (a (.wire 2 3)) (a (.wire 2 7)) ∧
    a (.wire 1 35) = bnot (a (.wire 2 11)) ∧
    IsEqual (a (.virt 33)) (a (.virt 26)) (a (.virt 75)) (a (.virt 76)) ∧
    IsEqual (a (.virt 34)) (a (.virt 26)) (a (.virt 77)) (a (.virt 78)) ∧
    IsEqual (a (.virt 35)) (a (.virt 26)) (a (.virt 79)) (a (.virt 80)) ∧
    IsEqual (a (.virt 36)) (a (.virt 26)) (a (.virt 81)) (a (.virt 82)) ∧
    a (.wire 2 47) = band (a (.virt 75)) (a (.virt 77)) ∧
    a (.wire 2 51) = band (a (.virt 79)) (a (.virt 81)) ∧
    a (.wire 2 55) = band (a (.wire 2 47)) (a (.wire 2 51)) ∧
    a (.wire 1 71) = bnot (a (.wire 2 55)) ∧
    a (.wire 1 75) = a (.virt 1) - a (.virt 60) ∧
    a (.wire 2 59) = a (.wire 1 35) * a (.wire 1 75) ∧
    a (.wire 2 59) = a (.virt 26) ∧
    a (.wire 1 79) = a (.virt 2) - a (.virt 61) ∧
    a (.wire 2 63) = a (.wire 1 35) * a (.wire 1 79) ∧
    a (.wire 2 63) = a (.virt 26) ∧
    a (.wire 3 3) = a (.virt 3) - a (.virt 62) ∧
    a (.wire 2 67) = a (.wire 1 35) * a (.wire 3 3) ∧
    a (.wire 2 67) = a (.virt 26) ∧
    a (.wire 3 7) = a (.virt 4) - a (.virt 63) ∧
    a (.wire 2 71) = a (.wire 1 35) * a (.wire 3 7) ∧
    a (.wire 2 71) = a (.virt 26) ∧
    a (.wire 3 11) = a (.virt 5) - a (.virt 64) ∧
    a (.wire 2 75) = a (.wire 1 35) * a (.wire 3 11)) ∧
    (a (.wire 2 75) = a (.virt 26) ∧
    a (.wire 3 15) = a (.virt 6) - a (.virt 65) ∧
    a (.wire 2 79) = a (.wire 1 35) * a (.wire 3 15) ∧
    a (.wire 2 79) = a (.virt 26) ∧
    a (.wire 3 19) = a (.virt 7) - a (.virt 66) ∧
    a (.wire 4 3) = a (.wire 1 35) * a (.wire 3 19) ∧
    a (.wire 4 3) = a (.virt 26) ∧
    a (.wire 3 23) = a (.virt 31) - a (.virt 60) ∧
    a (.wire 4 7) = a (.wire 1 71) * a (.wire 3 23) ∧
    a (.wire 4 7) = a (.virt 26) ∧
    a (.wire 3 27) = a (.virt 32) - a (.virt 61) ∧
    a (.wire 4 11) = a (.wire 1 71) * a (.wire 3 27) ∧
    a (.wire 4 11) = a (.virt 26) ∧
    a (.wire 3 31) = a (.virt 33) - a (.virt 62) ∧
    a (.wire 4 15) = a (.wire 1 71) * a (.wire 3 31) ∧
    a (.wire 4 15) = a (.virt 26) ∧
    a (.wire 3 35) = a (.virt 34) - a (.virt 63) ∧
    a (.wire 4 19) = a (.wire 1 71) * a (.wire 3 35) ∧
    a (.wire 4 19) = a (.virt 26) ∧
    a (.wire 3 39) = a (.virt 35) - a (.virt 64) ∧
    a (.wire 4 23) = a (.wire 1 71) * a (.wire 3 39) ∧
    a (.wire 4 23) = a (.virt 26) ∧
    a (.wire 3 43) = a (.virt 36) - a (.virt 65) ∧
    a (.wire 4 27) = a (.wire 1 71) * a (.wire 3 43) ∧
    a (.wire 4 27) = a (.virt 26) ∧
    a (.wire 3 47) = a (.virt 37) - a (.virt 66) ∧
    a (.wire 4 31) = a (.wire 1 71) * a (.wire 3 47) ∧
    a (.wire 4 31) = a (.virt 26) ∧
    a (.wire 4 35) = band (a (.wire 2 11)) (a (.wire 2 55)) ∧
    a (.wire 4 39) = a (.wire 4 35) * a (.virt 60) ∧
    a (.wire 4 39) = a (.virt 26) ∧
    a (.wire 4 43) = a (.wire 4 35) * a (.virt 61)) ∧
    (a (.wire 4 43) = a (.virt 26) ∧
    a (.wire 4 47) = a (.wire 4 35) * a (.virt 62) ∧
    a (.wire 4 47) = a (.virt 26) ∧
    a (.wire 4 51) = a (.wire 4 35) * a (.virt 63) ∧
    a (.wire 4 51) = a (.virt 26) ∧
    a (.wire 4 55) = a (.wire 4 35) * a (.virt 64) ∧
    a (.wire 4 55) = a (.virt 26) ∧
    a (.wire 4 59) = a (.wire 4 35) * a (.virt 65) ∧
    a (.wire 4 59) = a (.virt 26) ∧
    a (.wire 4 63) = a (.wire 4 35) * a (.virt 66) ∧
    a (.wire 4 63) = a (.virt 26) ∧
    a (.wire 4 67) = a (.wire 1 35) * a (.virt 8) ∧
    a (.wire 4 71) = a (.wire 1 35) * a (.virt 9) ∧
    a (.wire 4 75) = a (.wire 1 35) * a (.virt 10) ∧
    a (.wire 4 79) = a (.wire 1 35) * a (.virt 11) ∧
    a (.wire 5 3) = a (.wire 1 35) * a (.virt 12) ∧
    a (.wire 5 7) = a (.wire 1 35) * a (.virt 13) ∧
    a (.wire 5 11) = a (.wire 1 35) * a (.virt 14) ∧
    a (.wire 5 15) = a (.wire 1 35) * a (.virt 15) ∧
    a (.wire 5 19) = a (.wire 1 35) * a (.virt 16) ∧
    a (.wire 5 23) = a (.wire 1 35) * a (.virt 17) ∧
    a (.wire 5 27) = a (.wire 1 71) * a (.virt 38) ∧
    a (.wire 5 31) = a (.wire 1 71) * a (.virt 39) ∧
    a (.wire 5 35) = a (.wire 1 71) * a (.virt 40) ∧
    a (.wire 5 39) = a (.wire 1 71) * a (.virt 41) ∧
    a (.wire 5 43) = a (.wire 1 71) * a (.virt 42) ∧
    a (.wire 5 47) = a (.wire 1 71) * a (.virt 43) ∧
    a (.wire 5 51) = a (.wire 1 71) * a (.virt 44) ∧
    a (.wire 5 55) = a (.wire 1 71) * a (.virt 45) ∧
    a (.wire 5 59) = a (.wire 1 71) * a (.virt 46) ∧
    a (.wire 5 63) = a (.wire 1 71) * a (.virt 47) ∧
    a (.wire 5 67) = a (.wire 1 35) * a (.virt 18)) ∧
    (a (.wire 5 71) = a (.wire 1 35) * a (.virt 19) ∧
    a (.wire 5 75) = a (.wire 1 35) * a (.virt 20) ∧
    a (.wire 5 79) = a (.wire 1 35) * a (.virt 21) ∧
    a (.wire 6 3) = a (.wire 1 35) * a (.virt 22) ∧
    a (.wire 6 7) = a (.wire 1 35) * a (.virt 23) ∧
    a (.wire 6 11) = a (.wire 1 35) * a (.virt 24) ∧
    a (.wire 6 15) = a (.wire 1 35) * a (.virt 25) ∧
    a (.wire 6 19) = a (.wire 1 71) * a (.virt 48) ∧
    a (.wire 6 23) = a (.wire 1 71) * a (.virt 49) ∧
    a (.wire 6 27) = a (.wire 1 71) * a (.virt 50) ∧
    a (.wire 6 31) = a (.wire 1 71) * a (.virt 51) ∧
    a (.wire 6 35) = a (.wire 1 71) * a (.virt 52) ∧
    a (.wire 6 39) = a (.wire 1 71) * a (.virt 53) ∧
    a (.wire 6 43) = a (.wire 1 71) * a (.virt 54) ∧
    a (.wire 6 47) = a (.wire 1 71) * a (.virt 55)) :=
  ⟨⟨publicBatchWrapper2_f0 a h, publicBatchWrapper2_f1 a h, publicBatchWrapper2_f2 a h, publicBatchWrapper2_f3 a h, publicBatchWrapper2_f4 a h, publicBatchWrapper2_f5 a h, publicBatchWrapper2_f6 a h, publicBatchWrapper2_f7 a h, publicBatchWrapper2_f8 a h, publicBatchWrapper2_f9 a h, publicBatchWrapper2_f10 a h, publicBatchWrapper2_f11 a h, publicBatchWrapper2_f12 a h, publicBatchWrapper2_f13 a h, publicBatchWrapper2_f14 a h, publicBatchWrapper2_f15 a h, publicBatchWrapper2_f16 a h, publicBatchWrapper2_f17 a h, publicBatchWrapper2_f18 a h, publicBatchWrapper2_f19 a h, publicBatchWrapper2_f20 a h, publicBatchWrapper2_f21 a h, publicBatchWrapper2_f22 a h, publicBatchWrapper2_f23 a h, publicBatchWrapper2_f24 a h, publicBatchWrapper2_f25 a h, publicBatchWrapper2_f26 a h, publicBatchWrapper2_f27 a h, publicBatchWrapper2_f28 a h, publicBatchWrapper2_f29 a h, publicBatchWrapper2_f30 a h, publicBatchWrapper2_f31 a h⟩, ⟨publicBatchWrapper2_f32 a h, publicBatchWrapper2_f33 a h, publicBatchWrapper2_f34 a h, publicBatchWrapper2_f35 a h, publicBatchWrapper2_f36 a h, publicBatchWrapper2_f37 a h, publicBatchWrapper2_f38 a h, publicBatchWrapper2_f39 a h, publicBatchWrapper2_f40 a h, publicBatchWrapper2_f41 a h, publicBatchWrapper2_f42 a h, publicBatchWrapper2_f43 a h, publicBatchWrapper2_f44 a h, publicBatchWrapper2_f45 a h, publicBatchWrapper2_f46 a h, publicBatchWrapper2_f47 a h, publicBatchWrapper2_f48 a h, publicBatchWrapper2_f49 a h, publicBatchWrapper2_f50 a h, publicBatchWrapper2_f51 a h, publicBatchWrapper2_f52 a h, publicBatchWrapper2_f53 a h, publicBatchWrapper2_f54 a h, publicBatchWrapper2_f55 a h, publicBatchWrapper2_f56 a h, publicBatchWrapper2_f57 a h, publicBatchWrapper2_f58 a h, publicBatchWrapper2_f59 a h, publicBatchWrapper2_f60 a h, publicBatchWrapper2_f61 a h, publicBatchWrapper2_f62 a h, publicBatchWrapper2_f63 a h⟩, ⟨publicBatchWrapper2_f64 a h, publicBatchWrapper2_f65 a h, publicBatchWrapper2_f66 a h, publicBatchWrapper2_f67 a h, publicBatchWrapper2_f68 a h, publicBatchWrapper2_f69 a h, publicBatchWrapper2_f70 a h, publicBatchWrapper2_f71 a h, publicBatchWrapper2_f72 a h, publicBatchWrapper2_f73 a h, publicBatchWrapper2_f74 a h, publicBatchWrapper2_f75 a h, publicBatchWrapper2_f76 a h, publicBatchWrapper2_f77 a h, publicBatchWrapper2_f78 a h, publicBatchWrapper2_f79 a h, publicBatchWrapper2_f80 a h, publicBatchWrapper2_f81 a h, publicBatchWrapper2_f82 a h, publicBatchWrapper2_f83 a h, publicBatchWrapper2_f84 a h, publicBatchWrapper2_f85 a h, publicBatchWrapper2_f86 a h, publicBatchWrapper2_f87 a h, publicBatchWrapper2_f88 a h, publicBatchWrapper2_f89 a h, publicBatchWrapper2_f90 a h, publicBatchWrapper2_f91 a h, publicBatchWrapper2_f92 a h, publicBatchWrapper2_f93 a h, publicBatchWrapper2_f94 a h, publicBatchWrapper2_f95 a h⟩, ⟨publicBatchWrapper2_f96 a h, publicBatchWrapper2_f97 a h, publicBatchWrapper2_f98 a h, publicBatchWrapper2_f99 a h, publicBatchWrapper2_f100 a h, publicBatchWrapper2_f101 a h, publicBatchWrapper2_f102 a h, publicBatchWrapper2_f103 a h, publicBatchWrapper2_f104 a h, publicBatchWrapper2_f105 a h, publicBatchWrapper2_f106 a h, publicBatchWrapper2_f107 a h, publicBatchWrapper2_f108 a h, publicBatchWrapper2_f109 a h, publicBatchWrapper2_f110 a h⟩⟩

end Plonky2Spec.Generated
