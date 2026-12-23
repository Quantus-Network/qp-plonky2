/-
  AUTO-GENERATED — do not edit by hand.

  Produced by `qp-plonky2-constraint-exporter` (`gadget.rs`) from the `n_inner = 4` public-batch wrapper trace
  (`qp-zk-circuits/formal/traces/public_batch_wrapper_n4.json`, recorded by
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

/-- `publicBatchWrapper4.copies`, items `0..32`. -/
noncomputable def publicBatchWrapper4.copies0 : List (Target × Target) := [
    (.virt 0, .virt 28),
    (.virt 30, .virt 28),
    (.virt 56, .virt 28),
    (.virt 82, .virt 28),
    (.virt 27, .wire 1 0),
    (.virt 27, .wire 1 1),
    (.virt 119, .wire 1 2),
    (.virt 119, .wire 0 16),
    (.virt 3, .wire 0 17),
    (.virt 119, .wire 0 18),
    (.virt 3, .wire 0 20),
    (.virt 120, .wire 0 21),
    (.virt 3, .wire 0 22),
    (.wire 0 23, .wire 1 4),
    (.virt 27, .wire 1 5),
    (.wire 1 3, .wire 1 6),
    (.wire 0 19, .virt 26),
    (.wire 1 7, .virt 26),
    (.virt 27, .wire 1 8),
    (.virt 27, .wire 1 9),
    (.virt 121, .wire 1 10),
    (.virt 121, .wire 0 24),
    (.virt 4, .wire 0 25),
    (.virt 121, .wire 0 26),
    (.virt 4, .wire 0 28),
    (.virt 122, .wire 0 29),
    (.virt 4, .wire 0 30),
    (.wire 0 31, .wire 1 12),
    (.virt 27, .wire 1 13),
    (.wire 1 11, .wire 1 14),
    (.wire 0 27, .virt 26),
    (.wire 1 15, .virt 26)
  ]

/-- `publicBatchWrapper4.copies`, items `32..64`. -/
noncomputable def publicBatchWrapper4.copies1 : List (Target × Target) := [
    (.virt 27, .wire 1 16),
    (.virt 27, .wire 1 17),
    (.virt 123, .wire 1 18),
    (.virt 123, .wire 0 32),
    (.virt 5, .wire 0 33),
    (.virt 123, .wire 0 34),
    (.virt 5, .wire 0 36),
    (.virt 124, .wire 0 37),
    (.virt 5, .wire 0 38),
    (.wire 0 39, .wire 1 20),
    (.virt 27, .wire 1 21),
    (.wire 1 19, .wire 1 22),
    (.wire 0 35, .virt 26),
    (.wire 1 23, .virt 26),
    (.virt 27, .wire 1 24),
    (.virt 27, .wire 1 25),
    (.virt 125, .wire 1 26),
    (.virt 125, .wire 0 40),
    (.virt 6, .wire 0 41),
    (.virt 125, .wire 0 42),
    (.virt 6, .wire 0 44),
    (.virt 126, .wire 0 45),
    (.virt 6, .wire 0 46),
    (.wire 0 47, .wire 1 28),
    (.virt 27, .wire 1 29),
    (.wire 1 27, .wire 1 30),
    (.wire 0 43, .virt 26),
    (.wire 1 31, .virt 26),
    (.virt 119, .wire 0 48),
    (.virt 121, .wire 0 49),
    (.virt 119, .wire 0 50),
    (.virt 123, .wire 0 52)
  ]

/-- `publicBatchWrapper4.copies`, items `64..96`. -/
noncomputable def publicBatchWrapper4.copies2 : List (Target × Target) := [
    (.virt 125, .wire 0 53),
    (.virt 123, .wire 0 54),
    (.wire 0 51, .wire 0 56),
    (.wire 0 55, .wire 0 57),
    (.wire 0 51, .wire 0 58),
    (.virt 27, .wire 1 32),
    (.virt 27, .wire 1 33),
    (.wire 0 59, .wire 1 34),
    (.virt 27, .wire 1 36),
    (.virt 27, .wire 1 37),
    (.virt 127, .wire 1 38),
    (.virt 127, .wire 0 60),
    (.virt 33, .wire 0 61),
    (.virt 127, .wire 0 62),
    (.virt 33, .wire 0 64),
    (.virt 128, .wire 0 65),
    (.virt 33, .wire 0 66),
    (.wire 0 67, .wire 1 40),
    (.virt 27, .wire 1 41),
    (.wire 1 39, .wire 1 42),
    (.wire 0 63, .virt 26),
    (.wire 1 43, .virt 26),
    (.virt 27, .wire 1 44),
    (.virt 27, .wire 1 45),
    (.virt 129, .wire 1 46),
    (.virt 129, .wire 0 68),
    (.virt 34, .wire 0 69),
    (.virt 129, .wire 0 70),
    (.virt 34, .wire 0 72),
    (.virt 130, .wire 0 73),
    (.virt 34, .wire 0 74),
    (.wire 0 75, .wire 1 48)
  ]

/-- `publicBatchWrapper4.copies`, items `96..128`. -/
noncomputable def publicBatchWrapper4.copies3 : List (Target × Target) := [
    (.virt 27, .wire 1 49),
    (.wire 1 47, .wire 1 50),
    (.wire 0 71, .virt 26),
    (.wire 1 51, .virt 26),
    (.virt 27, .wire 1 52),
    (.virt 27, .wire 1 53),
    (.virt 131, .wire 1 54),
    (.virt 131, .wire 0 76),
    (.virt 35, .wire 0 77),
    (.virt 131, .wire 0 78),
    (.virt 35, .wire 2 0),
    (.virt 132, .wire 2 1),
    (.virt 35, .wire 2 2),
    (.wire 2 3, .wire 1 56),
    (.virt 27, .wire 1 57),
    (.wire 1 55, .wire 1 58),
    (.wire 0 79, .virt 26),
    (.wire 1 59, .virt 26),
    (.virt 27, .wire 1 60),
    (.virt 27, .wire 1 61),
    (.virt 133, .wire 1 62),
    (.virt 133, .wire 2 4),
    (.virt 36, .wire 2 5),
    (.virt 133, .wire 2 6),
    (.virt 36, .wire 2 8),
    (.virt 134, .wire 2 9),
    (.virt 36, .wire 2 10),
    (.wire 2 11, .wire 1 64),
    (.virt 27, .wire 1 65),
    (.wire 1 63, .wire 1 66),
    (.wire 2 7, .virt 26),
    (.wire 1 67, .virt 26)
  ]

/-- `publicBatchWrapper4.copies`, items `128..160`. -/
noncomputable def publicBatchWrapper4.copies4 : List (Target × Target) := [
    (.virt 127, .wire 2 12),
    (.virt 129, .wire 2 13),
    (.virt 127, .wire 2 14),
    (.virt 131, .wire 2 16),
    (.virt 133, .wire 2 17),
    (.virt 131, .wire 2 18),
    (.wire 2 15, .wire 2 20),
    (.wire 2 19, .wire 2 21),
    (.wire 2 15, .wire 2 22),
    (.virt 27, .wire 1 68),
    (.virt 27, .wire 1 69),
    (.wire 2 23, .wire 1 70),
    (.virt 27, .wire 1 72),
    (.virt 27, .wire 1 73),
    (.virt 135, .wire 1 74),
    (.virt 135, .wire 2 24),
    (.virt 59, .wire 2 25),
    (.virt 135, .wire 2 26),
    (.virt 59, .wire 2 28),
    (.virt 136, .wire 2 29),
    (.virt 59, .wire 2 30),
    (.wire 2 31, .wire 1 76),
    (.virt 27, .wire 1 77),
    (.wire 1 75, .wire 1 78),
    (.wire 2 27, .virt 26),
    (.wire 1 79, .virt 26),
    (.virt 27, .wire 3 0),
    (.virt 27, .wire 3 1),
    (.virt 137, .wire 3 2),
    (.virt 137, .wire 2 32),
    (.virt 60, .wire 2 33),
    (.virt 137, .wire 2 34)
  ]

/-- `publicBatchWrapper4.copies`, items `160..192`. -/
noncomputable def publicBatchWrapper4.copies5 : List (Target × Target) := [
    (.virt 60, .wire 2 36),
    (.virt 138, .wire 2 37),
    (.virt 60, .wire 2 38),
    (.wire 2 39, .wire 3 4),
    (.virt 27, .wire 3 5),
    (.wire 3 3, .wire 3 6),
    (.wire 2 35, .virt 26),
    (.wire 3 7, .virt 26),
    (.virt 27, .wire 3 8),
    (.virt 27, .wire 3 9),
    (.virt 139, .wire 3 10),
    (.virt 139, .wire 2 40),
    (.virt 61, .wire 2 41),
    (.virt 139, .wire 2 42),
    (.virt 61, .wire 2 44),
    (.virt 140, .wire 2 45),
    (.virt 61, .wire 2 46),
    (.wire 2 47, .wire 3 12),
    (.virt 27, .wire 3 13),
    (.wire 3 11, .wire 3 14),
    (.wire 2 43, .virt 26),
    (.wire 3 15, .virt 26),
    (.virt 27, .wire 3 16),
    (.virt 27, .wire 3 17),
    (.virt 141, .wire 3 18),
    (.virt 141, .wire 2 48),
    (.virt 62, .wire 2 49),
    (.virt 141, .wire 2 50),
    (.virt 62, .wire 2 52),
    (.virt 142, .wire 2 53),
    (.virt 62, .wire 2 54),
    (.wire 2 55, .wire 3 20)
  ]

/-- `publicBatchWrapper4.copies`, items `192..224`. -/
noncomputable def publicBatchWrapper4.copies6 : List (Target × Target) := [
    (.virt 27, .wire 3 21),
    (.wire 3 19, .wire 3 22),
    (.wire 2 51, .virt 26),
    (.wire 3 23, .virt 26),
    (.virt 135, .wire 2 56),
    (.virt 137, .wire 2 57),
    (.virt 135, .wire 2 58),
    (.virt 139, .wire 2 60),
    (.virt 141, .wire 2 61),
    (.virt 139, .wire 2 62),
    (.wire 2 59, .wire 2 64),
    (.wire 2 63, .wire 2 65),
    (.wire 2 59, .wire 2 66),
    (.virt 27, .wire 3 24),
    (.virt 27, .wire 3 25),
    (.wire 2 67, .wire 3 26),
    (.virt 27, .wire 3 28),
    (.virt 27, .wire 3 29),
    (.virt 143, .wire 3 30),
    (.virt 143, .wire 2 68),
    (.virt 85, .wire 2 69),
    (.virt 143, .wire 2 70),
    (.virt 85, .wire 2 72),
    (.virt 144, .wire 2 73),
    (.virt 85, .wire 2 74),
    (.wire 2 75, .wire 3 32),
    (.virt 27, .wire 3 33),
    (.wire 3 31, .wire 3 34),
    (.wire 2 71, .virt 26),
    (.wire 3 35, .virt 26),
    (.virt 27, .wire 3 36),
    (.virt 27, .wire 3 37)
  ]

/-- `publicBatchWrapper4.copies`, items `224..256`. -/
noncomputable def publicBatchWrapper4.copies7 : List (Target × Target) := [
    (.virt 145, .wire 3 38),
    (.virt 145, .wire 2 76),
    (.virt 86, .wire 2 77),
    (.virt 145, .wire 2 78),
    (.virt 86, .wire 4 0),
    (.virt 146, .wire 4 1),
    (.virt 86, .wire 4 2),
    (.wire 4 3, .wire 3 40),
    (.virt 27, .wire 3 41),
    (.wire 3 39, .wire 3 42),
    (.wire 2 79, .virt 26),
    (.wire 3 43, .virt 26),
    (.virt 27, .wire 3 44),
    (.virt 27, .wire 3 45),
    (.virt 147, .wire 3 46),
    (.virt 147, .wire 4 4),
    (.virt 87, .wire 4 5),
    (.virt 147, .wire 4 6),
    (.virt 87, .wire 4 8),
    (.virt 148, .wire 4 9),
    (.virt 87, .wire 4 10),
    (.wire 4 11, .wire 3 48),
    (.virt 27, .wire 3 49),
    (.wire 3 47, .wire 3 50),
    (.wire 4 7, .virt 26),
    (.wire 3 51, .virt 26),
    (.virt 27, .wire 3 52),
    (.virt 27, .wire 3 53),
    (.virt 149, .wire 3 54),
    (.virt 149, .wire 4 12),
    (.virt 88, .wire 4 13),
    (.virt 149, .wire 4 14)
  ]

/-- `publicBatchWrapper4.copies`, items `256..288`. -/
noncomputable def publicBatchWrapper4.copies8 : List (Target × Target) := [
    (.virt 88, .wire 4 16),
    (.virt 150, .wire 4 17),
    (.virt 88, .wire 4 18),
    (.wire 4 19, .wire 3 56),
    (.virt 27, .wire 3 57),
    (.wire 3 55, .wire 3 58),
    (.wire 4 15, .virt 26),
    (.wire 3 59, .virt 26),
    (.virt 143, .wire 4 20),
    (.virt 145, .wire 4 21),
    (.virt 143, .wire 4 22),
    (.virt 147, .wire 4 24),
    (.virt 149, .wire 4 25),
    (.virt 147, .wire 4 26),
    (.wire 4 23, .wire 4 28),
    (.wire 4 27, .wire 4 29),
    (.wire 4 23, .wire 4 30),
    (.virt 27, .wire 3 60),
    (.virt 27, .wire 3 61),
    (.wire 4 31, .wire 3 62),
    (.virt 1, .wire 3 64),
    (.virt 27, .wire 3 65),
    (.virt 112, .wire 3 66),
    (.wire 1 35, .wire 4 32),
    (.wire 3 67, .wire 4 33),
    (.wire 1 35, .wire 4 34),
    (.wire 4 35, .virt 26),
    (.virt 2, .wire 3 68),
    (.virt 27, .wire 3 69),
    (.virt 113, .wire 3 70),
    (.wire 1 35, .wire 4 36),
    (.wire 3 71, .wire 4 37)
  ]

/-- `publicBatchWrapper4.copies`, items `288..320`. -/
noncomputable def publicBatchWrapper4.copies9 : List (Target × Target) := [
    (.wire 1 35, .wire 4 38),
    (.wire 4 39, .virt 26),
    (.virt 3, .wire 3 72),
    (.virt 27, .wire 3 73),
    (.virt 114, .wire 3 74),
    (.wire 1 35, .wire 4 40),
    (.wire 3 75, .wire 4 41),
    (.wire 1 35, .wire 4 42),
    (.wire 4 43, .virt 26),
    (.virt 4, .wire 3 76),
    (.virt 27, .wire 3 77),
    (.virt 115, .wire 3 78),
    (.wire 1 35, .wire 4 44),
    (.wire 3 79, .wire 4 45),
    (.wire 1 35, .wire 4 46),
    (.wire 4 47, .virt 26),
    (.virt 5, .wire 5 0),
    (.virt 27, .wire 5 1),
    (.virt 116, .wire 5 2),
    (.wire 1 35, .wire 4 48),
    (.wire 5 3, .wire 4 49),
    (.wire 1 35, .wire 4 50),
    (.wire 4 51, .virt 26),
    (.virt 6, .wire 5 4),
    (.virt 27, .wire 5 5),
    (.virt 117, .wire 5 6),
    (.wire 1 35, .wire 4 52),
    (.wire 5 7, .wire 4 53),
    (.wire 1 35, .wire 4 54),
    (.wire 4 55, .virt 26),
    (.virt 7, .wire 5 8),
    (.virt 27, .wire 5 9)
  ]

/-- `publicBatchWrapper4.copies`, items `320..352`. -/
noncomputable def publicBatchWrapper4.copies10 : List (Target × Target) := [
    (.virt 118, .wire 5 10),
    (.wire 1 35, .wire 4 56),
    (.wire 5 11, .wire 4 57),
    (.wire 1 35, .wire 4 58),
    (.wire 4 59, .virt 26),
    (.virt 31, .wire 5 12),
    (.virt 27, .wire 5 13),
    (.virt 112, .wire 5 14),
    (.wire 1 71, .wire 4 60),
    (.wire 5 15, .wire 4 61),
    (.wire 1 71, .wire 4 62),
    (.wire 4 63, .virt 26),
    (.virt 32, .wire 5 16),
    (.virt 27, .wire 5 17),
    (.virt 113, .wire 5 18),
    (.wire 1 71, .wire 4 64),
    (.wire 5 19, .wire 4 65),
    (.wire 1 71, .wire 4 66),
    (.wire 4 67, .virt 26),
    (.virt 33, .wire 5 20),
    (.virt 27, .wire 5 21),
    (.virt 114, .wire 5 22),
    (.wire 1 71, .wire 4 68),
    (.wire 5 23, .wire 4 69),
    (.wire 1 71, .wire 4 70),
    (.wire 4 71, .virt 26),
    (.virt 34, .wire 5 24),
    (.virt 27, .wire 5 25),
    (.virt 115, .wire 5 26),
    (.wire 1 71, .wire 4 72),
    (.wire 5 27, .wire 4 73),
    (.wire 1 71, .wire 4 74)
  ]

/-- `publicBatchWrapper4.copies`, items `352..384`. -/
noncomputable def publicBatchWrapper4.copies11 : List (Target × Target) := [
    (.wire 4 75, .virt 26),
    (.virt 35, .wire 5 28),
    (.virt 27, .wire 5 29),
    (.virt 116, .wire 5 30),
    (.wire 1 71, .wire 4 76),
    (.wire 5 31, .wire 4 77),
    (.wire 1 71, .wire 4 78),
    (.wire 4 79, .virt 26),
    (.virt 36, .wire 5 32),
    (.virt 27, .wire 5 33),
    (.virt 117, .wire 5 34),
    (.wire 1 71, .wire 6 0),
    (.wire 5 35, .wire 6 1),
    (.wire 1 71, .wire 6 2),
    (.wire 6 3, .virt 26),
    (.virt 37, .wire 5 36),
    (.virt 27, .wire 5 37),
    (.virt 118, .wire 5 38),
    (.wire 1 71, .wire 6 4),
    (.wire 5 39, .wire 6 5),
    (.wire 1 71, .wire 6 6),
    (.wire 6 7, .virt 26),
    (.virt 57, .wire 5 40),
    (.virt 27, .wire 5 41),
    (.virt 112, .wire 5 42),
    (.wire 3 27, .wire 6 8),
    (.wire 5 43, .wire 6 9),
    (.wire 3 27, .wire 6 10),
    (.wire 6 11, .virt 26),
    (.virt 58, .wire 5 44),
    (.virt 27, .wire 5 45),
    (.virt 113, .wire 5 46)
  ]

/-- `publicBatchWrapper4.copies`, items `384..416`. -/
noncomputable def publicBatchWrapper4.copies12 : List (Target × Target) := [
    (.wire 3 27, .wire 6 12),
    (.wire 5 47, .wire 6 13),
    (.wire 3 27, .wire 6 14),
    (.wire 6 15, .virt 26),
    (.virt 59, .wire 5 48),
    (.virt 27, .wire 5 49),
    (.virt 114, .wire 5 50),
    (.wire 3 27, .wire 6 16),
    (.wire 5 51, .wire 6 17),
    (.wire 3 27, .wire 6 18),
    (.wire 6 19, .virt 26),
    (.virt 60, .wire 5 52),
    (.virt 27, .wire 5 53),
    (.virt 115, .wire 5 54),
    (.wire 3 27, .wire 6 20),
    (.wire 5 55, .wire 6 21),
    (.wire 3 27, .wire 6 22),
    (.wire 6 23, .virt 26),
    (.virt 61, .wire 5 56),
    (.virt 27, .wire 5 57),
    (.virt 116, .wire 5 58),
    (.wire 3 27, .wire 6 24),
    (.wire 5 59, .wire 6 25),
    (.wire 3 27, .wire 6 26),
    (.wire 6 27, .virt 26),
    (.virt 62, .wire 5 60),
    (.virt 27, .wire 5 61),
    (.virt 117, .wire 5 62),
    (.wire 3 27, .wire 6 28),
    (.wire 5 63, .wire 6 29),
    (.wire 3 27, .wire 6 30),
    (.wire 6 31, .virt 26)
  ]

/-- `publicBatchWrapper4.copies`, items `416..448`. -/
noncomputable def publicBatchWrapper4.copies13 : List (Target × Target) := [
    (.virt 63, .wire 5 64),
    (.virt 27, .wire 5 65),
    (.virt 118, .wire 5 66),
    (.wire 3 27, .wire 6 32),
    (.wire 5 67, .wire 6 33),
    (.wire 3 27, .wire 6 34),
    (.wire 6 35, .virt 26),
    (.virt 83, .wire 5 68),
    (.virt 27, .wire 5 69),
    (.virt 112, .wire 5 70),
    (.wire 3 63, .wire 6 36),
    (.wire 5 71, .wire 6 37),
    (.wire 3 63, .wire 6 38),
    (.wire 6 39, .virt 26),
    (.virt 84, .wire 5 72),
    (.virt 27, .wire 5 73),
    (.virt 113, .wire 5 74),
    (.wire 3 63, .wire 6 40),
    (.wire 5 75, .wire 6 41),
    (.wire 3 63, .wire 6 42),
    (.wire 6 43, .virt 26),
    (.virt 85, .wire 5 76),
    (.virt 27, .wire 5 77),
    (.virt 114, .wire 5 78),
    (.wire 3 63, .wire 6 44),
    (.wire 5 79, .wire 6 45),
    (.wire 3 63, .wire 6 46),
    (.wire 6 47, .virt 26),
    (.virt 86, .wire 7 0),
    (.virt 27, .wire 7 1),
    (.virt 115, .wire 7 2),
    (.wire 3 63, .wire 6 48)
  ]

/-- `publicBatchWrapper4.copies`, items `448..480`. -/
noncomputable def publicBatchWrapper4.copies14 : List (Target × Target) := [
    (.wire 7 3, .wire 6 49),
    (.wire 3 63, .wire 6 50),
    (.wire 6 51, .virt 26),
    (.virt 87, .wire 7 4),
    (.virt 27, .wire 7 5),
    (.virt 116, .wire 7 6),
    (.wire 3 63, .wire 6 52),
    (.wire 7 7, .wire 6 53),
    (.wire 3 63, .wire 6 54),
    (.wire 6 55, .virt 26),
    (.virt 88, .wire 7 8),
    (.virt 27, .wire 7 9),
    (.virt 117, .wire 7 10),
    (.wire 3 63, .wire 6 56),
    (.wire 7 11, .wire 6 57),
    (.wire 3 63, .wire 6 58),
    (.wire 6 59, .virt 26),
    (.virt 89, .wire 7 12),
    (.virt 27, .wire 7 13),
    (.virt 118, .wire 7 14),
    (.wire 3 63, .wire 6 60),
    (.wire 7 15, .wire 6 61),
    (.wire 3 63, .wire 6 62),
    (.wire 6 63, .virt 26),
    (.wire 0 59, .wire 6 64),
    (.wire 2 23, .wire 6 65),
    (.wire 0 59, .wire 6 66),
    (.wire 6 67, .wire 6 68),
    (.wire 2 67, .wire 6 69),
    (.wire 6 67, .wire 6 70),
    (.wire 6 71, .wire 6 72),
    (.wire 4 31, .wire 6 73)
  ]

/-- `publicBatchWrapper4.copies`, items `480..512`. -/
noncomputable def publicBatchWrapper4.copies15 : List (Target × Target) := [
    (.wire 6 71, .wire 6 74),
    (.wire 6 75, .wire 6 76),
    (.virt 112, .wire 6 77),
    (.wire 6 75, .wire 6 78),
    (.wire 6 79, .virt 26),
    (.wire 6 75, .wire 8 0),
    (.virt 113, .wire 8 1),
    (.wire 6 75, .wire 8 2),
    (.wire 8 3, .virt 26),
    (.wire 6 75, .wire 8 4),
    (.virt 114, .wire 8 5),
    (.wire 6 75, .wire 8 6),
    (.wire 8 7, .virt 26),
    (.wire 6 75, .wire 8 8),
    (.virt 115, .wire 8 9),
    (.wire 6 75, .wire 8 10),
    (.wire 8 11, .virt 26),
    (.wire 6 75, .wire 8 12),
    (.virt 116, .wire 8 13),
    (.wire 6 75, .wire 8 14),
    (.wire 8 15, .virt 26),
    (.wire 6 75, .wire 8 16),
    (.virt 117, .wire 8 17),
    (.wire 6 75, .wire 8 18),
    (.wire 8 19, .virt 26),
    (.wire 6 75, .wire 8 20),
    (.virt 118, .wire 8 21),
    (.wire 6 75, .wire 8 22),
    (.wire 8 23, .virt 26),
    (.wire 1 35, .wire 8 24),
    (.virt 8, .wire 8 25),
    (.wire 1 35, .wire 8 26)
  ]

/-- `publicBatchWrapper4.copies`, items `512..544`. -/
noncomputable def publicBatchWrapper4.copies16 : List (Target × Target) := [
    (.wire 1 35, .wire 8 28),
    (.virt 9, .wire 8 29),
    (.wire 1 35, .wire 8 30),
    (.wire 1 35, .wire 8 32),
    (.virt 10, .wire 8 33),
    (.wire 1 35, .wire 8 34),
    (.wire 1 35, .wire 8 36),
    (.virt 11, .wire 8 37),
    (.wire 1 35, .wire 8 38),
    (.wire 1 35, .wire 8 40),
    (.virt 12, .wire 8 41),
    (.wire 1 35, .wire 8 42),
    (.wire 1 35, .wire 8 44),
    (.virt 13, .wire 8 45),
    (.wire 1 35, .wire 8 46),
    (.wire 1 35, .wire 8 48),
    (.virt 14, .wire 8 49),
    (.wire 1 35, .wire 8 50),
    (.wire 1 35, .wire 8 52),
    (.virt 15, .wire 8 53),
    (.wire 1 35, .wire 8 54),
    (.wire 1 35, .wire 8 56),
    (.virt 16, .wire 8 57),
    (.wire 1 35, .wire 8 58),
    (.wire 1 35, .wire 8 60),
    (.virt 17, .wire 8 61),
    (.wire 1 35, .wire 8 62),
    (.wire 1 71, .wire 8 64),
    (.virt 38, .wire 8 65),
    (.wire 1 71, .wire 8 66),
    (.wire 1 71, .wire 8 68),
    (.virt 39, .wire 8 69)
  ]

/-- `publicBatchWrapper4.copies`, items `544..576`. -/
noncomputable def publicBatchWrapper4.copies17 : List (Target × Target) := [
    (.wire 1 71, .wire 8 70),
    (.wire 1 71, .wire 8 72),
    (.virt 40, .wire 8 73),
    (.wire 1 71, .wire 8 74),
    (.wire 1 71, .wire 8 76),
    (.virt 41, .wire 8 77),
    (.wire 1 71, .wire 8 78),
    (.wire 1 71, .wire 9 0),
    (.virt 42, .wire 9 1),
    (.wire 1 71, .wire 9 2),
    (.wire 1 71, .wire 9 4),
    (.virt 43, .wire 9 5),
    (.wire 1 71, .wire 9 6),
    (.wire 1 71, .wire 9 8),
    (.virt 44, .wire 9 9),
    (.wire 1 71, .wire 9 10),
    (.wire 1 71, .wire 9 12),
    (.virt 45, .wire 9 13),
    (.wire 1 71, .wire 9 14),
    (.wire 1 71, .wire 9 16),
    (.virt 46, .wire 9 17),
    (.wire 1 71, .wire 9 18),
    (.wire 1 71, .wire 9 20),
    (.virt 47, .wire 9 21),
    (.wire 1 71, .wire 9 22),
    (.wire 3 27, .wire 9 24),
    (.virt 64, .wire 9 25),
    (.wire 3 27, .wire 9 26),
    (.wire 3 27, .wire 9 28),
    (.virt 65, .wire 9 29),
    (.wire 3 27, .wire 9 30),
    (.wire 3 27, .wire 9 32)
  ]

/-- `publicBatchWrapper4.copies`, items `576..608`. -/
noncomputable def publicBatchWrapper4.copies18 : List (Target × Target) := [
    (.virt 66, .wire 9 33),
    (.wire 3 27, .wire 9 34),
    (.wire 3 27, .wire 9 36),
    (.virt 67, .wire 9 37),
    (.wire 3 27, .wire 9 38),
    (.wire 3 27, .wire 9 40),
    (.virt 68, .wire 9 41),
    (.wire 3 27, .wire 9 42),
    (.wire 3 27, .wire 9 44),
    (.virt 69, .wire 9 45),
    (.wire 3 27, .wire 9 46),
    (.wire 3 27, .wire 9 48),
    (.virt 70, .wire 9 49),
    (.wire 3 27, .wire 9 50),
    (.wire 3 27, .wire 9 52),
    (.virt 71, .wire 9 53),
    (.wire 3 27, .wire 9 54),
    (.wire 3 27, .wire 9 56),
    (.virt 72, .wire 9 57),
    (.wire 3 27, .wire 9 58),
    (.wire 3 27, .wire 9 60),
    (.virt 73, .wire 9 61),
    (.wire 3 27, .wire 9 62),
    (.wire 3 63, .wire 9 64),
    (.virt 90, .wire 9 65),
    (.wire 3 63, .wire 9 66),
    (.wire 3 63, .wire 9 68),
    (.virt 91, .wire 9 69),
    (.wire 3 63, .wire 9 70),
    (.wire 3 63, .wire 9 72),
    (.virt 92, .wire 9 73),
    (.wire 3 63, .wire 9 74)
  ]

/-- `publicBatchWrapper4.copies`, items `608..640`. -/
noncomputable def publicBatchWrapper4.copies19 : List (Target × Target) := [
    (.wire 3 63, .wire 9 76),
    (.virt 93, .wire 9 77),
    (.wire 3 63, .wire 9 78),
    (.wire 3 63, .wire 10 0),
    (.virt 94, .wire 10 1),
    (.wire 3 63, .wire 10 2),
    (.wire 3 63, .wire 10 4),
    (.virt 95, .wire 10 5),
    (.wire 3 63, .wire 10 6),
    (.wire 3 63, .wire 10 8),
    (.virt 96, .wire 10 9),
    (.wire 3 63, .wire 10 10),
    (.wire 3 63, .wire 10 12),
    (.virt 97, .wire 10 13),
    (.wire 3 63, .wire 10 14),
    (.wire 3 63, .wire 10 16),
    (.virt 98, .wire 10 17),
    (.wire 3 63, .wire 10 18),
    (.wire 3 63, .wire 10 20),
    (.virt 99, .wire 10 21),
    (.wire 3 63, .wire 10 22),
    (.wire 1 35, .wire 10 24),
    (.virt 18, .wire 10 25),
    (.wire 1 35, .wire 10 26),
    (.wire 1 35, .wire 10 28),
    (.virt 19, .wire 10 29),
    (.wire 1 35, .wire 10 30),
    (.wire 1 35, .wire 10 32),
    (.virt 20, .wire 10 33),
    (.wire 1 35, .wire 10 34),
    (.wire 1 35, .wire 10 36),
    (.virt 21, .wire 10 37)
  ]

/-- `publicBatchWrapper4.copies`, items `640..672`. -/
noncomputable def publicBatchWrapper4.copies20 : List (Target × Target) := [
    (.wire 1 35, .wire 10 38),
    (.wire 1 35, .wire 10 40),
    (.virt 22, .wire 10 41),
    (.wire 1 35, .wire 10 42),
    (.wire 1 35, .wire 10 44),
    (.virt 23, .wire 10 45),
    (.wire 1 35, .wire 10 46),
    (.wire 1 35, .wire 10 48),
    (.virt 24, .wire 10 49),
    (.wire 1 35, .wire 10 50),
    (.wire 1 35, .wire 10 52),
    (.virt 25, .wire 10 53),
    (.wire 1 35, .wire 10 54),
    (.wire 1 71, .wire 10 56),
    (.virt 48, .wire 10 57),
    (.wire 1 71, .wire 10 58),
    (.wire 1 71, .wire 10 60),
    (.virt 49, .wire 10 61),
    (.wire 1 71, .wire 10 62),
    (.wire 1 71, .wire 10 64),
    (.virt 50, .wire 10 65),
    (.wire 1 71, .wire 10 66),
    (.wire 1 71, .wire 10 68),
    (.virt 51, .wire 10 69),
    (.wire 1 71, .wire 10 70),
    (.wire 1 71, .wire 10 72),
    (.virt 52, .wire 10 73),
    (.wire 1 71, .wire 10 74),
    (.wire 1 71, .wire 10 76),
    (.virt 53, .wire 10 77),
    (.wire 1 71, .wire 10 78),
    (.wire 1 71, .wire 11 0)
  ]

/-- `publicBatchWrapper4.copies`, items `672..704`. -/
noncomputable def publicBatchWrapper4.copies21 : List (Target × Target) := [
    (.virt 54, .wire 11 1),
    (.wire 1 71, .wire 11 2),
    (.wire 1 71, .wire 11 4),
    (.virt 55, .wire 11 5),
    (.wire 1 71, .wire 11 6),
    (.wire 3 27, .wire 11 8),
    (.virt 74, .wire 11 9),
    (.wire 3 27, .wire 11 10),
    (.wire 3 27, .wire 11 12),
    (.virt 75, .wire 11 13),
    (.wire 3 27, .wire 11 14),
    (.wire 3 27, .wire 11 16),
    (.virt 76, .wire 11 17),
    (.wire 3 27, .wire 11 18),
    (.wire 3 27, .wire 11 20),
    (.virt 77, .wire 11 21),
    (.wire 3 27, .wire 11 22),
    (.wire 3 27, .wire 11 24),
    (.virt 78, .wire 11 25),
    (.wire 3 27, .wire 11 26),
    (.wire 3 27, .wire 11 28),
    (.virt 79, .wire 11 29),
    (.wire 3 27, .wire 11 30),
    (.wire 3 27, .wire 11 32),
    (.virt 80, .wire 11 33),
    (.wire 3 27, .wire 11 34),
    (.wire 3 27, .wire 11 36),
    (.virt 81, .wire 11 37),
    (.wire 3 27, .wire 11 38),
    (.wire 3 63, .wire 11 40),
    (.virt 100, .wire 11 41),
    (.wire 3 63, .wire 11 42)
  ]

/-- `publicBatchWrapper4.copies`, items `704..725`. -/
noncomputable def publicBatchWrapper4.copies22 : List (Target × Target) := [
    (.wire 3 63, .wire 11 44),
    (.virt 101, .wire 11 45),
    (.wire 3 63, .wire 11 46),
    (.wire 3 63, .wire 11 48),
    (.virt 102, .wire 11 49),
    (.wire 3 63, .wire 11 50),
    (.wire 3 63, .wire 11 52),
    (.virt 103, .wire 11 53),
    (.wire 3 63, .wire 11 54),
    (.wire 3 63, .wire 11 56),
    (.virt 104, .wire 11 57),
    (.wire 3 63, .wire 11 58),
    (.wire 3 63, .wire 11 60),
    (.virt 105, .wire 11 61),
    (.wire 3 63, .wire 11 62),
    (.wire 3 63, .wire 11 64),
    (.virt 106, .wire 11 65),
    (.wire 3 63, .wire 11 66),
    (.wire 3 63, .wire 11 68),
    (.virt 107, .wire 11 69),
    (.wire 3 63, .wire 11 70)
  ]

/-- The public-batch aggregation wrapper at `n_inner = 4` over the inner private-batch shape named by its recursion gadgets, without the inner verifiers (`wormhole/aggregator/src/public_batch/circuit/circuit_logic.rs`): inner public inputs `inner_pis_0..3`, the `aggregator_address` witness, and the aggregated public inputs. -/
noncomputable def publicBatchWrapper4 (p : ℕ) : Circuit p where
  rows := [
    ⟨.arithmetic 20, [1, 0]⟩,  -- row 0
    ⟨.arithmetic 20, [1, (-1)]⟩,  -- row 1
    ⟨.arithmetic 20, [1, 0]⟩,  -- row 2
    ⟨.arithmetic 20, [1, (-1)]⟩,  -- row 3
    ⟨.arithmetic 20, [1, 0]⟩,  -- row 4
    ⟨.arithmetic 20, [1, (-1)]⟩,  -- row 5
    ⟨.arithmetic 20, [1, 0]⟩,  -- row 6
    ⟨.arithmetic 20, [1, (-1)]⟩,  -- row 7
    ⟨.arithmetic 20, [1, 0]⟩,  -- row 8
    ⟨.arithmetic 20, [1, 0]⟩,  -- row 9
    ⟨.arithmetic 20, [1, 0]⟩,  -- row 10
    ⟨.arithmetic 20, [1, 0]⟩  -- row 11
  ]
  copies := ((((publicBatchWrapper4.copies0 ++ publicBatchWrapper4.copies1) ++ (publicBatchWrapper4.copies2 ++ (publicBatchWrapper4.copies3 ++ publicBatchWrapper4.copies4))) ++ ((publicBatchWrapper4.copies5 ++ (publicBatchWrapper4.copies6 ++ publicBatchWrapper4.copies7)) ++ (publicBatchWrapper4.copies8 ++ (publicBatchWrapper4.copies9 ++ publicBatchWrapper4.copies10)))) ++ (((publicBatchWrapper4.copies11 ++ (publicBatchWrapper4.copies12 ++ publicBatchWrapper4.copies13)) ++ (publicBatchWrapper4.copies14 ++ (publicBatchWrapper4.copies15 ++ publicBatchWrapper4.copies16))) ++ ((publicBatchWrapper4.copies17 ++ (publicBatchWrapper4.copies18 ++ publicBatchWrapper4.copies19)) ++ (publicBatchWrapper4.copies20 ++ (publicBatchWrapper4.copies21 ++ publicBatchWrapper4.copies22)))))
  constants := [
    (.virt 26, 0),
    (.virt 27, 1),
    (.virt 28, 2),
    (.virt 29, 8)
  ]
  publicInputs := [
    .virt 108,
    .virt 109,
    .virt 110,
    .virt 111,
    .virt 112,
    .virt 113,
    .virt 114,
    .virt 115,
    .virt 116,
    .virt 117,
    .virt 118,
    .virt 29,
    .wire 8 27,
    .wire 8 31,
    .wire 8 35,
    .wire 8 39,
    .wire 8 43,
    .wire 8 47,
    .wire 8 51,
    .wire 8 55,
    .wire 8 59,
    .wire 8 63,
    .wire 8 67,
    .wire 8 71,
    .wire 8 75,
    .wire 8 79,
    .wire 9 3,
    .wire 9 7,
    .wire 9 11,
    .wire 9 15,
    .wire 9 19,
    .wire 9 23,
    .wire 9 27,
    .wire 9 31,
    .wire 9 35,
    .wire 9 39,
    .wire 9 43,
    .wire 9 47,
    .wire 9 51,
    .wire 9 55,
    .wire 9 59,
    .wire 9 63,
    .wire 9 67,
    .wire 9 71,
    .wire 9 75,
    .wire 9 79,
    .wire 10 3,
    .wire 10 7,
    .wire 10 11,
    .wire 10 15,
    .wire 10 19,
    .wire 10 23,
    .wire 10 27,
    .wire 10 31,
    .wire 10 35,
    .wire 10 39,
    .wire 10 43,
    .wire 10 47,
    .wire 10 51,
    .wire 10 55,
    .wire 10 59,
    .wire 10 63,
    .wire 10 67,
    .wire 10 71,
    .wire 10 75,
    .wire 10 79,
    .wire 11 3,
    .wire 11 7,
    .wire 11 11,
    .wire 11 15,
    .wire 11 19,
    .wire 11 23,
    .wire 11 27,
    .wire 11 31,
    .wire 11 35,
    .wire 11 39,
    .wire 11 43,
    .wire 11 47,
    .wire 11 51,
    .wire 11 55,
    .wire 11 59,
    .wire 11 63,
    .wire 11 67,
    .wire 11 71
  ]

/-- Named targets `inner_pis_0`. -/
def publicBatchWrapper4.inner_pis_0 : Fin 26 → Target :=
  ![.virt 0, .virt 1, .virt 2, .virt 3, .virt 4, .virt 5, .virt 6, .virt 7, .virt 8, .virt 9, .virt 10, .virt 11, .virt 12, .virt 13, .virt 14, .virt 15, .virt 16, .virt 17, .virt 18, .virt 19, .virt 20, .virt 21, .virt 22, .virt 23, .virt 24, .virt 25]

/-- Named targets `inner_pis_1`. -/
def publicBatchWrapper4.inner_pis_1 : Fin 26 → Target :=
  ![.virt 30, .virt 31, .virt 32, .virt 33, .virt 34, .virt 35, .virt 36, .virt 37, .virt 38, .virt 39, .virt 40, .virt 41, .virt 42, .virt 43, .virt 44, .virt 45, .virt 46, .virt 47, .virt 48, .virt 49, .virt 50, .virt 51, .virt 52, .virt 53, .virt 54, .virt 55]

/-- Named targets `inner_pis_2`. -/
def publicBatchWrapper4.inner_pis_2 : Fin 26 → Target :=
  ![.virt 56, .virt 57, .virt 58, .virt 59, .virt 60, .virt 61, .virt 62, .virt 63, .virt 64, .virt 65, .virt 66, .virt 67, .virt 68, .virt 69, .virt 70, .virt 71, .virt 72, .virt 73, .virt 74, .virt 75, .virt 76, .virt 77, .virt 78, .virt 79, .virt 80, .virt 81]

/-- Named targets `inner_pis_3`. -/
def publicBatchWrapper4.inner_pis_3 : Fin 26 → Target :=
  ![.virt 82, .virt 83, .virt 84, .virt 85, .virt 86, .virt 87, .virt 88, .virt 89, .virt 90, .virt 91, .virt 92, .virt 93, .virt 94, .virt 95, .virt 96, .virt 97, .virt 98, .virt 99, .virt 100, .virt 101, .virt 102, .virt 103, .virt 104, .virt 105, .virt 106, .virt 107]

/-- Named targets `aggregator_address`. -/
def publicBatchWrapper4.aggregator_address : Fin 4 → Target :=
  ![.virt 108, .virt 109, .virt 110, .virt 111]

/-- Named target `asset_id_ref`. -/
def publicBatchWrapper4.asset_id_ref : Target := .virt 112

/-- Named target `volume_fee_bps_ref`. -/
def publicBatchWrapper4.volume_fee_bps_ref : Target := .virt 113

/-- Named targets `block_hash_ref`. -/
def publicBatchWrapper4.block_hash_ref : Fin 4 → Target :=
  ![.virt 114, .virt 115, .virt 116, .virt 117]

/-- Named target `block_number_ref`. -/
def publicBatchWrapper4.block_number_ref : Target := .virt 118

/-- The `verify_proof` gadgets the rows above do not contain: the child circuit's trace
    name and the targets carrying its public inputs (`Recursive.children`). -/
noncomputable def publicBatchWrapper4.verifiers : List (String × List Target) :=
  [
    ("private_batch_wrapper_n2", [.virt 0, .virt 1, .virt 2, .virt 3, .virt 4, .virt 5, .virt 6, .virt 7, .virt 8, .virt 9, .virt 10, .virt 11, .virt 12, .virt 13, .virt 14, .virt 15, .virt 16, .virt 17, .virt 18, .virt 19, .virt 20, .virt 21, .virt 22, .virt 23, .virt 24, .virt 25]),
    ("private_batch_wrapper_n2", [.virt 30, .virt 31, .virt 32, .virt 33, .virt 34, .virt 35, .virt 36, .virt 37, .virt 38, .virt 39, .virt 40, .virt 41, .virt 42, .virt 43, .virt 44, .virt 45, .virt 46, .virt 47, .virt 48, .virt 49, .virt 50, .virt 51, .virt 52, .virt 53, .virt 54, .virt 55]),
    ("private_batch_wrapper_n2", [.virt 56, .virt 57, .virt 58, .virt 59, .virt 60, .virt 61, .virt 62, .virt 63, .virt 64, .virt 65, .virt 66, .virt 67, .virt 68, .virt 69, .virt 70, .virt 71, .virt 72, .virt 73, .virt 74, .virt 75, .virt 76, .virt 77, .virt 78, .virt 79, .virt 80, .virt 81]),
    ("private_batch_wrapper_n2", [.virt 82, .virt 83, .virt 84, .virt 85, .virt 86, .virt 87, .virt 88, .virt 89, .virt 90, .virt 91, .virt 92, .virt 93, .virt 94, .virt 95, .virt 96, .virt 97, .virt 98, .virt 99, .virt 100, .virt 101, .virt 102, .virt 103, .virt 104, .virt 105, .virt 106, .virt 107])
  ]

theorem publicBatchWrapper4_copies0 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 0) = a (.virt 28) ∧ a (.virt 30) = a (.virt 28) ∧ a (.virt 56) = a (.virt 28) ∧ a (.virt 82) = a (.virt 28) ∧ a (.virt 27) = a (.wire 1 0) ∧ a (.virt 27) = a (.wire 1 1) ∧ a (.virt 119) = a (.wire 1 2) ∧ a (.virt 119) = a (.wire 0 16) ∧ a (.virt 3) = a (.wire 0 17) ∧ a (.virt 119) = a (.wire 0 18) ∧ a (.virt 3) = a (.wire 0 20) ∧ a (.virt 120) = a (.wire 0 21) ∧ a (.virt 3) = a (.wire 0 22) ∧ a (.wire 0 23) = a (.wire 1 4) ∧ a (.virt 27) = a (.wire 1 5) ∧ a (.wire 1 3) = a (.wire 1 6) ∧ a (.wire 0 19) = a (.virt 26) ∧ a (.wire 1 7) = a (.virt 26) ∧ a (.virt 27) = a (.wire 1 8) ∧ a (.virt 27) = a (.wire 1 9) ∧ a (.virt 121) = a (.wire 1 10) ∧ a (.virt 121) = a (.wire 0 24) ∧ a (.virt 4) = a (.wire 0 25) ∧ a (.virt 121) = a (.wire 0 26) ∧ a (.virt 4) = a (.wire 0 28) ∧ a (.virt 122) = a (.wire 0 29) ∧ a (.virt 4) = a (.wire 0 30) ∧ a (.wire 0 31) = a (.wire 1 12) ∧ a (.virt 27) = a (.wire 1 13) ∧ a (.wire 1 11) = a (.wire 1 14) ∧ a (.wire 0 27) = a (.virt 26) ∧ a (.wire 1 15) = a (.virt 26) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies0, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))
  simp only [publicBatchWrapper4.copies0, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies1 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 27) = a (.wire 1 16) ∧ a (.virt 27) = a (.wire 1 17) ∧ a (.virt 123) = a (.wire 1 18) ∧ a (.virt 123) = a (.wire 0 32) ∧ a (.virt 5) = a (.wire 0 33) ∧ a (.virt 123) = a (.wire 0 34) ∧ a (.virt 5) = a (.wire 0 36) ∧ a (.virt 124) = a (.wire 0 37) ∧ a (.virt 5) = a (.wire 0 38) ∧ a (.wire 0 39) = a (.wire 1 20) ∧ a (.virt 27) = a (.wire 1 21) ∧ a (.wire 1 19) = a (.wire 1 22) ∧ a (.wire 0 35) = a (.virt 26) ∧ a (.wire 1 23) = a (.virt 26) ∧ a (.virt 27) = a (.wire 1 24) ∧ a (.virt 27) = a (.wire 1 25) ∧ a (.virt 125) = a (.wire 1 26) ∧ a (.virt 125) = a (.wire 0 40) ∧ a (.virt 6) = a (.wire 0 41) ∧ a (.virt 125) = a (.wire 0 42) ∧ a (.virt 6) = a (.wire 0 44) ∧ a (.virt 126) = a (.wire 0 45) ∧ a (.virt 6) = a (.wire 0 46) ∧ a (.wire 0 47) = a (.wire 1 28) ∧ a (.virt 27) = a (.wire 1 29) ∧ a (.wire 1 27) = a (.wire 1 30) ∧ a (.wire 0 43) = a (.virt 26) ∧ a (.wire 1 31) = a (.virt 26) ∧ a (.virt 119) = a (.wire 0 48) ∧ a (.virt 121) = a (.wire 0 49) ∧ a (.virt 119) = a (.wire 0 50) ∧ a (.virt 123) = a (.wire 0 52) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies1, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ hq))))
  simp only [publicBatchWrapper4.copies1, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies2 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 125) = a (.wire 0 53) ∧ a (.virt 123) = a (.wire 0 54) ∧ a (.wire 0 51) = a (.wire 0 56) ∧ a (.wire 0 55) = a (.wire 0 57) ∧ a (.wire 0 51) = a (.wire 0 58) ∧ a (.virt 27) = a (.wire 1 32) ∧ a (.virt 27) = a (.wire 1 33) ∧ a (.wire 0 59) = a (.wire 1 34) ∧ a (.virt 27) = a (.wire 1 36) ∧ a (.virt 27) = a (.wire 1 37) ∧ a (.virt 127) = a (.wire 1 38) ∧ a (.virt 127) = a (.wire 0 60) ∧ a (.virt 33) = a (.wire 0 61) ∧ a (.virt 127) = a (.wire 0 62) ∧ a (.virt 33) = a (.wire 0 64) ∧ a (.virt 128) = a (.wire 0 65) ∧ a (.virt 33) = a (.wire 0 66) ∧ a (.wire 0 67) = a (.wire 1 40) ∧ a (.virt 27) = a (.wire 1 41) ∧ a (.wire 1 39) = a (.wire 1 42) ∧ a (.wire 0 63) = a (.virt 26) ∧ a (.wire 1 43) = a (.virt 26) ∧ a (.virt 27) = a (.wire 1 44) ∧ a (.virt 27) = a (.wire 1 45) ∧ a (.virt 129) = a (.wire 1 46) ∧ a (.virt 129) = a (.wire 0 68) ∧ a (.virt 34) = a (.wire 0 69) ∧ a (.virt 129) = a (.wire 0 70) ∧ a (.virt 34) = a (.wire 0 72) ∧ a (.virt 130) = a (.wire 0 73) ∧ a (.virt 34) = a (.wire 0 74) ∧ a (.wire 0 75) = a (.wire 1 48) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies2, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))
  simp only [publicBatchWrapper4.copies2, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies3 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 27) = a (.wire 1 49) ∧ a (.wire 1 47) = a (.wire 1 50) ∧ a (.wire 0 71) = a (.virt 26) ∧ a (.wire 1 51) = a (.virt 26) ∧ a (.virt 27) = a (.wire 1 52) ∧ a (.virt 27) = a (.wire 1 53) ∧ a (.virt 131) = a (.wire 1 54) ∧ a (.virt 131) = a (.wire 0 76) ∧ a (.virt 35) = a (.wire 0 77) ∧ a (.virt 131) = a (.wire 0 78) ∧ a (.virt 35) = a (.wire 2 0) ∧ a (.virt 132) = a (.wire 2 1) ∧ a (.virt 35) = a (.wire 2 2) ∧ a (.wire 2 3) = a (.wire 1 56) ∧ a (.virt 27) = a (.wire 1 57) ∧ a (.wire 1 55) = a (.wire 1 58) ∧ a (.wire 0 79) = a (.virt 26) ∧ a (.wire 1 59) = a (.virt 26) ∧ a (.virt 27) = a (.wire 1 60) ∧ a (.virt 27) = a (.wire 1 61) ∧ a (.virt 133) = a (.wire 1 62) ∧ a (.virt 133) = a (.wire 2 4) ∧ a (.virt 36) = a (.wire 2 5) ∧ a (.virt 133) = a (.wire 2 6) ∧ a (.virt 36) = a (.wire 2 8) ∧ a (.virt 134) = a (.wire 2 9) ∧ a (.virt 36) = a (.wire 2 10) ∧ a (.wire 2 11) = a (.wire 1 64) ∧ a (.virt 27) = a (.wire 1 65) ∧ a (.wire 1 63) = a (.wire 1 66) ∧ a (.wire 2 7) = a (.virt 26) ∧ a (.wire 1 67) = a (.virt 26) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies3, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))
  simp only [publicBatchWrapper4.copies3, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies4 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 127) = a (.wire 2 12) ∧ a (.virt 129) = a (.wire 2 13) ∧ a (.virt 127) = a (.wire 2 14) ∧ a (.virt 131) = a (.wire 2 16) ∧ a (.virt 133) = a (.wire 2 17) ∧ a (.virt 131) = a (.wire 2 18) ∧ a (.wire 2 15) = a (.wire 2 20) ∧ a (.wire 2 19) = a (.wire 2 21) ∧ a (.wire 2 15) = a (.wire 2 22) ∧ a (.virt 27) = a (.wire 1 68) ∧ a (.virt 27) = a (.wire 1 69) ∧ a (.wire 2 23) = a (.wire 1 70) ∧ a (.virt 27) = a (.wire 1 72) ∧ a (.virt 27) = a (.wire 1 73) ∧ a (.virt 135) = a (.wire 1 74) ∧ a (.virt 135) = a (.wire 2 24) ∧ a (.virt 59) = a (.wire 2 25) ∧ a (.virt 135) = a (.wire 2 26) ∧ a (.virt 59) = a (.wire 2 28) ∧ a (.virt 136) = a (.wire 2 29) ∧ a (.virt 59) = a (.wire 2 30) ∧ a (.wire 2 31) = a (.wire 1 76) ∧ a (.virt 27) = a (.wire 1 77) ∧ a (.wire 1 75) = a (.wire 1 78) ∧ a (.wire 2 27) = a (.virt 26) ∧ a (.wire 1 79) = a (.virt 26) ∧ a (.virt 27) = a (.wire 3 0) ∧ a (.virt 27) = a (.wire 3 1) ∧ a (.virt 137) = a (.wire 3 2) ∧ a (.virt 137) = a (.wire 2 32) ∧ a (.virt 60) = a (.wire 2 33) ∧ a (.virt 137) = a (.wire 2 34) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies4, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))
  simp only [publicBatchWrapper4.copies4, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies5 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 60) = a (.wire 2 36) ∧ a (.virt 138) = a (.wire 2 37) ∧ a (.virt 60) = a (.wire 2 38) ∧ a (.wire 2 39) = a (.wire 3 4) ∧ a (.virt 27) = a (.wire 3 5) ∧ a (.wire 3 3) = a (.wire 3 6) ∧ a (.wire 2 35) = a (.virt 26) ∧ a (.wire 3 7) = a (.virt 26) ∧ a (.virt 27) = a (.wire 3 8) ∧ a (.virt 27) = a (.wire 3 9) ∧ a (.virt 139) = a (.wire 3 10) ∧ a (.virt 139) = a (.wire 2 40) ∧ a (.virt 61) = a (.wire 2 41) ∧ a (.virt 139) = a (.wire 2 42) ∧ a (.virt 61) = a (.wire 2 44) ∧ a (.virt 140) = a (.wire 2 45) ∧ a (.virt 61) = a (.wire 2 46) ∧ a (.wire 2 47) = a (.wire 3 12) ∧ a (.virt 27) = a (.wire 3 13) ∧ a (.wire 3 11) = a (.wire 3 14) ∧ a (.wire 2 43) = a (.virt 26) ∧ a (.wire 3 15) = a (.virt 26) ∧ a (.virt 27) = a (.wire 3 16) ∧ a (.virt 27) = a (.wire 3 17) ∧ a (.virt 141) = a (.wire 3 18) ∧ a (.virt 141) = a (.wire 2 48) ∧ a (.virt 62) = a (.wire 2 49) ∧ a (.virt 141) = a (.wire 2 50) ∧ a (.virt 62) = a (.wire 2 52) ∧ a (.virt 142) = a (.wire 2 53) ∧ a (.virt 62) = a (.wire 2 54) ∧ a (.wire 2 55) = a (.wire 3 20) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies5, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))
  simp only [publicBatchWrapper4.copies5, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies6 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 27) = a (.wire 3 21) ∧ a (.wire 3 19) = a (.wire 3 22) ∧ a (.wire 2 51) = a (.virt 26) ∧ a (.wire 3 23) = a (.virt 26) ∧ a (.virt 135) = a (.wire 2 56) ∧ a (.virt 137) = a (.wire 2 57) ∧ a (.virt 135) = a (.wire 2 58) ∧ a (.virt 139) = a (.wire 2 60) ∧ a (.virt 141) = a (.wire 2 61) ∧ a (.virt 139) = a (.wire 2 62) ∧ a (.wire 2 59) = a (.wire 2 64) ∧ a (.wire 2 63) = a (.wire 2 65) ∧ a (.wire 2 59) = a (.wire 2 66) ∧ a (.virt 27) = a (.wire 3 24) ∧ a (.virt 27) = a (.wire 3 25) ∧ a (.wire 2 67) = a (.wire 3 26) ∧ a (.virt 27) = a (.wire 3 28) ∧ a (.virt 27) = a (.wire 3 29) ∧ a (.virt 143) = a (.wire 3 30) ∧ a (.virt 143) = a (.wire 2 68) ∧ a (.virt 85) = a (.wire 2 69) ∧ a (.virt 143) = a (.wire 2 70) ∧ a (.virt 85) = a (.wire 2 72) ∧ a (.virt 144) = a (.wire 2 73) ∧ a (.virt 85) = a (.wire 2 74) ∧ a (.wire 2 75) = a (.wire 3 32) ∧ a (.virt 27) = a (.wire 3 33) ∧ a (.wire 3 31) = a (.wire 3 34) ∧ a (.wire 2 71) = a (.virt 26) ∧ a (.wire 3 35) = a (.virt 26) ∧ a (.virt 27) = a (.wire 3 36) ∧ a (.virt 27) = a (.wire 3 37) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies6, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))
  simp only [publicBatchWrapper4.copies6, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies7 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 145) = a (.wire 3 38) ∧ a (.virt 145) = a (.wire 2 76) ∧ a (.virt 86) = a (.wire 2 77) ∧ a (.virt 145) = a (.wire 2 78) ∧ a (.virt 86) = a (.wire 4 0) ∧ a (.virt 146) = a (.wire 4 1) ∧ a (.virt 86) = a (.wire 4 2) ∧ a (.wire 4 3) = a (.wire 3 40) ∧ a (.virt 27) = a (.wire 3 41) ∧ a (.wire 3 39) = a (.wire 3 42) ∧ a (.wire 2 79) = a (.virt 26) ∧ a (.wire 3 43) = a (.virt 26) ∧ a (.virt 27) = a (.wire 3 44) ∧ a (.virt 27) = a (.wire 3 45) ∧ a (.virt 147) = a (.wire 3 46) ∧ a (.virt 147) = a (.wire 4 4) ∧ a (.virt 87) = a (.wire 4 5) ∧ a (.virt 147) = a (.wire 4 6) ∧ a (.virt 87) = a (.wire 4 8) ∧ a (.virt 148) = a (.wire 4 9) ∧ a (.virt 87) = a (.wire 4 10) ∧ a (.wire 4 11) = a (.wire 3 48) ∧ a (.virt 27) = a (.wire 3 49) ∧ a (.wire 3 47) = a (.wire 3 50) ∧ a (.wire 4 7) = a (.virt 26) ∧ a (.wire 3 51) = a (.virt 26) ∧ a (.virt 27) = a (.wire 3 52) ∧ a (.virt 27) = a (.wire 3 53) ∧ a (.virt 149) = a (.wire 3 54) ∧ a (.virt 149) = a (.wire 4 12) ∧ a (.virt 88) = a (.wire 4 13) ∧ a (.virt 149) = a (.wire 4 14) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies7, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))
  simp only [publicBatchWrapper4.copies7, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies8 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 88) = a (.wire 4 16) ∧ a (.virt 150) = a (.wire 4 17) ∧ a (.virt 88) = a (.wire 4 18) ∧ a (.wire 4 19) = a (.wire 3 56) ∧ a (.virt 27) = a (.wire 3 57) ∧ a (.wire 3 55) = a (.wire 3 58) ∧ a (.wire 4 15) = a (.virt 26) ∧ a (.wire 3 59) = a (.virt 26) ∧ a (.virt 143) = a (.wire 4 20) ∧ a (.virt 145) = a (.wire 4 21) ∧ a (.virt 143) = a (.wire 4 22) ∧ a (.virt 147) = a (.wire 4 24) ∧ a (.virt 149) = a (.wire 4 25) ∧ a (.virt 147) = a (.wire 4 26) ∧ a (.wire 4 23) = a (.wire 4 28) ∧ a (.wire 4 27) = a (.wire 4 29) ∧ a (.wire 4 23) = a (.wire 4 30) ∧ a (.virt 27) = a (.wire 3 60) ∧ a (.virt 27) = a (.wire 3 61) ∧ a (.wire 4 31) = a (.wire 3 62) ∧ a (.virt 1) = a (.wire 3 64) ∧ a (.virt 27) = a (.wire 3 65) ∧ a (.virt 112) = a (.wire 3 66) ∧ a (.wire 1 35) = a (.wire 4 32) ∧ a (.wire 3 67) = a (.wire 4 33) ∧ a (.wire 1 35) = a (.wire 4 34) ∧ a (.wire 4 35) = a (.virt 26) ∧ a (.virt 2) = a (.wire 3 68) ∧ a (.virt 27) = a (.wire 3 69) ∧ a (.virt 113) = a (.wire 3 70) ∧ a (.wire 1 35) = a (.wire 4 36) ∧ a (.wire 3 71) = a (.wire 4 37) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies8, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq))))
  simp only [publicBatchWrapper4.copies8, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies9 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 1 35) = a (.wire 4 38) ∧ a (.wire 4 39) = a (.virt 26) ∧ a (.virt 3) = a (.wire 3 72) ∧ a (.virt 27) = a (.wire 3 73) ∧ a (.virt 114) = a (.wire 3 74) ∧ a (.wire 1 35) = a (.wire 4 40) ∧ a (.wire 3 75) = a (.wire 4 41) ∧ a (.wire 1 35) = a (.wire 4 42) ∧ a (.wire 4 43) = a (.virt 26) ∧ a (.virt 4) = a (.wire 3 76) ∧ a (.virt 27) = a (.wire 3 77) ∧ a (.virt 115) = a (.wire 3 78) ∧ a (.wire 1 35) = a (.wire 4 44) ∧ a (.wire 3 79) = a (.wire 4 45) ∧ a (.wire 1 35) = a (.wire 4 46) ∧ a (.wire 4 47) = a (.virt 26) ∧ a (.virt 5) = a (.wire 5 0) ∧ a (.virt 27) = a (.wire 5 1) ∧ a (.virt 116) = a (.wire 5 2) ∧ a (.wire 1 35) = a (.wire 4 48) ∧ a (.wire 5 3) = a (.wire 4 49) ∧ a (.wire 1 35) = a (.wire 4 50) ∧ a (.wire 4 51) = a (.virt 26) ∧ a (.virt 6) = a (.wire 5 4) ∧ a (.virt 27) = a (.wire 5 5) ∧ a (.virt 117) = a (.wire 5 6) ∧ a (.wire 1 35) = a (.wire 4 52) ∧ a (.wire 5 7) = a (.wire 4 53) ∧ a (.wire 1 35) = a (.wire 4 54) ∧ a (.wire 4 55) = a (.virt 26) ∧ a (.virt 7) = a (.wire 5 8) ∧ a (.virt 27) = a (.wire 5 9) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies9, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))
  simp only [publicBatchWrapper4.copies9, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies10 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 118) = a (.wire 5 10) ∧ a (.wire 1 35) = a (.wire 4 56) ∧ a (.wire 5 11) = a (.wire 4 57) ∧ a (.wire 1 35) = a (.wire 4 58) ∧ a (.wire 4 59) = a (.virt 26) ∧ a (.virt 31) = a (.wire 5 12) ∧ a (.virt 27) = a (.wire 5 13) ∧ a (.virt 112) = a (.wire 5 14) ∧ a (.wire 1 71) = a (.wire 4 60) ∧ a (.wire 5 15) = a (.wire 4 61) ∧ a (.wire 1 71) = a (.wire 4 62) ∧ a (.wire 4 63) = a (.virt 26) ∧ a (.virt 32) = a (.wire 5 16) ∧ a (.virt 27) = a (.wire 5 17) ∧ a (.virt 113) = a (.wire 5 18) ∧ a (.wire 1 71) = a (.wire 4 64) ∧ a (.wire 5 19) = a (.wire 4 65) ∧ a (.wire 1 71) = a (.wire 4 66) ∧ a (.wire 4 67) = a (.virt 26) ∧ a (.virt 33) = a (.wire 5 20) ∧ a (.virt 27) = a (.wire 5 21) ∧ a (.virt 114) = a (.wire 5 22) ∧ a (.wire 1 71) = a (.wire 4 68) ∧ a (.wire 5 23) = a (.wire 4 69) ∧ a (.wire 1 71) = a (.wire 4 70) ∧ a (.wire 4 71) = a (.virt 26) ∧ a (.virt 34) = a (.wire 5 24) ∧ a (.virt 27) = a (.wire 5 25) ∧ a (.virt 115) = a (.wire 5 26) ∧ a (.wire 1 71) = a (.wire 4 72) ∧ a (.wire 5 27) = a (.wire 4 73) ∧ a (.wire 1 71) = a (.wire 4 74) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies10, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))
  simp only [publicBatchWrapper4.copies10, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies11 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 75) = a (.virt 26) ∧ a (.virt 35) = a (.wire 5 28) ∧ a (.virt 27) = a (.wire 5 29) ∧ a (.virt 116) = a (.wire 5 30) ∧ a (.wire 1 71) = a (.wire 4 76) ∧ a (.wire 5 31) = a (.wire 4 77) ∧ a (.wire 1 71) = a (.wire 4 78) ∧ a (.wire 4 79) = a (.virt 26) ∧ a (.virt 36) = a (.wire 5 32) ∧ a (.virt 27) = a (.wire 5 33) ∧ a (.virt 117) = a (.wire 5 34) ∧ a (.wire 1 71) = a (.wire 6 0) ∧ a (.wire 5 35) = a (.wire 6 1) ∧ a (.wire 1 71) = a (.wire 6 2) ∧ a (.wire 6 3) = a (.virt 26) ∧ a (.virt 37) = a (.wire 5 36) ∧ a (.virt 27) = a (.wire 5 37) ∧ a (.virt 118) = a (.wire 5 38) ∧ a (.wire 1 71) = a (.wire 6 4) ∧ a (.wire 5 39) = a (.wire 6 5) ∧ a (.wire 1 71) = a (.wire 6 6) ∧ a (.wire 6 7) = a (.virt 26) ∧ a (.virt 57) = a (.wire 5 40) ∧ a (.virt 27) = a (.wire 5 41) ∧ a (.virt 112) = a (.wire 5 42) ∧ a (.wire 3 27) = a (.wire 6 8) ∧ a (.wire 5 43) = a (.wire 6 9) ∧ a (.wire 3 27) = a (.wire 6 10) ∧ a (.wire 6 11) = a (.virt 26) ∧ a (.virt 58) = a (.wire 5 44) ∧ a (.virt 27) = a (.wire 5 45) ∧ a (.virt 113) = a (.wire 5 46) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies11, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))
  simp only [publicBatchWrapper4.copies11, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies12 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 3 27) = a (.wire 6 12) ∧ a (.wire 5 47) = a (.wire 6 13) ∧ a (.wire 3 27) = a (.wire 6 14) ∧ a (.wire 6 15) = a (.virt 26) ∧ a (.virt 59) = a (.wire 5 48) ∧ a (.virt 27) = a (.wire 5 49) ∧ a (.virt 114) = a (.wire 5 50) ∧ a (.wire 3 27) = a (.wire 6 16) ∧ a (.wire 5 51) = a (.wire 6 17) ∧ a (.wire 3 27) = a (.wire 6 18) ∧ a (.wire 6 19) = a (.virt 26) ∧ a (.virt 60) = a (.wire 5 52) ∧ a (.virt 27) = a (.wire 5 53) ∧ a (.virt 115) = a (.wire 5 54) ∧ a (.wire 3 27) = a (.wire 6 20) ∧ a (.wire 5 55) = a (.wire 6 21) ∧ a (.wire 3 27) = a (.wire 6 22) ∧ a (.wire 6 23) = a (.virt 26) ∧ a (.virt 61) = a (.wire 5 56) ∧ a (.virt 27) = a (.wire 5 57) ∧ a (.virt 116) = a (.wire 5 58) ∧ a (.wire 3 27) = a (.wire 6 24) ∧ a (.wire 5 59) = a (.wire 6 25) ∧ a (.wire 3 27) = a (.wire 6 26) ∧ a (.wire 6 27) = a (.virt 26) ∧ a (.virt 62) = a (.wire 5 60) ∧ a (.virt 27) = a (.wire 5 61) ∧ a (.virt 117) = a (.wire 5 62) ∧ a (.wire 3 27) = a (.wire 6 28) ∧ a (.wire 5 63) = a (.wire 6 29) ∧ a (.wire 3 27) = a (.wire 6 30) ∧ a (.wire 6 31) = a (.virt 26) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies12, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))
  simp only [publicBatchWrapper4.copies12, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies13 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 63) = a (.wire 5 64) ∧ a (.virt 27) = a (.wire 5 65) ∧ a (.virt 118) = a (.wire 5 66) ∧ a (.wire 3 27) = a (.wire 6 32) ∧ a (.wire 5 67) = a (.wire 6 33) ∧ a (.wire 3 27) = a (.wire 6 34) ∧ a (.wire 6 35) = a (.virt 26) ∧ a (.virt 83) = a (.wire 5 68) ∧ a (.virt 27) = a (.wire 5 69) ∧ a (.virt 112) = a (.wire 5 70) ∧ a (.wire 3 63) = a (.wire 6 36) ∧ a (.wire 5 71) = a (.wire 6 37) ∧ a (.wire 3 63) = a (.wire 6 38) ∧ a (.wire 6 39) = a (.virt 26) ∧ a (.virt 84) = a (.wire 5 72) ∧ a (.virt 27) = a (.wire 5 73) ∧ a (.virt 113) = a (.wire 5 74) ∧ a (.wire 3 63) = a (.wire 6 40) ∧ a (.wire 5 75) = a (.wire 6 41) ∧ a (.wire 3 63) = a (.wire 6 42) ∧ a (.wire 6 43) = a (.virt 26) ∧ a (.virt 85) = a (.wire 5 76) ∧ a (.virt 27) = a (.wire 5 77) ∧ a (.virt 114) = a (.wire 5 78) ∧ a (.wire 3 63) = a (.wire 6 44) ∧ a (.wire 5 79) = a (.wire 6 45) ∧ a (.wire 3 63) = a (.wire 6 46) ∧ a (.wire 6 47) = a (.virt 26) ∧ a (.virt 86) = a (.wire 7 0) ∧ a (.virt 27) = a (.wire 7 1) ∧ a (.virt 115) = a (.wire 7 2) ∧ a (.wire 3 63) = a (.wire 6 48) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies13, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))
  simp only [publicBatchWrapper4.copies13, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies14 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 7 3) = a (.wire 6 49) ∧ a (.wire 3 63) = a (.wire 6 50) ∧ a (.wire 6 51) = a (.virt 26) ∧ a (.virt 87) = a (.wire 7 4) ∧ a (.virt 27) = a (.wire 7 5) ∧ a (.virt 116) = a (.wire 7 6) ∧ a (.wire 3 63) = a (.wire 6 52) ∧ a (.wire 7 7) = a (.wire 6 53) ∧ a (.wire 3 63) = a (.wire 6 54) ∧ a (.wire 6 55) = a (.virt 26) ∧ a (.virt 88) = a (.wire 7 8) ∧ a (.virt 27) = a (.wire 7 9) ∧ a (.virt 117) = a (.wire 7 10) ∧ a (.wire 3 63) = a (.wire 6 56) ∧ a (.wire 7 11) = a (.wire 6 57) ∧ a (.wire 3 63) = a (.wire 6 58) ∧ a (.wire 6 59) = a (.virt 26) ∧ a (.virt 89) = a (.wire 7 12) ∧ a (.virt 27) = a (.wire 7 13) ∧ a (.virt 118) = a (.wire 7 14) ∧ a (.wire 3 63) = a (.wire 6 60) ∧ a (.wire 7 15) = a (.wire 6 61) ∧ a (.wire 3 63) = a (.wire 6 62) ∧ a (.wire 6 63) = a (.virt 26) ∧ a (.wire 0 59) = a (.wire 6 64) ∧ a (.wire 2 23) = a (.wire 6 65) ∧ a (.wire 0 59) = a (.wire 6 66) ∧ a (.wire 6 67) = a (.wire 6 68) ∧ a (.wire 2 67) = a (.wire 6 69) ∧ a (.wire 6 67) = a (.wire 6 70) ∧ a (.wire 6 71) = a (.wire 6 72) ∧ a (.wire 4 31) = a (.wire 6 73) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies14, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))
  simp only [publicBatchWrapper4.copies14, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies15 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 71) = a (.wire 6 74) ∧ a (.wire 6 75) = a (.wire 6 76) ∧ a (.virt 112) = a (.wire 6 77) ∧ a (.wire 6 75) = a (.wire 6 78) ∧ a (.wire 6 79) = a (.virt 26) ∧ a (.wire 6 75) = a (.wire 8 0) ∧ a (.virt 113) = a (.wire 8 1) ∧ a (.wire 6 75) = a (.wire 8 2) ∧ a (.wire 8 3) = a (.virt 26) ∧ a (.wire 6 75) = a (.wire 8 4) ∧ a (.virt 114) = a (.wire 8 5) ∧ a (.wire 6 75) = a (.wire 8 6) ∧ a (.wire 8 7) = a (.virt 26) ∧ a (.wire 6 75) = a (.wire 8 8) ∧ a (.virt 115) = a (.wire 8 9) ∧ a (.wire 6 75) = a (.wire 8 10) ∧ a (.wire 8 11) = a (.virt 26) ∧ a (.wire 6 75) = a (.wire 8 12) ∧ a (.virt 116) = a (.wire 8 13) ∧ a (.wire 6 75) = a (.wire 8 14) ∧ a (.wire 8 15) = a (.virt 26) ∧ a (.wire 6 75) = a (.wire 8 16) ∧ a (.virt 117) = a (.wire 8 17) ∧ a (.wire 6 75) = a (.wire 8 18) ∧ a (.wire 8 19) = a (.virt 26) ∧ a (.wire 6 75) = a (.wire 8 20) ∧ a (.virt 118) = a (.wire 8 21) ∧ a (.wire 6 75) = a (.wire 8 22) ∧ a (.wire 8 23) = a (.virt 26) ∧ a (.wire 1 35) = a (.wire 8 24) ∧ a (.virt 8) = a (.wire 8 25) ∧ a (.wire 1 35) = a (.wire 8 26) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies15, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))
  simp only [publicBatchWrapper4.copies15, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies16 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 1 35) = a (.wire 8 28) ∧ a (.virt 9) = a (.wire 8 29) ∧ a (.wire 1 35) = a (.wire 8 30) ∧ a (.wire 1 35) = a (.wire 8 32) ∧ a (.virt 10) = a (.wire 8 33) ∧ a (.wire 1 35) = a (.wire 8 34) ∧ a (.wire 1 35) = a (.wire 8 36) ∧ a (.virt 11) = a (.wire 8 37) ∧ a (.wire 1 35) = a (.wire 8 38) ∧ a (.wire 1 35) = a (.wire 8 40) ∧ a (.virt 12) = a (.wire 8 41) ∧ a (.wire 1 35) = a (.wire 8 42) ∧ a (.wire 1 35) = a (.wire 8 44) ∧ a (.virt 13) = a (.wire 8 45) ∧ a (.wire 1 35) = a (.wire 8 46) ∧ a (.wire 1 35) = a (.wire 8 48) ∧ a (.virt 14) = a (.wire 8 49) ∧ a (.wire 1 35) = a (.wire 8 50) ∧ a (.wire 1 35) = a (.wire 8 52) ∧ a (.virt 15) = a (.wire 8 53) ∧ a (.wire 1 35) = a (.wire 8 54) ∧ a (.wire 1 35) = a (.wire 8 56) ∧ a (.virt 16) = a (.wire 8 57) ∧ a (.wire 1 35) = a (.wire 8 58) ∧ a (.wire 1 35) = a (.wire 8 60) ∧ a (.virt 17) = a (.wire 8 61) ∧ a (.wire 1 35) = a (.wire 8 62) ∧ a (.wire 1 71) = a (.wire 8 64) ∧ a (.virt 38) = a (.wire 8 65) ∧ a (.wire 1 71) = a (.wire 8 66) ∧ a (.wire 1 71) = a (.wire 8 68) ∧ a (.virt 39) = a (.wire 8 69) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies16, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))
  simp only [publicBatchWrapper4.copies16, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies17 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 1 71) = a (.wire 8 70) ∧ a (.wire 1 71) = a (.wire 8 72) ∧ a (.virt 40) = a (.wire 8 73) ∧ a (.wire 1 71) = a (.wire 8 74) ∧ a (.wire 1 71) = a (.wire 8 76) ∧ a (.virt 41) = a (.wire 8 77) ∧ a (.wire 1 71) = a (.wire 8 78) ∧ a (.wire 1 71) = a (.wire 9 0) ∧ a (.virt 42) = a (.wire 9 1) ∧ a (.wire 1 71) = a (.wire 9 2) ∧ a (.wire 1 71) = a (.wire 9 4) ∧ a (.virt 43) = a (.wire 9 5) ∧ a (.wire 1 71) = a (.wire 9 6) ∧ a (.wire 1 71) = a (.wire 9 8) ∧ a (.virt 44) = a (.wire 9 9) ∧ a (.wire 1 71) = a (.wire 9 10) ∧ a (.wire 1 71) = a (.wire 9 12) ∧ a (.virt 45) = a (.wire 9 13) ∧ a (.wire 1 71) = a (.wire 9 14) ∧ a (.wire 1 71) = a (.wire 9 16) ∧ a (.virt 46) = a (.wire 9 17) ∧ a (.wire 1 71) = a (.wire 9 18) ∧ a (.wire 1 71) = a (.wire 9 20) ∧ a (.virt 47) = a (.wire 9 21) ∧ a (.wire 1 71) = a (.wire 9 22) ∧ a (.wire 3 27) = a (.wire 9 24) ∧ a (.virt 64) = a (.wire 9 25) ∧ a (.wire 3 27) = a (.wire 9 26) ∧ a (.wire 3 27) = a (.wire 9 28) ∧ a (.virt 65) = a (.wire 9 29) ∧ a (.wire 3 27) = a (.wire 9 30) ∧ a (.wire 3 27) = a (.wire 9 32) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies17, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))
  simp only [publicBatchWrapper4.copies17, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies18 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 66) = a (.wire 9 33) ∧ a (.wire 3 27) = a (.wire 9 34) ∧ a (.wire 3 27) = a (.wire 9 36) ∧ a (.virt 67) = a (.wire 9 37) ∧ a (.wire 3 27) = a (.wire 9 38) ∧ a (.wire 3 27) = a (.wire 9 40) ∧ a (.virt 68) = a (.wire 9 41) ∧ a (.wire 3 27) = a (.wire 9 42) ∧ a (.wire 3 27) = a (.wire 9 44) ∧ a (.virt 69) = a (.wire 9 45) ∧ a (.wire 3 27) = a (.wire 9 46) ∧ a (.wire 3 27) = a (.wire 9 48) ∧ a (.virt 70) = a (.wire 9 49) ∧ a (.wire 3 27) = a (.wire 9 50) ∧ a (.wire 3 27) = a (.wire 9 52) ∧ a (.virt 71) = a (.wire 9 53) ∧ a (.wire 3 27) = a (.wire 9 54) ∧ a (.wire 3 27) = a (.wire 9 56) ∧ a (.virt 72) = a (.wire 9 57) ∧ a (.wire 3 27) = a (.wire 9 58) ∧ a (.wire 3 27) = a (.wire 9 60) ∧ a (.virt 73) = a (.wire 9 61) ∧ a (.wire 3 27) = a (.wire 9 62) ∧ a (.wire 3 63) = a (.wire 9 64) ∧ a (.virt 90) = a (.wire 9 65) ∧ a (.wire 3 63) = a (.wire 9 66) ∧ a (.wire 3 63) = a (.wire 9 68) ∧ a (.virt 91) = a (.wire 9 69) ∧ a (.wire 3 63) = a (.wire 9 70) ∧ a (.wire 3 63) = a (.wire 9 72) ∧ a (.virt 92) = a (.wire 9 73) ∧ a (.wire 3 63) = a (.wire 9 74) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies18, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))
  simp only [publicBatchWrapper4.copies18, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies19 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 3 63) = a (.wire 9 76) ∧ a (.virt 93) = a (.wire 9 77) ∧ a (.wire 3 63) = a (.wire 9 78) ∧ a (.wire 3 63) = a (.wire 10 0) ∧ a (.virt 94) = a (.wire 10 1) ∧ a (.wire 3 63) = a (.wire 10 2) ∧ a (.wire 3 63) = a (.wire 10 4) ∧ a (.virt 95) = a (.wire 10 5) ∧ a (.wire 3 63) = a (.wire 10 6) ∧ a (.wire 3 63) = a (.wire 10 8) ∧ a (.virt 96) = a (.wire 10 9) ∧ a (.wire 3 63) = a (.wire 10 10) ∧ a (.wire 3 63) = a (.wire 10 12) ∧ a (.virt 97) = a (.wire 10 13) ∧ a (.wire 3 63) = a (.wire 10 14) ∧ a (.wire 3 63) = a (.wire 10 16) ∧ a (.virt 98) = a (.wire 10 17) ∧ a (.wire 3 63) = a (.wire 10 18) ∧ a (.wire 3 63) = a (.wire 10 20) ∧ a (.virt 99) = a (.wire 10 21) ∧ a (.wire 3 63) = a (.wire 10 22) ∧ a (.wire 1 35) = a (.wire 10 24) ∧ a (.virt 18) = a (.wire 10 25) ∧ a (.wire 1 35) = a (.wire 10 26) ∧ a (.wire 1 35) = a (.wire 10 28) ∧ a (.virt 19) = a (.wire 10 29) ∧ a (.wire 1 35) = a (.wire 10 30) ∧ a (.wire 1 35) = a (.wire 10 32) ∧ a (.virt 20) = a (.wire 10 33) ∧ a (.wire 1 35) = a (.wire 10 34) ∧ a (.wire 1 35) = a (.wire 10 36) ∧ a (.virt 21) = a (.wire 10 37) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies19, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))
  simp only [publicBatchWrapper4.copies19, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies20 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 1 35) = a (.wire 10 38) ∧ a (.wire 1 35) = a (.wire 10 40) ∧ a (.virt 22) = a (.wire 10 41) ∧ a (.wire 1 35) = a (.wire 10 42) ∧ a (.wire 1 35) = a (.wire 10 44) ∧ a (.virt 23) = a (.wire 10 45) ∧ a (.wire 1 35) = a (.wire 10 46) ∧ a (.wire 1 35) = a (.wire 10 48) ∧ a (.virt 24) = a (.wire 10 49) ∧ a (.wire 1 35) = a (.wire 10 50) ∧ a (.wire 1 35) = a (.wire 10 52) ∧ a (.virt 25) = a (.wire 10 53) ∧ a (.wire 1 35) = a (.wire 10 54) ∧ a (.wire 1 71) = a (.wire 10 56) ∧ a (.virt 48) = a (.wire 10 57) ∧ a (.wire 1 71) = a (.wire 10 58) ∧ a (.wire 1 71) = a (.wire 10 60) ∧ a (.virt 49) = a (.wire 10 61) ∧ a (.wire 1 71) = a (.wire 10 62) ∧ a (.wire 1 71) = a (.wire 10 64) ∧ a (.virt 50) = a (.wire 10 65) ∧ a (.wire 1 71) = a (.wire 10 66) ∧ a (.wire 1 71) = a (.wire 10 68) ∧ a (.virt 51) = a (.wire 10 69) ∧ a (.wire 1 71) = a (.wire 10 70) ∧ a (.wire 1 71) = a (.wire 10 72) ∧ a (.virt 52) = a (.wire 10 73) ∧ a (.wire 1 71) = a (.wire 10 74) ∧ a (.wire 1 71) = a (.wire 10 76) ∧ a (.virt 53) = a (.wire 10 77) ∧ a (.wire 1 71) = a (.wire 10 78) ∧ a (.wire 1 71) = a (.wire 11 0) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies20, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq))))
  simp only [publicBatchWrapper4.copies20, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies21 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 54) = a (.wire 11 1) ∧ a (.wire 1 71) = a (.wire 11 2) ∧ a (.wire 1 71) = a (.wire 11 4) ∧ a (.virt 55) = a (.wire 11 5) ∧ a (.wire 1 71) = a (.wire 11 6) ∧ a (.wire 3 27) = a (.wire 11 8) ∧ a (.virt 74) = a (.wire 11 9) ∧ a (.wire 3 27) = a (.wire 11 10) ∧ a (.wire 3 27) = a (.wire 11 12) ∧ a (.virt 75) = a (.wire 11 13) ∧ a (.wire 3 27) = a (.wire 11 14) ∧ a (.wire 3 27) = a (.wire 11 16) ∧ a (.virt 76) = a (.wire 11 17) ∧ a (.wire 3 27) = a (.wire 11 18) ∧ a (.wire 3 27) = a (.wire 11 20) ∧ a (.virt 77) = a (.wire 11 21) ∧ a (.wire 3 27) = a (.wire 11 22) ∧ a (.wire 3 27) = a (.wire 11 24) ∧ a (.virt 78) = a (.wire 11 25) ∧ a (.wire 3 27) = a (.wire 11 26) ∧ a (.wire 3 27) = a (.wire 11 28) ∧ a (.virt 79) = a (.wire 11 29) ∧ a (.wire 3 27) = a (.wire 11 30) ∧ a (.wire 3 27) = a (.wire 11 32) ∧ a (.virt 80) = a (.wire 11 33) ∧ a (.wire 3 27) = a (.wire 11 34) ∧ a (.wire 3 27) = a (.wire 11 36) ∧ a (.virt 81) = a (.wire 11 37) ∧ a (.wire 3 27) = a (.wire 11 38) ∧ a (.wire 3 63) = a (.wire 11 40) ∧ a (.virt 100) = a (.wire 11 41) ∧ a (.wire 3 63) = a (.wire 11 42) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies21, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))
  simp only [publicBatchWrapper4.copies21, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_copies22 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 3 63) = a (.wire 11 44) ∧ a (.virt 101) = a (.wire 11 45) ∧ a (.wire 3 63) = a (.wire 11 46) ∧ a (.wire 3 63) = a (.wire 11 48) ∧ a (.virt 102) = a (.wire 11 49) ∧ a (.wire 3 63) = a (.wire 11 50) ∧ a (.wire 3 63) = a (.wire 11 52) ∧ a (.virt 103) = a (.wire 11 53) ∧ a (.wire 3 63) = a (.wire 11 54) ∧ a (.wire 3 63) = a (.wire 11 56) ∧ a (.virt 104) = a (.wire 11 57) ∧ a (.wire 3 63) = a (.wire 11 58) ∧ a (.wire 3 63) = a (.wire 11 60) ∧ a (.virt 105) = a (.wire 11 61) ∧ a (.wire 3 63) = a (.wire 11 62) ∧ a (.wire 3 63) = a (.wire 11 64) ∧ a (.virt 106) = a (.wire 11 65) ∧ a (.wire 3 63) = a (.wire 11 66) ∧ a (.wire 3 63) = a (.wire 11 68) ∧ a (.virt 107) = a (.wire 11 69) ∧ a (.wire 3 63) = a (.wire 11 70) := by
  have hc : ∀ q ∈ publicBatchWrapper4.copies22, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))
  simp only [publicBatchWrapper4.copies22, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper4_row0 : (publicBatchWrapper4 p).rows[0]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper4_row1 : (publicBatchWrapper4 p).rows[1]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper4_row2 : (publicBatchWrapper4 p).rows[2]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper4_row3 : (publicBatchWrapper4 p).rows[3]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper4_row4 : (publicBatchWrapper4 p).rows[4]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper4_row5 : (publicBatchWrapper4 p).rows[5]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper4_row6 : (publicBatchWrapper4 p).rows[6]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper4_row7 : (publicBatchWrapper4 p).rows[7]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper4_row8 : (publicBatchWrapper4 p).rows[8]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper4_row9 : (publicBatchWrapper4 p).rows[9]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper4_row10 : (publicBatchWrapper4 p).rows[10]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper4_row11 : (publicBatchWrapper4 p).rows[11]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper4_consts (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    (a (.virt 26) = 0 ∧ a (.virt 27) = 1 ∧ a (.virt 28) = 2 ∧ a (.virt 29) = 8) := by
  have hconst := h.2.2
  simp only [publicBatchWrapper4, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hconst
  obtain ⟨k0, k1, k2, k3⟩ := hconst
  exact ⟨k0, k1, k2, k3⟩

theorem publicBatchWrapper4_f0 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 0) = a (.virt 28) := by
  have c0 := (publicBatchWrapper4_copies0 a h).1
  exact c0

theorem publicBatchWrapper4_f1 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 30) = a (.virt 28) := by
  have c1 := (publicBatchWrapper4_copies0 a h).2.1
  exact c1

theorem publicBatchWrapper4_f2 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 56) = a (.virt 28) := by
  have c2 := (publicBatchWrapper4_copies0 a h).2.2.1
  exact c2

theorem publicBatchWrapper4_f3 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.virt 82) = a (.virt 28) := by
  have c3 := (publicBatchWrapper4_copies0 a h).2.2.2.1
  exact c3

theorem publicBatchWrapper4_f4 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 3)) (a (.virt 26)) (a (.virt 119)) (a (.virt 120)) := by
  have c4 := (publicBatchWrapper4_copies0 a h).2.2.2.2.1
  have c5 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.1
  have c6 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.1
  have c7 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.1
  have c8 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.1
  have c9 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.1
  have c10 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c12 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_0_4 := arithEq_of_rows h (i := 4) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_4
  simp only [← c7, ← c8, ← c9] at e_0_4
  have e_0_5 := arithEq_of_rows h (i := 5) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_5
  simp only [← c10, ← c11, ← c12] at e_0_5
  have e_1_0 := arithEq_of_rows h (i := 0) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_0
  simp only [← c4, k1, ← c5, k1, ← c6] at e_1_0
  have e_1_1 := arithEq_of_rows h (i := 1) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_1
  simp only [← c13, ← c14, k1, ← c15] at e_1_1
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_0_4
    linear_combination c16.trans k0 - hc
  · have hc := e_1_1
    simp only [e_1_0, e_0_5] at hc
    linear_combination c17.trans k0 - hc

theorem publicBatchWrapper4_f5 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 4)) (a (.virt 26)) (a (.virt 121)) (a (.virt 122)) := by
  have c18 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31 := (publicBatchWrapper4_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_0_6 := arithEq_of_rows h (i := 6) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_6
  simp only [← c21, ← c22, ← c23] at e_0_6
  have e_0_7 := arithEq_of_rows h (i := 7) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_7
  simp only [← c24, ← c25, ← c26] at e_0_7
  have e_1_2 := arithEq_of_rows h (i := 2) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_2
  simp only [← c18, k1, ← c19, k1, ← c20] at e_1_2
  have e_1_3 := arithEq_of_rows h (i := 3) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_3
  simp only [← c27, ← c28, k1, ← c29] at e_1_3
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_0_6
    linear_combination c30.trans k0 - hc
  · have hc := e_1_3
    simp only [e_1_2, e_0_7] at hc
    linear_combination c31.trans k0 - hc

theorem publicBatchWrapper4_f6 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 5)) (a (.virt 26)) (a (.virt 123)) (a (.virt 124)) := by
  have c32 := (publicBatchWrapper4_copies1 a h).1
  have c33 := (publicBatchWrapper4_copies1 a h).2.1
  have c34 := (publicBatchWrapper4_copies1 a h).2.2.1
  have c35 := (publicBatchWrapper4_copies1 a h).2.2.2.1
  have c36 := (publicBatchWrapper4_copies1 a h).2.2.2.2.1
  have c37 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.1
  have c38 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.1
  have c39 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.1
  have c40 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.1
  have c41 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.1
  have c42 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_0_8 := arithEq_of_rows h (i := 8) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_8
  simp only [← c35, ← c36, ← c37] at e_0_8
  have e_0_9 := arithEq_of_rows h (i := 9) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_9
  simp only [← c38, ← c39, ← c40] at e_0_9
  have e_1_4 := arithEq_of_rows h (i := 4) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_4
  simp only [← c32, k1, ← c33, k1, ← c34] at e_1_4
  have e_1_5 := arithEq_of_rows h (i := 5) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_5
  simp only [← c41, ← c42, k1, ← c43] at e_1_5
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_0_8
    linear_combination c44.trans k0 - hc
  · have hc := e_1_5
    simp only [e_1_4, e_0_9] at hc
    linear_combination c45.trans k0 - hc

theorem publicBatchWrapper4_f7 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 6)) (a (.virt 26)) (a (.virt 125)) (a (.virt 126)) := by
  have c46 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_0_10 := arithEq_of_rows h (i := 10) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_10
  simp only [← c49, ← c50, ← c51] at e_0_10
  have e_0_11 := arithEq_of_rows h (i := 11) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_11
  simp only [← c52, ← c53, ← c54] at e_0_11
  have e_1_6 := arithEq_of_rows h (i := 6) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_6
  simp only [← c46, k1, ← c47, k1, ← c48] at e_1_6
  have e_1_7 := arithEq_of_rows h (i := 7) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_7
  simp only [← c55, ← c56, k1, ← c57] at e_1_7
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_0_10
    linear_combination c58.trans k0 - hc
  · have hc := e_1_7
    simp only [e_1_6, e_0_11] at hc
    linear_combination c59.trans k0 - hc

theorem publicBatchWrapper4_f8 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 0 51) = band (a (.virt 119)) (a (.virt 121)) := by
  have c60 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_0_12 := arithEq_of_rows h (i := 12) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_12
  simp only [← c60, ← c61, ← c62] at e_0_12
  have hr := e_0_12
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f9 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 0 55) = band (a (.virt 123)) (a (.virt 125)) := by
  have c63 := (publicBatchWrapper4_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64 := (publicBatchWrapper4_copies2 a h).1
  have c65 := (publicBatchWrapper4_copies2 a h).2.1
  have e_0_13 := arithEq_of_rows h (i := 13) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_13
  simp only [← c63, ← c64, ← c65] at e_0_13
  have hr := e_0_13
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f10 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 0 59) = band (a (.wire 0 51)) (a (.wire 0 55)) := by
  have c66 := (publicBatchWrapper4_copies2 a h).2.2.1
  have c67 := (publicBatchWrapper4_copies2 a h).2.2.2.1
  have c68 := (publicBatchWrapper4_copies2 a h).2.2.2.2.1
  have e_0_14 := arithEq_of_rows h (i := 14) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_14
  simp only [← c66, ← c67, ← c68] at e_0_14
  have hr := e_0_14
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f11 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 1 35) = bnot (a (.wire 0 59)) := by
  have c69 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.1
  have c70 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.1
  have c71 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_1_8 := arithEq_of_rows h (i := 8) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_8
  simp only [← c69, k1, ← c70, k1, ← c71] at e_1_8
  have hr := e_1_8
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper4_f12 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 33)) (a (.virt 26)) (a (.virt 127)) (a (.virt 128)) := by
  have c72 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.1
  have c73 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.1
  have c74 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.1
  have c75 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c76 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c77 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c78 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c79 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c80 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c81 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c82 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c83 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c84 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c85 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_0_15 := arithEq_of_rows h (i := 15) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_15
  simp only [← c75, ← c76, ← c77] at e_0_15
  have e_0_16 := arithEq_of_rows h (i := 16) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_16
  simp only [← c78, ← c79, ← c80] at e_0_16
  have e_1_9 := arithEq_of_rows h (i := 9) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_9
  simp only [← c72, k1, ← c73, k1, ← c74] at e_1_9
  have e_1_10 := arithEq_of_rows h (i := 10) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_10
  simp only [← c81, ← c82, k1, ← c83] at e_1_10
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_0_15
    linear_combination c84.trans k0 - hc
  · have hc := e_1_10
    simp only [e_1_9, e_0_16] at hc
    linear_combination c85.trans k0 - hc

theorem publicBatchWrapper4_f13 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 34)) (a (.virt 26)) (a (.virt 129)) (a (.virt 130)) := by
  have c86 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c87 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c88 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c89 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c90 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c91 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c92 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c93 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c94 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c95 := (publicBatchWrapper4_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c96 := (publicBatchWrapper4_copies3 a h).1
  have c97 := (publicBatchWrapper4_copies3 a h).2.1
  have c98 := (publicBatchWrapper4_copies3 a h).2.2.1
  have c99 := (publicBatchWrapper4_copies3 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_0_17 := arithEq_of_rows h (i := 17) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_17
  simp only [← c89, ← c90, ← c91] at e_0_17
  have e_0_18 := arithEq_of_rows h (i := 18) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_18
  simp only [← c92, ← c93, ← c94] at e_0_18
  have e_1_11 := arithEq_of_rows h (i := 11) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_11
  simp only [← c86, k1, ← c87, k1, ← c88] at e_1_11
  have e_1_12 := arithEq_of_rows h (i := 12) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_12
  simp only [← c95, ← c96, k1, ← c97] at e_1_12
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_0_17
    linear_combination c98.trans k0 - hc
  · have hc := e_1_12
    simp only [e_1_11, e_0_18] at hc
    linear_combination c99.trans k0 - hc

theorem publicBatchWrapper4_f14 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 35)) (a (.virt 26)) (a (.virt 131)) (a (.virt 132)) := by
  have c100 := (publicBatchWrapper4_copies3 a h).2.2.2.2.1
  have c101 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.1
  have c102 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.1
  have c103 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.1
  have c104 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.1
  have c105 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.1
  have c106 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.1
  have c107 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c108 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c109 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c110 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c111 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c112 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c113 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_0_19 := arithEq_of_rows h (i := 19) publicBatchWrapper4_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_19
  simp only [← c103, ← c104, ← c105] at e_0_19
  have e_1_13 := arithEq_of_rows h (i := 13) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_13
  simp only [← c100, k1, ← c101, k1, ← c102] at e_1_13
  have e_1_14 := arithEq_of_rows h (i := 14) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_14
  simp only [← c109, ← c110, k1, ← c111] at e_1_14
  have e_2_0 := arithEq_of_rows h (i := 0) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_0
  simp only [← c106, ← c107, ← c108] at e_2_0
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_0_19
    linear_combination c112.trans k0 - hc
  · have hc := e_1_14
    simp only [e_1_13, e_2_0] at hc
    linear_combination c113.trans k0 - hc

theorem publicBatchWrapper4_f15 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 36)) (a (.virt 26)) (a (.virt 133)) (a (.virt 134)) := by
  have c114 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c115 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c116 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c117 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c118 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c119 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c120 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c121 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c122 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c123 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c124 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c125 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c126 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c127 := (publicBatchWrapper4_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_1_15 := arithEq_of_rows h (i := 15) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_15
  simp only [← c114, k1, ← c115, k1, ← c116] at e_1_15
  have e_1_16 := arithEq_of_rows h (i := 16) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_16
  simp only [← c123, ← c124, k1, ← c125] at e_1_16
  have e_2_1 := arithEq_of_rows h (i := 1) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_1
  simp only [← c117, ← c118, ← c119] at e_2_1
  have e_2_2 := arithEq_of_rows h (i := 2) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_2
  simp only [← c120, ← c121, ← c122] at e_2_2
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_2_1
    linear_combination c126.trans k0 - hc
  · have hc := e_1_16
    simp only [e_1_15, e_2_2] at hc
    linear_combination c127.trans k0 - hc

theorem publicBatchWrapper4_f16 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 2 15) = band (a (.virt 127)) (a (.virt 129)) := by
  have c128 := (publicBatchWrapper4_copies4 a h).1
  have c129 := (publicBatchWrapper4_copies4 a h).2.1
  have c130 := (publicBatchWrapper4_copies4 a h).2.2.1
  have e_2_3 := arithEq_of_rows h (i := 3) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_3
  simp only [← c128, ← c129, ← c130] at e_2_3
  have hr := e_2_3
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f17 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 2 19) = band (a (.virt 131)) (a (.virt 133)) := by
  have c131 := (publicBatchWrapper4_copies4 a h).2.2.2.1
  have c132 := (publicBatchWrapper4_copies4 a h).2.2.2.2.1
  have c133 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.1
  have e_2_4 := arithEq_of_rows h (i := 4) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_4
  simp only [← c131, ← c132, ← c133] at e_2_4
  have hr := e_2_4
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f18 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 2 23) = band (a (.wire 2 15)) (a (.wire 2 19)) := by
  have c134 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.1
  have c135 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.1
  have c136 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.1
  have e_2_5 := arithEq_of_rows h (i := 5) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_5
  simp only [← c134, ← c135, ← c136] at e_2_5
  have hr := e_2_5
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f19 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 1 71) = bnot (a (.wire 2 23)) := by
  have c137 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.1
  have c138 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.1
  have c139 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_1_17 := arithEq_of_rows h (i := 17) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_17
  simp only [← c137, k1, ← c138, k1, ← c139] at e_1_17
  have hr := e_1_17
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper4_f20 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 59)) (a (.virt 26)) (a (.virt 135)) (a (.virt 136)) := by
  have c140 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c141 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c142 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c143 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c144 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c145 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c146 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c147 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c148 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c149 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c150 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c151 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c152 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c153 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_1_18 := arithEq_of_rows h (i := 18) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_18
  simp only [← c140, k1, ← c141, k1, ← c142] at e_1_18
  have e_1_19 := arithEq_of_rows h (i := 19) publicBatchWrapper4_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_19
  simp only [← c149, ← c150, k1, ← c151] at e_1_19
  have e_2_6 := arithEq_of_rows h (i := 6) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_6
  simp only [← c143, ← c144, ← c145] at e_2_6
  have e_2_7 := arithEq_of_rows h (i := 7) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_7
  simp only [← c146, ← c147, ← c148] at e_2_7
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_2_6
    linear_combination c152.trans k0 - hc
  · have hc := e_1_19
    simp only [e_1_18, e_2_7] at hc
    linear_combination c153.trans k0 - hc

theorem publicBatchWrapper4_f21 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 60)) (a (.virt 26)) (a (.virt 137)) (a (.virt 138)) := by
  have c154 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c155 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c156 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c157 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c158 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c159 := (publicBatchWrapper4_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c160 := (publicBatchWrapper4_copies5 a h).1
  have c161 := (publicBatchWrapper4_copies5 a h).2.1
  have c162 := (publicBatchWrapper4_copies5 a h).2.2.1
  have c163 := (publicBatchWrapper4_copies5 a h).2.2.2.1
  have c164 := (publicBatchWrapper4_copies5 a h).2.2.2.2.1
  have c165 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.1
  have c166 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.1
  have c167 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_2_8 := arithEq_of_rows h (i := 8) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_8
  simp only [← c157, ← c158, ← c159] at e_2_8
  have e_2_9 := arithEq_of_rows h (i := 9) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_9
  simp only [← c160, ← c161, ← c162] at e_2_9
  have e_3_0 := arithEq_of_rows h (i := 0) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_0
  simp only [← c154, k1, ← c155, k1, ← c156] at e_3_0
  have e_3_1 := arithEq_of_rows h (i := 1) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_1
  simp only [← c163, ← c164, k1, ← c165] at e_3_1
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_2_8
    linear_combination c166.trans k0 - hc
  · have hc := e_3_1
    simp only [e_3_0, e_2_9] at hc
    linear_combination c167.trans k0 - hc

theorem publicBatchWrapper4_f22 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 61)) (a (.virt 26)) (a (.virt 139)) (a (.virt 140)) := by
  have c168 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.1
  have c169 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.1
  have c170 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.1
  have c171 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c172 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c173 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c174 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c175 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c176 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c177 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c178 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c179 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c180 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c181 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_2_10 := arithEq_of_rows h (i := 10) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_10
  simp only [← c171, ← c172, ← c173] at e_2_10
  have e_2_11 := arithEq_of_rows h (i := 11) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_11
  simp only [← c174, ← c175, ← c176] at e_2_11
  have e_3_2 := arithEq_of_rows h (i := 2) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_2
  simp only [← c168, k1, ← c169, k1, ← c170] at e_3_2
  have e_3_3 := arithEq_of_rows h (i := 3) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_3
  simp only [← c177, ← c178, k1, ← c179] at e_3_3
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_2_10
    linear_combination c180.trans k0 - hc
  · have hc := e_3_3
    simp only [e_3_2, e_2_11] at hc
    linear_combination c181.trans k0 - hc

theorem publicBatchWrapper4_f23 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 62)) (a (.virt 26)) (a (.virt 141)) (a (.virt 142)) := by
  have c182 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c183 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c184 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c185 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c186 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c187 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c188 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c189 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c190 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c191 := (publicBatchWrapper4_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c192 := (publicBatchWrapper4_copies6 a h).1
  have c193 := (publicBatchWrapper4_copies6 a h).2.1
  have c194 := (publicBatchWrapper4_copies6 a h).2.2.1
  have c195 := (publicBatchWrapper4_copies6 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_2_12 := arithEq_of_rows h (i := 12) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_12
  simp only [← c185, ← c186, ← c187] at e_2_12
  have e_2_13 := arithEq_of_rows h (i := 13) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_13
  simp only [← c188, ← c189, ← c190] at e_2_13
  have e_3_4 := arithEq_of_rows h (i := 4) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_4
  simp only [← c182, k1, ← c183, k1, ← c184] at e_3_4
  have e_3_5 := arithEq_of_rows h (i := 5) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_5
  simp only [← c191, ← c192, k1, ← c193] at e_3_5
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_2_12
    linear_combination c194.trans k0 - hc
  · have hc := e_3_5
    simp only [e_3_4, e_2_13] at hc
    linear_combination c195.trans k0 - hc

theorem publicBatchWrapper4_f24 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 2 59) = band (a (.virt 135)) (a (.virt 137)) := by
  have c196 := (publicBatchWrapper4_copies6 a h).2.2.2.2.1
  have c197 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.1
  have c198 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.1
  have e_2_14 := arithEq_of_rows h (i := 14) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_14
  simp only [← c196, ← c197, ← c198] at e_2_14
  have hr := e_2_14
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f25 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 2 63) = band (a (.virt 139)) (a (.virt 141)) := by
  have c199 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.1
  have c200 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.1
  have c201 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.1
  have e_2_15 := arithEq_of_rows h (i := 15) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_15
  simp only [← c199, ← c200, ← c201] at e_2_15
  have hr := e_2_15
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f26 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 2 67) = band (a (.wire 2 59)) (a (.wire 2 63)) := by
  have c202 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.1
  have c203 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c204 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_2_16 := arithEq_of_rows h (i := 16) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_16
  simp only [← c202, ← c203, ← c204] at e_2_16
  have hr := e_2_16
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f27 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 3 27) = bnot (a (.wire 2 67)) := by
  have c205 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c206 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c207 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_3_6 := arithEq_of_rows h (i := 6) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_6
  simp only [← c205, k1, ← c206, k1, ← c207] at e_3_6
  have hr := e_3_6
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper4_f28 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 85)) (a (.virt 26)) (a (.virt 143)) (a (.virt 144)) := by
  have c208 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c209 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c210 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c211 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c212 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c213 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c214 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c215 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c216 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c217 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c218 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c219 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c220 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c221 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_2_17 := arithEq_of_rows h (i := 17) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_17
  simp only [← c211, ← c212, ← c213] at e_2_17
  have e_2_18 := arithEq_of_rows h (i := 18) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_18
  simp only [← c214, ← c215, ← c216] at e_2_18
  have e_3_7 := arithEq_of_rows h (i := 7) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_7
  simp only [← c208, k1, ← c209, k1, ← c210] at e_3_7
  have e_3_8 := arithEq_of_rows h (i := 8) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_8
  simp only [← c217, ← c218, k1, ← c219] at e_3_8
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_2_17
    linear_combination c220.trans k0 - hc
  · have hc := e_3_8
    simp only [e_3_7, e_2_18] at hc
    linear_combination c221.trans k0 - hc

theorem publicBatchWrapper4_f29 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 86)) (a (.virt 26)) (a (.virt 145)) (a (.virt 146)) := by
  have c222 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c223 := (publicBatchWrapper4_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c224 := (publicBatchWrapper4_copies7 a h).1
  have c225 := (publicBatchWrapper4_copies7 a h).2.1
  have c226 := (publicBatchWrapper4_copies7 a h).2.2.1
  have c227 := (publicBatchWrapper4_copies7 a h).2.2.2.1
  have c228 := (publicBatchWrapper4_copies7 a h).2.2.2.2.1
  have c229 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.1
  have c230 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.1
  have c231 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.1
  have c232 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.1
  have c233 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.1
  have c234 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.1
  have c235 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_2_19 := arithEq_of_rows h (i := 19) publicBatchWrapper4_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_19
  simp only [← c225, ← c226, ← c227] at e_2_19
  have e_3_9 := arithEq_of_rows h (i := 9) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_9
  simp only [← c222, k1, ← c223, k1, ← c224] at e_3_9
  have e_3_10 := arithEq_of_rows h (i := 10) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_10
  simp only [← c231, ← c232, k1, ← c233] at e_3_10
  have e_4_0 := arithEq_of_rows h (i := 0) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_0
  simp only [← c228, ← c229, ← c230] at e_4_0
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_2_19
    linear_combination c234.trans k0 - hc
  · have hc := e_3_10
    simp only [e_3_9, e_4_0] at hc
    linear_combination c235.trans k0 - hc

theorem publicBatchWrapper4_f30 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 87)) (a (.virt 26)) (a (.virt 147)) (a (.virt 148)) := by
  have c236 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c237 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c238 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c239 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c240 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c241 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c242 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c243 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c244 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c245 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c246 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c247 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c248 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c249 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_3_11 := arithEq_of_rows h (i := 11) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_11
  simp only [← c236, k1, ← c237, k1, ← c238] at e_3_11
  have e_3_12 := arithEq_of_rows h (i := 12) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_12
  simp only [← c245, ← c246, k1, ← c247] at e_3_12
  have e_4_1 := arithEq_of_rows h (i := 1) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_1
  simp only [← c239, ← c240, ← c241] at e_4_1
  have e_4_2 := arithEq_of_rows h (i := 2) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_2
  simp only [← c242, ← c243, ← c244] at e_4_2
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_4_1
    linear_combination c248.trans k0 - hc
  · have hc := e_3_12
    simp only [e_3_11, e_4_2] at hc
    linear_combination c249.trans k0 - hc

theorem publicBatchWrapper4_f31 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    IsEqual (a (.virt 88)) (a (.virt 26)) (a (.virt 149)) (a (.virt 150)) := by
  have c250 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c251 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c252 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c253 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c254 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c255 := (publicBatchWrapper4_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c256 := (publicBatchWrapper4_copies8 a h).1
  have c257 := (publicBatchWrapper4_copies8 a h).2.1
  have c258 := (publicBatchWrapper4_copies8 a h).2.2.1
  have c259 := (publicBatchWrapper4_copies8 a h).2.2.2.1
  have c260 := (publicBatchWrapper4_copies8 a h).2.2.2.2.1
  have c261 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.1
  have c262 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.1
  have c263 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_3_13 := arithEq_of_rows h (i := 13) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_13
  simp only [← c250, k1, ← c251, k1, ← c252] at e_3_13
  have e_3_14 := arithEq_of_rows h (i := 14) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_14
  simp only [← c259, ← c260, k1, ← c261] at e_3_14
  have e_4_3 := arithEq_of_rows h (i := 3) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_3
  simp only [← c253, ← c254, ← c255] at e_4_3
  have e_4_4 := arithEq_of_rows h (i := 4) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_4
  simp only [← c256, ← c257, ← c258] at e_4_4
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_4_3
    linear_combination c262.trans k0 - hc
  · have hc := e_3_14
    simp only [e_3_13, e_4_4] at hc
    linear_combination c263.trans k0 - hc

theorem publicBatchWrapper4_f32 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 23) = band (a (.virt 143)) (a (.virt 145)) := by
  have c264 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.1
  have c265 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.1
  have c266 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_4_5 := arithEq_of_rows h (i := 5) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_5
  simp only [← c264, ← c265, ← c266] at e_4_5
  have hr := e_4_5
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f33 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 27) = band (a (.virt 147)) (a (.virt 149)) := by
  have c267 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c268 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c269 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_6 := arithEq_of_rows h (i := 6) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_6
  simp only [← c267, ← c268, ← c269] at e_4_6
  have hr := e_4_6
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f34 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 31) = band (a (.wire 4 23)) (a (.wire 4 27)) := by
  have c270 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c271 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c272 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_7 := arithEq_of_rows h (i := 7) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_7
  simp only [← c270, ← c271, ← c272] at e_4_7
  have hr := e_4_7
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f35 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 3 63) = bnot (a (.wire 4 31)) := by
  have c273 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c274 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c275 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_3_15 := arithEq_of_rows h (i := 15) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_15
  simp only [← c273, k1, ← c274, k1, ← c275] at e_3_15
  have hr := e_3_15
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper4_f36 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 3 67) = a (.virt 1) - a (.virt 112) := by
  have c276 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c277 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c278 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_3_16 := arithEq_of_rows h (i := 16) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_16
  simp only [← c276, ← c277, k1, ← c278] at e_3_16
  have hr := e_3_16
  linear_combination hr

theorem publicBatchWrapper4_f37 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 35) = a (.wire 1 35) * a (.wire 3 67) := by
  have c279 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c280 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c281 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_8 := arithEq_of_rows h (i := 8) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_8
  simp only [← c279, ← c280, ← c281] at e_4_8
  have hr := e_4_8
  linear_combination hr

theorem publicBatchWrapper4_f38 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 35) = a (.virt 26) := by
  have c282 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c282

theorem publicBatchWrapper4_f39 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 3 71) = a (.virt 2) - a (.virt 113) := by
  have c283 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c284 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c285 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_3_17 := arithEq_of_rows h (i := 17) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_17
  simp only [← c283, ← c284, k1, ← c285] at e_3_17
  have hr := e_3_17
  linear_combination hr

theorem publicBatchWrapper4_f40 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 39) = a (.wire 1 35) * a (.wire 3 71) := by
  have c286 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c287 := (publicBatchWrapper4_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c288 := (publicBatchWrapper4_copies9 a h).1
  have e_4_9 := arithEq_of_rows h (i := 9) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_9
  simp only [← c286, ← c287, ← c288] at e_4_9
  have hr := e_4_9
  linear_combination hr

theorem publicBatchWrapper4_f41 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 39) = a (.virt 26) := by
  have c289 := (publicBatchWrapper4_copies9 a h).2.1
  exact c289

theorem publicBatchWrapper4_f42 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 3 75) = a (.virt 3) - a (.virt 114) := by
  have c290 := (publicBatchWrapper4_copies9 a h).2.2.1
  have c291 := (publicBatchWrapper4_copies9 a h).2.2.2.1
  have c292 := (publicBatchWrapper4_copies9 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_3_18 := arithEq_of_rows h (i := 18) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_18
  simp only [← c290, ← c291, k1, ← c292] at e_3_18
  have hr := e_3_18
  linear_combination hr

theorem publicBatchWrapper4_f43 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 43) = a (.wire 1 35) * a (.wire 3 75) := by
  have c293 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.1
  have c294 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.1
  have c295 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.1
  have e_4_10 := arithEq_of_rows h (i := 10) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_10
  simp only [← c293, ← c294, ← c295] at e_4_10
  have hr := e_4_10
  linear_combination hr

theorem publicBatchWrapper4_f44 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 43) = a (.virt 26) := by
  have c296 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.1
  exact c296

theorem publicBatchWrapper4_f45 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 3 79) = a (.virt 4) - a (.virt 115) := by
  have c297 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.1
  have c298 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.1
  have c299 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_3_19 := arithEq_of_rows h (i := 19) publicBatchWrapper4_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_19
  simp only [← c297, ← c298, k1, ← c299] at e_3_19
  have hr := e_3_19
  linear_combination hr

theorem publicBatchWrapper4_f46 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 47) = a (.wire 1 35) * a (.wire 3 79) := by
  have c300 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c301 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c302 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_11 := arithEq_of_rows h (i := 11) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_11
  simp only [← c300, ← c301, ← c302] at e_4_11
  have hr := e_4_11
  linear_combination hr

theorem publicBatchWrapper4_f47 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 47) = a (.virt 26) := by
  have c303 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c303

theorem publicBatchWrapper4_f48 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 3) = a (.virt 5) - a (.virt 116) := by
  have c304 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c305 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c306 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_0 := arithEq_of_rows h (i := 0) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_0
  simp only [← c304, ← c305, k1, ← c306] at e_5_0
  have hr := e_5_0
  linear_combination hr

theorem publicBatchWrapper4_f49 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 51) = a (.wire 1 35) * a (.wire 5 3) := by
  have c307 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c308 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c309 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_12 := arithEq_of_rows h (i := 12) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_12
  simp only [← c307, ← c308, ← c309] at e_4_12
  have hr := e_4_12
  linear_combination hr

theorem publicBatchWrapper4_f50 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 51) = a (.virt 26) := by
  have c310 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c310

theorem publicBatchWrapper4_f51 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 7) = a (.virt 6) - a (.virt 117) := by
  have c311 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c312 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c313 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_1 := arithEq_of_rows h (i := 1) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_1
  simp only [← c311, ← c312, k1, ← c313] at e_5_1
  have hr := e_5_1
  linear_combination hr

theorem publicBatchWrapper4_f52 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 55) = a (.wire 1 35) * a (.wire 5 7) := by
  have c314 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c315 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c316 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_13 := arithEq_of_rows h (i := 13) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_13
  simp only [← c314, ← c315, ← c316] at e_4_13
  have hr := e_4_13
  linear_combination hr

theorem publicBatchWrapper4_f53 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 55) = a (.virt 26) := by
  have c317 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c317

theorem publicBatchWrapper4_f54 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 11) = a (.virt 7) - a (.virt 118) := by
  have c318 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c319 := (publicBatchWrapper4_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c320 := (publicBatchWrapper4_copies10 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_2 := arithEq_of_rows h (i := 2) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_2
  simp only [← c318, ← c319, k1, ← c320] at e_5_2
  have hr := e_5_2
  linear_combination hr

theorem publicBatchWrapper4_f55 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 59) = a (.wire 1 35) * a (.wire 5 11) := by
  have c321 := (publicBatchWrapper4_copies10 a h).2.1
  have c322 := (publicBatchWrapper4_copies10 a h).2.2.1
  have c323 := (publicBatchWrapper4_copies10 a h).2.2.2.1
  have e_4_14 := arithEq_of_rows h (i := 14) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_14
  simp only [← c321, ← c322, ← c323] at e_4_14
  have hr := e_4_14
  linear_combination hr

theorem publicBatchWrapper4_f56 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 59) = a (.virt 26) := by
  have c324 := (publicBatchWrapper4_copies10 a h).2.2.2.2.1
  exact c324

theorem publicBatchWrapper4_f57 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 15) = a (.virt 31) - a (.virt 112) := by
  have c325 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.1
  have c326 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.1
  have c327 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_3 := arithEq_of_rows h (i := 3) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_3
  simp only [← c325, ← c326, k1, ← c327] at e_5_3
  have hr := e_5_3
  linear_combination hr

theorem publicBatchWrapper4_f58 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 63) = a (.wire 1 71) * a (.wire 5 15) := by
  have c328 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.1
  have c329 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.1
  have c330 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_4_15 := arithEq_of_rows h (i := 15) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_15
  simp only [← c328, ← c329, ← c330] at e_4_15
  have hr := e_4_15
  linear_combination hr

theorem publicBatchWrapper4_f59 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 63) = a (.virt 26) := by
  have c331 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c331

theorem publicBatchWrapper4_f60 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 19) = a (.virt 32) - a (.virt 113) := by
  have c332 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c333 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c334 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_4 := arithEq_of_rows h (i := 4) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_4
  simp only [← c332, ← c333, k1, ← c334] at e_5_4
  have hr := e_5_4
  linear_combination hr

theorem publicBatchWrapper4_f61 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 67) = a (.wire 1 71) * a (.wire 5 19) := by
  have c335 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c336 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c337 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_16 := arithEq_of_rows h (i := 16) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_16
  simp only [← c335, ← c336, ← c337] at e_4_16
  have hr := e_4_16
  linear_combination hr

theorem publicBatchWrapper4_f62 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 67) = a (.virt 26) := by
  have c338 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c338

theorem publicBatchWrapper4_f63 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 23) = a (.virt 33) - a (.virt 114) := by
  have c339 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c340 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c341 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_5 := arithEq_of_rows h (i := 5) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_5
  simp only [← c339, ← c340, k1, ← c341] at e_5_5
  have hr := e_5_5
  linear_combination hr

theorem publicBatchWrapper4_f64 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 71) = a (.wire 1 71) * a (.wire 5 23) := by
  have c342 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c343 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c344 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_4_17 := arithEq_of_rows h (i := 17) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_17
  simp only [← c342, ← c343, ← c344] at e_4_17
  have hr := e_4_17
  linear_combination hr

theorem publicBatchWrapper4_f65 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 71) = a (.virt 26) := by
  have c345 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c345

theorem publicBatchWrapper4_f66 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 27) = a (.virt 34) - a (.virt 115) := by
  have c346 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c347 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c348 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_6 := arithEq_of_rows h (i := 6) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_6
  simp only [← c346, ← c347, k1, ← c348] at e_5_6
  have hr := e_5_6
  linear_combination hr

theorem publicBatchWrapper4_f67 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 75) = a (.wire 1 71) * a (.wire 5 27) := by
  have c349 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c350 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c351 := (publicBatchWrapper4_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_4_18 := arithEq_of_rows h (i := 18) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_18
  simp only [← c349, ← c350, ← c351] at e_4_18
  have hr := e_4_18
  linear_combination hr

theorem publicBatchWrapper4_f68 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 75) = a (.virt 26) := by
  have c352 := (publicBatchWrapper4_copies11 a h).1
  exact c352

theorem publicBatchWrapper4_f69 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 31) = a (.virt 35) - a (.virt 116) := by
  have c353 := (publicBatchWrapper4_copies11 a h).2.1
  have c354 := (publicBatchWrapper4_copies11 a h).2.2.1
  have c355 := (publicBatchWrapper4_copies11 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_7 := arithEq_of_rows h (i := 7) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_7
  simp only [← c353, ← c354, k1, ← c355] at e_5_7
  have hr := e_5_7
  linear_combination hr

theorem publicBatchWrapper4_f70 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 79) = a (.wire 1 71) * a (.wire 5 31) := by
  have c356 := (publicBatchWrapper4_copies11 a h).2.2.2.2.1
  have c357 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.1
  have c358 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.1
  have e_4_19 := arithEq_of_rows h (i := 19) publicBatchWrapper4_row4 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_4_19
  simp only [← c356, ← c357, ← c358] at e_4_19
  have hr := e_4_19
  linear_combination hr

theorem publicBatchWrapper4_f71 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 4 79) = a (.virt 26) := by
  have c359 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.1
  exact c359

theorem publicBatchWrapper4_f72 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 35) = a (.virt 36) - a (.virt 117) := by
  have c360 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.1
  have c361 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.1
  have c362 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_8 := arithEq_of_rows h (i := 8) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_8
  simp only [← c360, ← c361, k1, ← c362] at e_5_8
  have hr := e_5_8
  linear_combination hr

theorem publicBatchWrapper4_f73 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 3) = a (.wire 1 71) * a (.wire 5 35) := by
  have c363 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c364 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c365 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_0 := arithEq_of_rows h (i := 0) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_0
  simp only [← c363, ← c364, ← c365] at e_6_0
  have hr := e_6_0
  linear_combination hr

theorem publicBatchWrapper4_f74 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 3) = a (.virt 26) := by
  have c366 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c366

theorem publicBatchWrapper4_f75 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 39) = a (.virt 37) - a (.virt 118) := by
  have c367 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c368 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c369 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_9 := arithEq_of_rows h (i := 9) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_9
  simp only [← c367, ← c368, k1, ← c369] at e_5_9
  have hr := e_5_9
  linear_combination hr

theorem publicBatchWrapper4_f76 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 7) = a (.wire 1 71) * a (.wire 5 39) := by
  have c370 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c371 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c372 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_1 := arithEq_of_rows h (i := 1) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_1
  simp only [← c370, ← c371, ← c372] at e_6_1
  have hr := e_6_1
  linear_combination hr

theorem publicBatchWrapper4_f77 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 7) = a (.virt 26) := by
  have c373 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c373

theorem publicBatchWrapper4_f78 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 43) = a (.virt 57) - a (.virt 112) := by
  have c374 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c375 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c376 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_10 := arithEq_of_rows h (i := 10) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_10
  simp only [← c374, ← c375, k1, ← c376] at e_5_10
  have hr := e_5_10
  linear_combination hr

theorem publicBatchWrapper4_f79 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 11) = a (.wire 3 27) * a (.wire 5 43) := by
  have c377 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c378 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c379 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_2 := arithEq_of_rows h (i := 2) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_2
  simp only [← c377, ← c378, ← c379] at e_6_2
  have hr := e_6_2
  linear_combination hr

theorem publicBatchWrapper4_f80 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 11) = a (.virt 26) := by
  have c380 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c380

theorem publicBatchWrapper4_f81 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 47) = a (.virt 58) - a (.virt 113) := by
  have c381 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c382 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c383 := (publicBatchWrapper4_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_11 := arithEq_of_rows h (i := 11) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_11
  simp only [← c381, ← c382, k1, ← c383] at e_5_11
  have hr := e_5_11
  linear_combination hr

theorem publicBatchWrapper4_f82 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 15) = a (.wire 3 27) * a (.wire 5 47) := by
  have c384 := (publicBatchWrapper4_copies12 a h).1
  have c385 := (publicBatchWrapper4_copies12 a h).2.1
  have c386 := (publicBatchWrapper4_copies12 a h).2.2.1
  have e_6_3 := arithEq_of_rows h (i := 3) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_3
  simp only [← c384, ← c385, ← c386] at e_6_3
  have hr := e_6_3
  linear_combination hr

theorem publicBatchWrapper4_f83 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 15) = a (.virt 26) := by
  have c387 := (publicBatchWrapper4_copies12 a h).2.2.2.1
  exact c387

theorem publicBatchWrapper4_f84 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 51) = a (.virt 59) - a (.virt 114) := by
  have c388 := (publicBatchWrapper4_copies12 a h).2.2.2.2.1
  have c389 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.1
  have c390 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_12 := arithEq_of_rows h (i := 12) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_12
  simp only [← c388, ← c389, k1, ← c390] at e_5_12
  have hr := e_5_12
  linear_combination hr

theorem publicBatchWrapper4_f85 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 19) = a (.wire 3 27) * a (.wire 5 51) := by
  have c391 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.1
  have c392 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.1
  have c393 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.1
  have e_6_4 := arithEq_of_rows h (i := 4) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_4
  simp only [← c391, ← c392, ← c393] at e_6_4
  have hr := e_6_4
  linear_combination hr

theorem publicBatchWrapper4_f86 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 19) = a (.virt 26) := by
  have c394 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c394

theorem publicBatchWrapper4_f87 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 55) = a (.virt 60) - a (.virt 115) := by
  have c395 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c396 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c397 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_13 := arithEq_of_rows h (i := 13) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_13
  simp only [← c395, ← c396, k1, ← c397] at e_5_13
  have hr := e_5_13
  linear_combination hr

theorem publicBatchWrapper4_f88 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 23) = a (.wire 3 27) * a (.wire 5 55) := by
  have c398 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c399 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c400 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_5 := arithEq_of_rows h (i := 5) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_5
  simp only [← c398, ← c399, ← c400] at e_6_5
  have hr := e_6_5
  linear_combination hr

theorem publicBatchWrapper4_f89 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 23) = a (.virt 26) := by
  have c401 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c401

theorem publicBatchWrapper4_f90 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 59) = a (.virt 61) - a (.virt 116) := by
  have c402 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c403 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c404 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_14 := arithEq_of_rows h (i := 14) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_14
  simp only [← c402, ← c403, k1, ← c404] at e_5_14
  have hr := e_5_14
  linear_combination hr

theorem publicBatchWrapper4_f91 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 27) = a (.wire 3 27) * a (.wire 5 59) := by
  have c405 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c406 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c407 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_6 := arithEq_of_rows h (i := 6) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_6
  simp only [← c405, ← c406, ← c407] at e_6_6
  have hr := e_6_6
  linear_combination hr

theorem publicBatchWrapper4_f92 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 27) = a (.virt 26) := by
  have c408 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c408

theorem publicBatchWrapper4_f93 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 63) = a (.virt 62) - a (.virt 117) := by
  have c409 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c410 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c411 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_15 := arithEq_of_rows h (i := 15) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_15
  simp only [← c409, ← c410, k1, ← c411] at e_5_15
  have hr := e_5_15
  linear_combination hr

theorem publicBatchWrapper4_f94 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 31) = a (.wire 3 27) * a (.wire 5 63) := by
  have c412 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c413 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c414 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_7 := arithEq_of_rows h (i := 7) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_7
  simp only [← c412, ← c413, ← c414] at e_6_7
  have hr := e_6_7
  linear_combination hr

theorem publicBatchWrapper4_f95 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 31) = a (.virt 26) := by
  have c415 := (publicBatchWrapper4_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c415

theorem publicBatchWrapper4_f96 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 67) = a (.virt 63) - a (.virt 118) := by
  have c416 := (publicBatchWrapper4_copies13 a h).1
  have c417 := (publicBatchWrapper4_copies13 a h).2.1
  have c418 := (publicBatchWrapper4_copies13 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_16 := arithEq_of_rows h (i := 16) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_16
  simp only [← c416, ← c417, k1, ← c418] at e_5_16
  have hr := e_5_16
  linear_combination hr

theorem publicBatchWrapper4_f97 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 35) = a (.wire 3 27) * a (.wire 5 67) := by
  have c419 := (publicBatchWrapper4_copies13 a h).2.2.2.1
  have c420 := (publicBatchWrapper4_copies13 a h).2.2.2.2.1
  have c421 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.1
  have e_6_8 := arithEq_of_rows h (i := 8) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_8
  simp only [← c419, ← c420, ← c421] at e_6_8
  have hr := e_6_8
  linear_combination hr

theorem publicBatchWrapper4_f98 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 35) = a (.virt 26) := by
  have c422 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.1
  exact c422

theorem publicBatchWrapper4_f99 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 71) = a (.virt 83) - a (.virt 112) := by
  have c423 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.1
  have c424 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.1
  have c425 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_17 := arithEq_of_rows h (i := 17) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_17
  simp only [← c423, ← c424, k1, ← c425] at e_5_17
  have hr := e_5_17
  linear_combination hr

theorem publicBatchWrapper4_f100 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 39) = a (.wire 3 63) * a (.wire 5 71) := by
  have c426 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.1
  have c427 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c428 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_9 := arithEq_of_rows h (i := 9) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_9
  simp only [← c426, ← c427, ← c428] at e_6_9
  have hr := e_6_9
  linear_combination hr

theorem publicBatchWrapper4_f101 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 39) = a (.virt 26) := by
  have c429 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c429

theorem publicBatchWrapper4_f102 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 75) = a (.virt 84) - a (.virt 113) := by
  have c430 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c431 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c432 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_18 := arithEq_of_rows h (i := 18) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_18
  simp only [← c430, ← c431, k1, ← c432] at e_5_18
  have hr := e_5_18
  linear_combination hr

theorem publicBatchWrapper4_f103 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 43) = a (.wire 3 63) * a (.wire 5 75) := by
  have c433 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c434 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c435 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_10 := arithEq_of_rows h (i := 10) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_10
  simp only [← c433, ← c434, ← c435] at e_6_10
  have hr := e_6_10
  linear_combination hr

theorem publicBatchWrapper4_f104 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 43) = a (.virt 26) := by
  have c436 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c436

theorem publicBatchWrapper4_f105 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 5 79) = a (.virt 85) - a (.virt 114) := by
  have c437 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c438 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c439 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_5_19 := arithEq_of_rows h (i := 19) publicBatchWrapper4_row5 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_5_19
  simp only [← c437, ← c438, k1, ← c439] at e_5_19
  have hr := e_5_19
  linear_combination hr

theorem publicBatchWrapper4_f106 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 47) = a (.wire 3 63) * a (.wire 5 79) := by
  have c440 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c441 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c442 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_11 := arithEq_of_rows h (i := 11) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_11
  simp only [← c440, ← c441, ← c442] at e_6_11
  have hr := e_6_11
  linear_combination hr

theorem publicBatchWrapper4_f107 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 47) = a (.virt 26) := by
  have c443 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c443

theorem publicBatchWrapper4_f108 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 7 3) = a (.virt 86) - a (.virt 115) := by
  have c444 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c445 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c446 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_7_0 := arithEq_of_rows h (i := 0) publicBatchWrapper4_row7 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_7_0
  simp only [← c444, ← c445, k1, ← c446] at e_7_0
  have hr := e_7_0
  linear_combination hr

theorem publicBatchWrapper4_f109 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 51) = a (.wire 3 63) * a (.wire 7 3) := by
  have c447 := (publicBatchWrapper4_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c448 := (publicBatchWrapper4_copies14 a h).1
  have c449 := (publicBatchWrapper4_copies14 a h).2.1
  have e_6_12 := arithEq_of_rows h (i := 12) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_12
  simp only [← c447, ← c448, ← c449] at e_6_12
  have hr := e_6_12
  linear_combination hr

theorem publicBatchWrapper4_f110 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 51) = a (.virt 26) := by
  have c450 := (publicBatchWrapper4_copies14 a h).2.2.1
  exact c450

theorem publicBatchWrapper4_f111 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 7 7) = a (.virt 87) - a (.virt 116) := by
  have c451 := (publicBatchWrapper4_copies14 a h).2.2.2.1
  have c452 := (publicBatchWrapper4_copies14 a h).2.2.2.2.1
  have c453 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_7_1 := arithEq_of_rows h (i := 1) publicBatchWrapper4_row7 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_7_1
  simp only [← c451, ← c452, k1, ← c453] at e_7_1
  have hr := e_7_1
  linear_combination hr

theorem publicBatchWrapper4_f112 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 55) = a (.wire 3 63) * a (.wire 7 7) := by
  have c454 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.1
  have c455 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.1
  have c456 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.1
  have e_6_13 := arithEq_of_rows h (i := 13) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_13
  simp only [← c454, ← c455, ← c456] at e_6_13
  have hr := e_6_13
  linear_combination hr

theorem publicBatchWrapper4_f113 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 55) = a (.virt 26) := by
  have c457 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.1
  exact c457

theorem publicBatchWrapper4_f114 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 7 11) = a (.virt 88) - a (.virt 117) := by
  have c458 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.1
  have c459 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c460 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_7_2 := arithEq_of_rows h (i := 2) publicBatchWrapper4_row7 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_7_2
  simp only [← c458, ← c459, k1, ← c460] at e_7_2
  have hr := e_7_2
  linear_combination hr

theorem publicBatchWrapper4_f115 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 59) = a (.wire 3 63) * a (.wire 7 11) := by
  have c461 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c462 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c463 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_14 := arithEq_of_rows h (i := 14) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_14
  simp only [← c461, ← c462, ← c463] at e_6_14
  have hr := e_6_14
  linear_combination hr

theorem publicBatchWrapper4_f116 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 59) = a (.virt 26) := by
  have c464 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c464

theorem publicBatchWrapper4_f117 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 7 15) = a (.virt 89) - a (.virt 118) := by
  have c465 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c466 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c467 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper4_consts a h
  have e_7_3 := arithEq_of_rows h (i := 3) publicBatchWrapper4_row7 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_7_3
  simp only [← c465, ← c466, k1, ← c467] at e_7_3
  have hr := e_7_3
  linear_combination hr

theorem publicBatchWrapper4_f118 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 63) = a (.wire 3 63) * a (.wire 7 15) := by
  have c468 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c469 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c470 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_15 := arithEq_of_rows h (i := 15) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_15
  simp only [← c468, ← c469, ← c470] at e_6_15
  have hr := e_6_15
  linear_combination hr

theorem publicBatchWrapper4_f119 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 63) = a (.virt 26) := by
  have c471 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c471

theorem publicBatchWrapper4_f120 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 67) = band (a (.wire 0 59)) (a (.wire 2 23)) := by
  have c472 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c473 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c474 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_16 := arithEq_of_rows h (i := 16) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_16
  simp only [← c472, ← c473, ← c474] at e_6_16
  have hr := e_6_16
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f121 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 71) = band (a (.wire 6 67)) (a (.wire 2 67)) := by
  have c475 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c476 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c477 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_6_17 := arithEq_of_rows h (i := 17) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_17
  simp only [← c475, ← c476, ← c477] at e_6_17
  have hr := e_6_17
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f122 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 75) = band (a (.wire 6 71)) (a (.wire 4 31)) := by
  have c478 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c479 := (publicBatchWrapper4_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c480 := (publicBatchWrapper4_copies15 a h).1
  have e_6_18 := arithEq_of_rows h (i := 18) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_18
  simp only [← c478, ← c479, ← c480] at e_6_18
  have hr := e_6_18
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper4_f123 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 79) = a (.wire 6 75) * a (.virt 112) := by
  have c481 := (publicBatchWrapper4_copies15 a h).2.1
  have c482 := (publicBatchWrapper4_copies15 a h).2.2.1
  have c483 := (publicBatchWrapper4_copies15 a h).2.2.2.1
  have e_6_19 := arithEq_of_rows h (i := 19) publicBatchWrapper4_row6 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_6_19
  simp only [← c481, ← c482, ← c483] at e_6_19
  have hr := e_6_19
  linear_combination hr

theorem publicBatchWrapper4_f124 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 6 79) = a (.virt 26) := by
  have c484 := (publicBatchWrapper4_copies15 a h).2.2.2.2.1
  exact c484

theorem publicBatchWrapper4_f125 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 3) = a (.wire 6 75) * a (.virt 113) := by
  have c485 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.1
  have c486 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.1
  have c487 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.1
  have e_8_0 := arithEq_of_rows h (i := 0) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_0
  simp only [← c485, ← c486, ← c487] at e_8_0
  have hr := e_8_0
  linear_combination hr

theorem publicBatchWrapper4_f126 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 3) = a (.virt 26) := by
  have c488 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.1
  exact c488

theorem publicBatchWrapper4_f127 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 7) = a (.wire 6 75) * a (.virt 114) := by
  have c489 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.1
  have c490 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.1
  have c491 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_8_1 := arithEq_of_rows h (i := 1) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_1
  simp only [← c489, ← c490, ← c491] at e_8_1
  have hr := e_8_1
  linear_combination hr

theorem publicBatchWrapper4_f128 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 7) = a (.virt 26) := by
  have c492 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c492

theorem publicBatchWrapper4_f129 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 11) = a (.wire 6 75) * a (.virt 115) := by
  have c493 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c494 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c495 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_8_2 := arithEq_of_rows h (i := 2) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_2
  simp only [← c493, ← c494, ← c495] at e_8_2
  have hr := e_8_2
  linear_combination hr

theorem publicBatchWrapper4_f130 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 11) = a (.virt 26) := by
  have c496 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c496

theorem publicBatchWrapper4_f131 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 15) = a (.wire 6 75) * a (.virt 116) := by
  have c497 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c498 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c499 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_8_3 := arithEq_of_rows h (i := 3) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_3
  simp only [← c497, ← c498, ← c499] at e_8_3
  have hr := e_8_3
  linear_combination hr

theorem publicBatchWrapper4_f132 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 15) = a (.virt 26) := by
  have c500 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c500

theorem publicBatchWrapper4_f133 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 19) = a (.wire 6 75) * a (.virt 117) := by
  have c501 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c502 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c503 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_8_4 := arithEq_of_rows h (i := 4) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_4
  simp only [← c501, ← c502, ← c503] at e_8_4
  have hr := e_8_4
  linear_combination hr

theorem publicBatchWrapper4_f134 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 19) = a (.virt 26) := by
  have c504 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c504

theorem publicBatchWrapper4_f135 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 23) = a (.wire 6 75) * a (.virt 118) := by
  have c505 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c506 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c507 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_8_5 := arithEq_of_rows h (i := 5) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_5
  simp only [← c505, ← c506, ← c507] at e_8_5
  have hr := e_8_5
  linear_combination hr

theorem publicBatchWrapper4_f136 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 23) = a (.virt 26) := by
  have c508 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c508

theorem publicBatchWrapper4_f137 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 27) = a (.wire 1 35) * a (.virt 8) := by
  have c509 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c510 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c511 := (publicBatchWrapper4_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_8_6 := arithEq_of_rows h (i := 6) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_6
  simp only [← c509, ← c510, ← c511] at e_8_6
  have hr := e_8_6
  linear_combination hr

theorem publicBatchWrapper4_f138 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 31) = a (.wire 1 35) * a (.virt 9) := by
  have c512 := (publicBatchWrapper4_copies16 a h).1
  have c513 := (publicBatchWrapper4_copies16 a h).2.1
  have c514 := (publicBatchWrapper4_copies16 a h).2.2.1
  have e_8_7 := arithEq_of_rows h (i := 7) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_7
  simp only [← c512, ← c513, ← c514] at e_8_7
  have hr := e_8_7
  linear_combination hr

theorem publicBatchWrapper4_f139 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 35) = a (.wire 1 35) * a (.virt 10) := by
  have c515 := (publicBatchWrapper4_copies16 a h).2.2.2.1
  have c516 := (publicBatchWrapper4_copies16 a h).2.2.2.2.1
  have c517 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.1
  have e_8_8 := arithEq_of_rows h (i := 8) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_8
  simp only [← c515, ← c516, ← c517] at e_8_8
  have hr := e_8_8
  linear_combination hr

theorem publicBatchWrapper4_f140 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 39) = a (.wire 1 35) * a (.virt 11) := by
  have c518 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.1
  have c519 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.1
  have c520 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.1
  have e_8_9 := arithEq_of_rows h (i := 9) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_9
  simp only [← c518, ← c519, ← c520] at e_8_9
  have hr := e_8_9
  linear_combination hr

theorem publicBatchWrapper4_f141 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 43) = a (.wire 1 35) * a (.virt 12) := by
  have c521 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.1
  have c522 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.1
  have c523 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_8_10 := arithEq_of_rows h (i := 10) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_10
  simp only [← c521, ← c522, ← c523] at e_8_10
  have hr := e_8_10
  linear_combination hr

theorem publicBatchWrapper4_f142 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 47) = a (.wire 1 35) * a (.virt 13) := by
  have c524 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c525 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c526 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_8_11 := arithEq_of_rows h (i := 11) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_11
  simp only [← c524, ← c525, ← c526] at e_8_11
  have hr := e_8_11
  linear_combination hr

theorem publicBatchWrapper4_f143 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 51) = a (.wire 1 35) * a (.virt 14) := by
  have c527 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c528 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c529 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_8_12 := arithEq_of_rows h (i := 12) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_12
  simp only [← c527, ← c528, ← c529] at e_8_12
  have hr := e_8_12
  linear_combination hr

theorem publicBatchWrapper4_f144 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 55) = a (.wire 1 35) * a (.virt 15) := by
  have c530 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c531 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c532 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_8_13 := arithEq_of_rows h (i := 13) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_13
  simp only [← c530, ← c531, ← c532] at e_8_13
  have hr := e_8_13
  linear_combination hr

theorem publicBatchWrapper4_f145 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 59) = a (.wire 1 35) * a (.virt 16) := by
  have c533 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c534 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c535 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_8_14 := arithEq_of_rows h (i := 14) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_14
  simp only [← c533, ← c534, ← c535] at e_8_14
  have hr := e_8_14
  linear_combination hr

theorem publicBatchWrapper4_f146 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 63) = a (.wire 1 35) * a (.virt 17) := by
  have c536 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c537 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c538 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_8_15 := arithEq_of_rows h (i := 15) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_15
  simp only [← c536, ← c537, ← c538] at e_8_15
  have hr := e_8_15
  linear_combination hr

theorem publicBatchWrapper4_f147 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 67) = a (.wire 1 71) * a (.virt 38) := by
  have c539 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c540 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c541 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_8_16 := arithEq_of_rows h (i := 16) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_16
  simp only [← c539, ← c540, ← c541] at e_8_16
  have hr := e_8_16
  linear_combination hr

theorem publicBatchWrapper4_f148 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 71) = a (.wire 1 71) * a (.virt 39) := by
  have c542 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c543 := (publicBatchWrapper4_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c544 := (publicBatchWrapper4_copies17 a h).1
  have e_8_17 := arithEq_of_rows h (i := 17) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_17
  simp only [← c542, ← c543, ← c544] at e_8_17
  have hr := e_8_17
  linear_combination hr

theorem publicBatchWrapper4_f149 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 75) = a (.wire 1 71) * a (.virt 40) := by
  have c545 := (publicBatchWrapper4_copies17 a h).2.1
  have c546 := (publicBatchWrapper4_copies17 a h).2.2.1
  have c547 := (publicBatchWrapper4_copies17 a h).2.2.2.1
  have e_8_18 := arithEq_of_rows h (i := 18) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_18
  simp only [← c545, ← c546, ← c547] at e_8_18
  have hr := e_8_18
  linear_combination hr

theorem publicBatchWrapper4_f150 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 8 79) = a (.wire 1 71) * a (.virt 41) := by
  have c548 := (publicBatchWrapper4_copies17 a h).2.2.2.2.1
  have c549 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.1
  have c550 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.1
  have e_8_19 := arithEq_of_rows h (i := 19) publicBatchWrapper4_row8 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_8_19
  simp only [← c548, ← c549, ← c550] at e_8_19
  have hr := e_8_19
  linear_combination hr

theorem publicBatchWrapper4_f151 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 3) = a (.wire 1 71) * a (.virt 42) := by
  have c551 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.1
  have c552 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.1
  have c553 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.1
  have e_9_0 := arithEq_of_rows h (i := 0) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_0
  simp only [← c551, ← c552, ← c553] at e_9_0
  have hr := e_9_0
  linear_combination hr

theorem publicBatchWrapper4_f152 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 7) = a (.wire 1 71) * a (.virt 43) := by
  have c554 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.1
  have c555 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c556 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_9_1 := arithEq_of_rows h (i := 1) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_1
  simp only [← c554, ← c555, ← c556] at e_9_1
  have hr := e_9_1
  linear_combination hr

theorem publicBatchWrapper4_f153 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 11) = a (.wire 1 71) * a (.virt 44) := by
  have c557 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c558 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c559 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_9_2 := arithEq_of_rows h (i := 2) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_2
  simp only [← c557, ← c558, ← c559] at e_9_2
  have hr := e_9_2
  linear_combination hr

theorem publicBatchWrapper4_f154 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 15) = a (.wire 1 71) * a (.virt 45) := by
  have c560 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c561 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c562 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_9_3 := arithEq_of_rows h (i := 3) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_3
  simp only [← c560, ← c561, ← c562] at e_9_3
  have hr := e_9_3
  linear_combination hr

theorem publicBatchWrapper4_f155 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 19) = a (.wire 1 71) * a (.virt 46) := by
  have c563 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c564 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c565 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_9_4 := arithEq_of_rows h (i := 4) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_4
  simp only [← c563, ← c564, ← c565] at e_9_4
  have hr := e_9_4
  linear_combination hr

theorem publicBatchWrapper4_f156 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 23) = a (.wire 1 71) * a (.virt 47) := by
  have c566 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c567 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c568 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_9_5 := arithEq_of_rows h (i := 5) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_5
  simp only [← c566, ← c567, ← c568] at e_9_5
  have hr := e_9_5
  linear_combination hr

theorem publicBatchWrapper4_f157 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 27) = a (.wire 3 27) * a (.virt 64) := by
  have c569 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c570 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c571 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_9_6 := arithEq_of_rows h (i := 6) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_6
  simp only [← c569, ← c570, ← c571] at e_9_6
  have hr := e_9_6
  linear_combination hr

theorem publicBatchWrapper4_f158 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 31) = a (.wire 3 27) * a (.virt 65) := by
  have c572 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c573 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c574 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_9_7 := arithEq_of_rows h (i := 7) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_7
  simp only [← c572, ← c573, ← c574] at e_9_7
  have hr := e_9_7
  linear_combination hr

theorem publicBatchWrapper4_f159 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 35) = a (.wire 3 27) * a (.virt 66) := by
  have c575 := (publicBatchWrapper4_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c576 := (publicBatchWrapper4_copies18 a h).1
  have c577 := (publicBatchWrapper4_copies18 a h).2.1
  have e_9_8 := arithEq_of_rows h (i := 8) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_8
  simp only [← c575, ← c576, ← c577] at e_9_8
  have hr := e_9_8
  linear_combination hr

theorem publicBatchWrapper4_f160 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 39) = a (.wire 3 27) * a (.virt 67) := by
  have c578 := (publicBatchWrapper4_copies18 a h).2.2.1
  have c579 := (publicBatchWrapper4_copies18 a h).2.2.2.1
  have c580 := (publicBatchWrapper4_copies18 a h).2.2.2.2.1
  have e_9_9 := arithEq_of_rows h (i := 9) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_9
  simp only [← c578, ← c579, ← c580] at e_9_9
  have hr := e_9_9
  linear_combination hr

theorem publicBatchWrapper4_f161 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 43) = a (.wire 3 27) * a (.virt 68) := by
  have c581 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.1
  have c582 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.1
  have c583 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.1
  have e_9_10 := arithEq_of_rows h (i := 10) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_10
  simp only [← c581, ← c582, ← c583] at e_9_10
  have hr := e_9_10
  linear_combination hr

theorem publicBatchWrapper4_f162 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 47) = a (.wire 3 27) * a (.virt 69) := by
  have c584 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.1
  have c585 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.1
  have c586 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_9_11 := arithEq_of_rows h (i := 11) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_11
  simp only [← c584, ← c585, ← c586] at e_9_11
  have hr := e_9_11
  linear_combination hr

theorem publicBatchWrapper4_f163 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 51) = a (.wire 3 27) * a (.virt 70) := by
  have c587 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c588 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c589 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_9_12 := arithEq_of_rows h (i := 12) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_12
  simp only [← c587, ← c588, ← c589] at e_9_12
  have hr := e_9_12
  linear_combination hr

theorem publicBatchWrapper4_f164 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 55) = a (.wire 3 27) * a (.virt 71) := by
  have c590 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c591 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c592 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_9_13 := arithEq_of_rows h (i := 13) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_13
  simp only [← c590, ← c591, ← c592] at e_9_13
  have hr := e_9_13
  linear_combination hr

theorem publicBatchWrapper4_f165 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 59) = a (.wire 3 27) * a (.virt 72) := by
  have c593 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c594 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c595 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_9_14 := arithEq_of_rows h (i := 14) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_14
  simp only [← c593, ← c594, ← c595] at e_9_14
  have hr := e_9_14
  linear_combination hr

theorem publicBatchWrapper4_f166 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 63) = a (.wire 3 27) * a (.virt 73) := by
  have c596 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c597 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c598 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_9_15 := arithEq_of_rows h (i := 15) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_15
  simp only [← c596, ← c597, ← c598] at e_9_15
  have hr := e_9_15
  linear_combination hr

theorem publicBatchWrapper4_f167 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 67) = a (.wire 3 63) * a (.virt 90) := by
  have c599 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c600 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c601 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_9_16 := arithEq_of_rows h (i := 16) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_16
  simp only [← c599, ← c600, ← c601] at e_9_16
  have hr := e_9_16
  linear_combination hr

theorem publicBatchWrapper4_f168 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 71) = a (.wire 3 63) * a (.virt 91) := by
  have c602 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c603 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c604 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_9_17 := arithEq_of_rows h (i := 17) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_17
  simp only [← c602, ← c603, ← c604] at e_9_17
  have hr := e_9_17
  linear_combination hr

theorem publicBatchWrapper4_f169 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 75) = a (.wire 3 63) * a (.virt 92) := by
  have c605 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c606 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c607 := (publicBatchWrapper4_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_9_18 := arithEq_of_rows h (i := 18) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_18
  simp only [← c605, ← c606, ← c607] at e_9_18
  have hr := e_9_18
  linear_combination hr

theorem publicBatchWrapper4_f170 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 9 79) = a (.wire 3 63) * a (.virt 93) := by
  have c608 := (publicBatchWrapper4_copies19 a h).1
  have c609 := (publicBatchWrapper4_copies19 a h).2.1
  have c610 := (publicBatchWrapper4_copies19 a h).2.2.1
  have e_9_19 := arithEq_of_rows h (i := 19) publicBatchWrapper4_row9 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_9_19
  simp only [← c608, ← c609, ← c610] at e_9_19
  have hr := e_9_19
  linear_combination hr

theorem publicBatchWrapper4_f171 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 3) = a (.wire 3 63) * a (.virt 94) := by
  have c611 := (publicBatchWrapper4_copies19 a h).2.2.2.1
  have c612 := (publicBatchWrapper4_copies19 a h).2.2.2.2.1
  have c613 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.1
  have e_10_0 := arithEq_of_rows h (i := 0) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_0
  simp only [← c611, ← c612, ← c613] at e_10_0
  have hr := e_10_0
  linear_combination hr

theorem publicBatchWrapper4_f172 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 7) = a (.wire 3 63) * a (.virt 95) := by
  have c614 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.1
  have c615 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.1
  have c616 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.1
  have e_10_1 := arithEq_of_rows h (i := 1) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_1
  simp only [← c614, ← c615, ← c616] at e_10_1
  have hr := e_10_1
  linear_combination hr

theorem publicBatchWrapper4_f173 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 11) = a (.wire 3 63) * a (.virt 96) := by
  have c617 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.1
  have c618 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.1
  have c619 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_2 := arithEq_of_rows h (i := 2) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_2
  simp only [← c617, ← c618, ← c619] at e_10_2
  have hr := e_10_2
  linear_combination hr

theorem publicBatchWrapper4_f174 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 15) = a (.wire 3 63) * a (.virt 97) := by
  have c620 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c621 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c622 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_3 := arithEq_of_rows h (i := 3) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_3
  simp only [← c620, ← c621, ← c622] at e_10_3
  have hr := e_10_3
  linear_combination hr

theorem publicBatchWrapper4_f175 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 19) = a (.wire 3 63) * a (.virt 98) := by
  have c623 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c624 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c625 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_4 := arithEq_of_rows h (i := 4) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_4
  simp only [← c623, ← c624, ← c625] at e_10_4
  have hr := e_10_4
  linear_combination hr

theorem publicBatchWrapper4_f176 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 23) = a (.wire 3 63) * a (.virt 99) := by
  have c626 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c627 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c628 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_5 := arithEq_of_rows h (i := 5) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_5
  simp only [← c626, ← c627, ← c628] at e_10_5
  have hr := e_10_5
  linear_combination hr

theorem publicBatchWrapper4_f177 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 27) = a (.wire 1 35) * a (.virt 18) := by
  have c629 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c630 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c631 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_6 := arithEq_of_rows h (i := 6) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_6
  simp only [← c629, ← c630, ← c631] at e_10_6
  have hr := e_10_6
  linear_combination hr

theorem publicBatchWrapper4_f178 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 31) = a (.wire 1 35) * a (.virt 19) := by
  have c632 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c633 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c634 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_7 := arithEq_of_rows h (i := 7) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_7
  simp only [← c632, ← c633, ← c634] at e_10_7
  have hr := e_10_7
  linear_combination hr

theorem publicBatchWrapper4_f179 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 35) = a (.wire 1 35) * a (.virt 20) := by
  have c635 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c636 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c637 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_8 := arithEq_of_rows h (i := 8) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_8
  simp only [← c635, ← c636, ← c637] at e_10_8
  have hr := e_10_8
  linear_combination hr

theorem publicBatchWrapper4_f180 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 39) = a (.wire 1 35) * a (.virt 21) := by
  have c638 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c639 := (publicBatchWrapper4_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c640 := (publicBatchWrapper4_copies20 a h).1
  have e_10_9 := arithEq_of_rows h (i := 9) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_9
  simp only [← c638, ← c639, ← c640] at e_10_9
  have hr := e_10_9
  linear_combination hr

theorem publicBatchWrapper4_f181 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 43) = a (.wire 1 35) * a (.virt 22) := by
  have c641 := (publicBatchWrapper4_copies20 a h).2.1
  have c642 := (publicBatchWrapper4_copies20 a h).2.2.1
  have c643 := (publicBatchWrapper4_copies20 a h).2.2.2.1
  have e_10_10 := arithEq_of_rows h (i := 10) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_10
  simp only [← c641, ← c642, ← c643] at e_10_10
  have hr := e_10_10
  linear_combination hr

theorem publicBatchWrapper4_f182 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 47) = a (.wire 1 35) * a (.virt 23) := by
  have c644 := (publicBatchWrapper4_copies20 a h).2.2.2.2.1
  have c645 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.1
  have c646 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.1
  have e_10_11 := arithEq_of_rows h (i := 11) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_11
  simp only [← c644, ← c645, ← c646] at e_10_11
  have hr := e_10_11
  linear_combination hr

theorem publicBatchWrapper4_f183 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 51) = a (.wire 1 35) * a (.virt 24) := by
  have c647 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.1
  have c648 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.1
  have c649 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.1
  have e_10_12 := arithEq_of_rows h (i := 12) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_12
  simp only [← c647, ← c648, ← c649] at e_10_12
  have hr := e_10_12
  linear_combination hr

theorem publicBatchWrapper4_f184 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 55) = a (.wire 1 35) * a (.virt 25) := by
  have c650 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.1
  have c651 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c652 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_13 := arithEq_of_rows h (i := 13) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_13
  simp only [← c650, ← c651, ← c652] at e_10_13
  have hr := e_10_13
  linear_combination hr

theorem publicBatchWrapper4_f185 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 59) = a (.wire 1 71) * a (.virt 48) := by
  have c653 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c654 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c655 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_14 := arithEq_of_rows h (i := 14) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_14
  simp only [← c653, ← c654, ← c655] at e_10_14
  have hr := e_10_14
  linear_combination hr

theorem publicBatchWrapper4_f186 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 63) = a (.wire 1 71) * a (.virt 49) := by
  have c656 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c657 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c658 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_15 := arithEq_of_rows h (i := 15) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_15
  simp only [← c656, ← c657, ← c658] at e_10_15
  have hr := e_10_15
  linear_combination hr

theorem publicBatchWrapper4_f187 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 67) = a (.wire 1 71) * a (.virt 50) := by
  have c659 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c660 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c661 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_16 := arithEq_of_rows h (i := 16) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_16
  simp only [← c659, ← c660, ← c661] at e_10_16
  have hr := e_10_16
  linear_combination hr

theorem publicBatchWrapper4_f188 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 71) = a (.wire 1 71) * a (.virt 51) := by
  have c662 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c663 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c664 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_17 := arithEq_of_rows h (i := 17) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_17
  simp only [← c662, ← c663, ← c664] at e_10_17
  have hr := e_10_17
  linear_combination hr

theorem publicBatchWrapper4_f189 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 75) = a (.wire 1 71) * a (.virt 52) := by
  have c665 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c666 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c667 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_18 := arithEq_of_rows h (i := 18) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_18
  simp only [← c665, ← c666, ← c667] at e_10_18
  have hr := e_10_18
  linear_combination hr

theorem publicBatchWrapper4_f190 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 10 79) = a (.wire 1 71) * a (.virt 53) := by
  have c668 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c669 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c670 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_10_19 := arithEq_of_rows h (i := 19) publicBatchWrapper4_row10 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_10_19
  simp only [← c668, ← c669, ← c670] at e_10_19
  have hr := e_10_19
  linear_combination hr

theorem publicBatchWrapper4_f191 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 3) = a (.wire 1 71) * a (.virt 54) := by
  have c671 := (publicBatchWrapper4_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c672 := (publicBatchWrapper4_copies21 a h).1
  have c673 := (publicBatchWrapper4_copies21 a h).2.1
  have e_11_0 := arithEq_of_rows h (i := 0) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_0
  simp only [← c671, ← c672, ← c673] at e_11_0
  have hr := e_11_0
  linear_combination hr

theorem publicBatchWrapper4_f192 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 7) = a (.wire 1 71) * a (.virt 55) := by
  have c674 := (publicBatchWrapper4_copies21 a h).2.2.1
  have c675 := (publicBatchWrapper4_copies21 a h).2.2.2.1
  have c676 := (publicBatchWrapper4_copies21 a h).2.2.2.2.1
  have e_11_1 := arithEq_of_rows h (i := 1) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_1
  simp only [← c674, ← c675, ← c676] at e_11_1
  have hr := e_11_1
  linear_combination hr

theorem publicBatchWrapper4_f193 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 11) = a (.wire 3 27) * a (.virt 74) := by
  have c677 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.1
  have c678 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.1
  have c679 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.1
  have e_11_2 := arithEq_of_rows h (i := 2) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_2
  simp only [← c677, ← c678, ← c679] at e_11_2
  have hr := e_11_2
  linear_combination hr

theorem publicBatchWrapper4_f194 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 15) = a (.wire 3 27) * a (.virt 75) := by
  have c680 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.1
  have c681 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.1
  have c682 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_11_3 := arithEq_of_rows h (i := 3) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_3
  simp only [← c680, ← c681, ← c682] at e_11_3
  have hr := e_11_3
  linear_combination hr

theorem publicBatchWrapper4_f195 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 19) = a (.wire 3 27) * a (.virt 76) := by
  have c683 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c684 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c685 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_11_4 := arithEq_of_rows h (i := 4) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_4
  simp only [← c683, ← c684, ← c685] at e_11_4
  have hr := e_11_4
  linear_combination hr

theorem publicBatchWrapper4_f196 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 23) = a (.wire 3 27) * a (.virt 77) := by
  have c686 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c687 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c688 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_11_5 := arithEq_of_rows h (i := 5) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_5
  simp only [← c686, ← c687, ← c688] at e_11_5
  have hr := e_11_5
  linear_combination hr

theorem publicBatchWrapper4_f197 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 27) = a (.wire 3 27) * a (.virt 78) := by
  have c689 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c690 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c691 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_11_6 := arithEq_of_rows h (i := 6) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_6
  simp only [← c689, ← c690, ← c691] at e_11_6
  have hr := e_11_6
  linear_combination hr

theorem publicBatchWrapper4_f198 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 31) = a (.wire 3 27) * a (.virt 79) := by
  have c692 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c693 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c694 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_11_7 := arithEq_of_rows h (i := 7) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_7
  simp only [← c692, ← c693, ← c694] at e_11_7
  have hr := e_11_7
  linear_combination hr

theorem publicBatchWrapper4_f199 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 35) = a (.wire 3 27) * a (.virt 80) := by
  have c695 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c696 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c697 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_11_8 := arithEq_of_rows h (i := 8) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_8
  simp only [← c695, ← c696, ← c697] at e_11_8
  have hr := e_11_8
  linear_combination hr

theorem publicBatchWrapper4_f200 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 39) = a (.wire 3 27) * a (.virt 81) := by
  have c698 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c699 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c700 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_11_9 := arithEq_of_rows h (i := 9) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_9
  simp only [← c698, ← c699, ← c700] at e_11_9
  have hr := e_11_9
  linear_combination hr

theorem publicBatchWrapper4_f201 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 43) = a (.wire 3 63) * a (.virt 100) := by
  have c701 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c702 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c703 := (publicBatchWrapper4_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_11_10 := arithEq_of_rows h (i := 10) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_10
  simp only [← c701, ← c702, ← c703] at e_11_10
  have hr := e_11_10
  linear_combination hr

theorem publicBatchWrapper4_f202 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 47) = a (.wire 3 63) * a (.virt 101) := by
  have c704 := (publicBatchWrapper4_copies22 a h).1
  have c705 := (publicBatchWrapper4_copies22 a h).2.1
  have c706 := (publicBatchWrapper4_copies22 a h).2.2.1
  have e_11_11 := arithEq_of_rows h (i := 11) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_11
  simp only [← c704, ← c705, ← c706] at e_11_11
  have hr := e_11_11
  linear_combination hr

theorem publicBatchWrapper4_f203 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 51) = a (.wire 3 63) * a (.virt 102) := by
  have c707 := (publicBatchWrapper4_copies22 a h).2.2.2.1
  have c708 := (publicBatchWrapper4_copies22 a h).2.2.2.2.1
  have c709 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.1
  have e_11_12 := arithEq_of_rows h (i := 12) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_12
  simp only [← c707, ← c708, ← c709] at e_11_12
  have hr := e_11_12
  linear_combination hr

theorem publicBatchWrapper4_f204 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 55) = a (.wire 3 63) * a (.virt 103) := by
  have c710 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.1
  have c711 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.1
  have c712 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.2.1
  have e_11_13 := arithEq_of_rows h (i := 13) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_13
  simp only [← c710, ← c711, ← c712] at e_11_13
  have hr := e_11_13
  linear_combination hr

theorem publicBatchWrapper4_f205 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 59) = a (.wire 3 63) * a (.virt 104) := by
  have c713 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.2.2.1
  have c714 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.2.2.2.1
  have c715 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_11_14 := arithEq_of_rows h (i := 14) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_14
  simp only [← c713, ← c714, ← c715] at e_11_14
  have hr := e_11_14
  linear_combination hr

theorem publicBatchWrapper4_f206 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 63) = a (.wire 3 63) * a (.virt 105) := by
  have c716 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c717 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c718 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_11_15 := arithEq_of_rows h (i := 15) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_15
  simp only [← c716, ← c717, ← c718] at e_11_15
  have hr := e_11_15
  linear_combination hr

theorem publicBatchWrapper4_f207 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 67) = a (.wire 3 63) * a (.virt 106) := by
  have c719 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c720 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c721 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_11_16 := arithEq_of_rows h (i := 16) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_16
  simp only [← c719, ← c720, ← c721] at e_11_16
  have hr := e_11_16
  linear_combination hr

theorem publicBatchWrapper4_f208 (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    a (.wire 11 71) = a (.wire 3 63) * a (.virt 107) := by
  have c722 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c723 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c724 := (publicBatchWrapper4_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_11_17 := arithEq_of_rows h (i := 17) publicBatchWrapper4_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_17
  simp only [← c722, ← c723, ← c724] at e_11_17
  have hr := e_11_17
  linear_combination hr

set_option maxHeartbeats 4000000 in
/-- Every satisfying assignment of `publicBatchWrapper4` has the meaning of each recorded gadget call. Generated at gadget-call granularity; see `gadget.rs`. -/
theorem publicBatchWrapper4_decode (a : Assignment p) (h : Satisfies (publicBatchWrapper4 p) a) :
    (a (.virt 0) = a (.virt 28) ∧
    a (.virt 30) = a (.virt 28) ∧
    a (.virt 56) = a (.virt 28) ∧
    a (.virt 82) = a (.virt 28) ∧
    IsEqual (a (.virt 3)) (a (.virt 26)) (a (.virt 119)) (a (.virt 120)) ∧
    IsEqual (a (.virt 4)) (a (.virt 26)) (a (.virt 121)) (a (.virt 122)) ∧
    IsEqual (a (.virt 5)) (a (.virt 26)) (a (.virt 123)) (a (.virt 124)) ∧
    IsEqual (a (.virt 6)) (a (.virt 26)) (a (.virt 125)) (a (.virt 126)) ∧
    a (.wire 0 51) = band (a (.virt 119)) (a (.virt 121)) ∧
    a (.wire 0 55) = band (a (.virt 123)) (a (.virt 125)) ∧
    a (.wire 0 59) = band (a (.wire 0 51)) (a (.wire 0 55)) ∧
    a (.wire 1 35) = bnot (a (.wire 0 59)) ∧
    IsEqual (a (.virt 33)) (a (.virt 26)) (a (.virt 127)) (a (.virt 128)) ∧
    IsEqual (a (.virt 34)) (a (.virt 26)) (a (.virt 129)) (a (.virt 130)) ∧
    IsEqual (a (.virt 35)) (a (.virt 26)) (a (.virt 131)) (a (.virt 132)) ∧
    IsEqual (a (.virt 36)) (a (.virt 26)) (a (.virt 133)) (a (.virt 134)) ∧
    a (.wire 2 15) = band (a (.virt 127)) (a (.virt 129)) ∧
    a (.wire 2 19) = band (a (.virt 131)) (a (.virt 133)) ∧
    a (.wire 2 23) = band (a (.wire 2 15)) (a (.wire 2 19)) ∧
    a (.wire 1 71) = bnot (a (.wire 2 23)) ∧
    IsEqual (a (.virt 59)) (a (.virt 26)) (a (.virt 135)) (a (.virt 136)) ∧
    IsEqual (a (.virt 60)) (a (.virt 26)) (a (.virt 137)) (a (.virt 138)) ∧
    IsEqual (a (.virt 61)) (a (.virt 26)) (a (.virt 139)) (a (.virt 140)) ∧
    IsEqual (a (.virt 62)) (a (.virt 26)) (a (.virt 141)) (a (.virt 142)) ∧
    a (.wire 2 59) = band (a (.virt 135)) (a (.virt 137)) ∧
    a (.wire 2 63) = band (a (.virt 139)) (a (.virt 141)) ∧
    a (.wire 2 67) = band (a (.wire 2 59)) (a (.wire 2 63)) ∧
    a (.wire 3 27) = bnot (a (.wire 2 67)) ∧
    IsEqual (a (.virt 85)) (a (.virt 26)) (a (.virt 143)) (a (.virt 144)) ∧
    IsEqual (a (.virt 86)) (a (.virt 26)) (a (.virt 145)) (a (.virt 146)) ∧
    IsEqual (a (.virt 87)) (a (.virt 26)) (a (.virt 147)) (a (.virt 148)) ∧
    IsEqual (a (.virt 88)) (a (.virt 26)) (a (.virt 149)) (a (.virt 150))) ∧
    (a (.wire 4 23) = band (a (.virt 143)) (a (.virt 145)) ∧
    a (.wire 4 27) = band (a (.virt 147)) (a (.virt 149)) ∧
    a (.wire 4 31) = band (a (.wire 4 23)) (a (.wire 4 27)) ∧
    a (.wire 3 63) = bnot (a (.wire 4 31)) ∧
    a (.wire 3 67) = a (.virt 1) - a (.virt 112) ∧
    a (.wire 4 35) = a (.wire 1 35) * a (.wire 3 67) ∧
    a (.wire 4 35) = a (.virt 26) ∧
    a (.wire 3 71) = a (.virt 2) - a (.virt 113) ∧
    a (.wire 4 39) = a (.wire 1 35) * a (.wire 3 71) ∧
    a (.wire 4 39) = a (.virt 26) ∧
    a (.wire 3 75) = a (.virt 3) - a (.virt 114) ∧
    a (.wire 4 43) = a (.wire 1 35) * a (.wire 3 75) ∧
    a (.wire 4 43) = a (.virt 26) ∧
    a (.wire 3 79) = a (.virt 4) - a (.virt 115) ∧
    a (.wire 4 47) = a (.wire 1 35) * a (.wire 3 79) ∧
    a (.wire 4 47) = a (.virt 26) ∧
    a (.wire 5 3) = a (.virt 5) - a (.virt 116) ∧
    a (.wire 4 51) = a (.wire 1 35) * a (.wire 5 3) ∧
    a (.wire 4 51) = a (.virt 26) ∧
    a (.wire 5 7) = a (.virt 6) - a (.virt 117) ∧
    a (.wire 4 55) = a (.wire 1 35) * a (.wire 5 7) ∧
    a (.wire 4 55) = a (.virt 26) ∧
    a (.wire 5 11) = a (.virt 7) - a (.virt 118) ∧
    a (.wire 4 59) = a (.wire 1 35) * a (.wire 5 11) ∧
    a (.wire 4 59) = a (.virt 26) ∧
    a (.wire 5 15) = a (.virt 31) - a (.virt 112) ∧
    a (.wire 4 63) = a (.wire 1 71) * a (.wire 5 15) ∧
    a (.wire 4 63) = a (.virt 26) ∧
    a (.wire 5 19) = a (.virt 32) - a (.virt 113) ∧
    a (.wire 4 67) = a (.wire 1 71) * a (.wire 5 19) ∧
    a (.wire 4 67) = a (.virt 26) ∧
    a (.wire 5 23) = a (.virt 33) - a (.virt 114)) ∧
    (a (.wire 4 71) = a (.wire 1 71) * a (.wire 5 23) ∧
    a (.wire 4 71) = a (.virt 26) ∧
    a (.wire 5 27) = a (.virt 34) - a (.virt 115) ∧
    a (.wire 4 75) = a (.wire 1 71) * a (.wire 5 27) ∧
    a (.wire 4 75) = a (.virt 26) ∧
    a (.wire 5 31) = a (.virt 35) - a (.virt 116) ∧
    a (.wire 4 79) = a (.wire 1 71) * a (.wire 5 31) ∧
    a (.wire 4 79) = a (.virt 26) ∧
    a (.wire 5 35) = a (.virt 36) - a (.virt 117) ∧
    a (.wire 6 3) = a (.wire 1 71) * a (.wire 5 35) ∧
    a (.wire 6 3) = a (.virt 26) ∧
    a (.wire 5 39) = a (.virt 37) - a (.virt 118) ∧
    a (.wire 6 7) = a (.wire 1 71) * a (.wire 5 39) ∧
    a (.wire 6 7) = a (.virt 26) ∧
    a (.wire 5 43) = a (.virt 57) - a (.virt 112) ∧
    a (.wire 6 11) = a (.wire 3 27) * a (.wire 5 43) ∧
    a (.wire 6 11) = a (.virt 26) ∧
    a (.wire 5 47) = a (.virt 58) - a (.virt 113) ∧
    a (.wire 6 15) = a (.wire 3 27) * a (.wire 5 47) ∧
    a (.wire 6 15) = a (.virt 26) ∧
    a (.wire 5 51) = a (.virt 59) - a (.virt 114) ∧
    a (.wire 6 19) = a (.wire 3 27) * a (.wire 5 51) ∧
    a (.wire 6 19) = a (.virt 26) ∧
    a (.wire 5 55) = a (.virt 60) - a (.virt 115) ∧
    a (.wire 6 23) = a (.wire 3 27) * a (.wire 5 55) ∧
    a (.wire 6 23) = a (.virt 26) ∧
    a (.wire 5 59) = a (.virt 61) - a (.virt 116) ∧
    a (.wire 6 27) = a (.wire 3 27) * a (.wire 5 59) ∧
    a (.wire 6 27) = a (.virt 26) ∧
    a (.wire 5 63) = a (.virt 62) - a (.virt 117) ∧
    a (.wire 6 31) = a (.wire 3 27) * a (.wire 5 63) ∧
    a (.wire 6 31) = a (.virt 26)) ∧
    (a (.wire 5 67) = a (.virt 63) - a (.virt 118) ∧
    a (.wire 6 35) = a (.wire 3 27) * a (.wire 5 67) ∧
    a (.wire 6 35) = a (.virt 26) ∧
    a (.wire 5 71) = a (.virt 83) - a (.virt 112) ∧
    a (.wire 6 39) = a (.wire 3 63) * a (.wire 5 71) ∧
    a (.wire 6 39) = a (.virt 26) ∧
    a (.wire 5 75) = a (.virt 84) - a (.virt 113) ∧
    a (.wire 6 43) = a (.wire 3 63) * a (.wire 5 75) ∧
    a (.wire 6 43) = a (.virt 26) ∧
    a (.wire 5 79) = a (.virt 85) - a (.virt 114) ∧
    a (.wire 6 47) = a (.wire 3 63) * a (.wire 5 79) ∧
    a (.wire 6 47) = a (.virt 26) ∧
    a (.wire 7 3) = a (.virt 86) - a (.virt 115) ∧
    a (.wire 6 51) = a (.wire 3 63) * a (.wire 7 3) ∧
    a (.wire 6 51) = a (.virt 26) ∧
    a (.wire 7 7) = a (.virt 87) - a (.virt 116) ∧
    a (.wire 6 55) = a (.wire 3 63) * a (.wire 7 7) ∧
    a (.wire 6 55) = a (.virt 26) ∧
    a (.wire 7 11) = a (.virt 88) - a (.virt 117) ∧
    a (.wire 6 59) = a (.wire 3 63) * a (.wire 7 11) ∧
    a (.wire 6 59) = a (.virt 26) ∧
    a (.wire 7 15) = a (.virt 89) - a (.virt 118) ∧
    a (.wire 6 63) = a (.wire 3 63) * a (.wire 7 15) ∧
    a (.wire 6 63) = a (.virt 26) ∧
    a (.wire 6 67) = band (a (.wire 0 59)) (a (.wire 2 23)) ∧
    a (.wire 6 71) = band (a (.wire 6 67)) (a (.wire 2 67)) ∧
    a (.wire 6 75) = band (a (.wire 6 71)) (a (.wire 4 31)) ∧
    a (.wire 6 79) = a (.wire 6 75) * a (.virt 112) ∧
    a (.wire 6 79) = a (.virt 26) ∧
    a (.wire 8 3) = a (.wire 6 75) * a (.virt 113) ∧
    a (.wire 8 3) = a (.virt 26) ∧
    a (.wire 8 7) = a (.wire 6 75) * a (.virt 114)) ∧
    (a (.wire 8 7) = a (.virt 26) ∧
    a (.wire 8 11) = a (.wire 6 75) * a (.virt 115) ∧
    a (.wire 8 11) = a (.virt 26) ∧
    a (.wire 8 15) = a (.wire 6 75) * a (.virt 116) ∧
    a (.wire 8 15) = a (.virt 26) ∧
    a (.wire 8 19) = a (.wire 6 75) * a (.virt 117) ∧
    a (.wire 8 19) = a (.virt 26) ∧
    a (.wire 8 23) = a (.wire 6 75) * a (.virt 118) ∧
    a (.wire 8 23) = a (.virt 26) ∧
    a (.wire 8 27) = a (.wire 1 35) * a (.virt 8) ∧
    a (.wire 8 31) = a (.wire 1 35) * a (.virt 9) ∧
    a (.wire 8 35) = a (.wire 1 35) * a (.virt 10) ∧
    a (.wire 8 39) = a (.wire 1 35) * a (.virt 11) ∧
    a (.wire 8 43) = a (.wire 1 35) * a (.virt 12) ∧
    a (.wire 8 47) = a (.wire 1 35) * a (.virt 13) ∧
    a (.wire 8 51) = a (.wire 1 35) * a (.virt 14) ∧
    a (.wire 8 55) = a (.wire 1 35) * a (.virt 15) ∧
    a (.wire 8 59) = a (.wire 1 35) * a (.virt 16) ∧
    a (.wire 8 63) = a (.wire 1 35) * a (.virt 17) ∧
    a (.wire 8 67) = a (.wire 1 71) * a (.virt 38) ∧
    a (.wire 8 71) = a (.wire 1 71) * a (.virt 39) ∧
    a (.wire 8 75) = a (.wire 1 71) * a (.virt 40) ∧
    a (.wire 8 79) = a (.wire 1 71) * a (.virt 41) ∧
    a (.wire 9 3) = a (.wire 1 71) * a (.virt 42) ∧
    a (.wire 9 7) = a (.wire 1 71) * a (.virt 43) ∧
    a (.wire 9 11) = a (.wire 1 71) * a (.virt 44) ∧
    a (.wire 9 15) = a (.wire 1 71) * a (.virt 45) ∧
    a (.wire 9 19) = a (.wire 1 71) * a (.virt 46) ∧
    a (.wire 9 23) = a (.wire 1 71) * a (.virt 47) ∧
    a (.wire 9 27) = a (.wire 3 27) * a (.virt 64) ∧
    a (.wire 9 31) = a (.wire 3 27) * a (.virt 65) ∧
    a (.wire 9 35) = a (.wire 3 27) * a (.virt 66)) ∧
    (a (.wire 9 39) = a (.wire 3 27) * a (.virt 67) ∧
    a (.wire 9 43) = a (.wire 3 27) * a (.virt 68) ∧
    a (.wire 9 47) = a (.wire 3 27) * a (.virt 69) ∧
    a (.wire 9 51) = a (.wire 3 27) * a (.virt 70) ∧
    a (.wire 9 55) = a (.wire 3 27) * a (.virt 71) ∧
    a (.wire 9 59) = a (.wire 3 27) * a (.virt 72) ∧
    a (.wire 9 63) = a (.wire 3 27) * a (.virt 73) ∧
    a (.wire 9 67) = a (.wire 3 63) * a (.virt 90) ∧
    a (.wire 9 71) = a (.wire 3 63) * a (.virt 91) ∧
    a (.wire 9 75) = a (.wire 3 63) * a (.virt 92) ∧
    a (.wire 9 79) = a (.wire 3 63) * a (.virt 93) ∧
    a (.wire 10 3) = a (.wire 3 63) * a (.virt 94) ∧
    a (.wire 10 7) = a (.wire 3 63) * a (.virt 95) ∧
    a (.wire 10 11) = a (.wire 3 63) * a (.virt 96) ∧
    a (.wire 10 15) = a (.wire 3 63) * a (.virt 97) ∧
    a (.wire 10 19) = a (.wire 3 63) * a (.virt 98) ∧
    a (.wire 10 23) = a (.wire 3 63) * a (.virt 99) ∧
    a (.wire 10 27) = a (.wire 1 35) * a (.virt 18) ∧
    a (.wire 10 31) = a (.wire 1 35) * a (.virt 19) ∧
    a (.wire 10 35) = a (.wire 1 35) * a (.virt 20) ∧
    a (.wire 10 39) = a (.wire 1 35) * a (.virt 21) ∧
    a (.wire 10 43) = a (.wire 1 35) * a (.virt 22) ∧
    a (.wire 10 47) = a (.wire 1 35) * a (.virt 23) ∧
    a (.wire 10 51) = a (.wire 1 35) * a (.virt 24) ∧
    a (.wire 10 55) = a (.wire 1 35) * a (.virt 25) ∧
    a (.wire 10 59) = a (.wire 1 71) * a (.virt 48) ∧
    a (.wire 10 63) = a (.wire 1 71) * a (.virt 49) ∧
    a (.wire 10 67) = a (.wire 1 71) * a (.virt 50) ∧
    a (.wire 10 71) = a (.wire 1 71) * a (.virt 51) ∧
    a (.wire 10 75) = a (.wire 1 71) * a (.virt 52) ∧
    a (.wire 10 79) = a (.wire 1 71) * a (.virt 53) ∧
    a (.wire 11 3) = a (.wire 1 71) * a (.virt 54)) ∧
    (a (.wire 11 7) = a (.wire 1 71) * a (.virt 55) ∧
    a (.wire 11 11) = a (.wire 3 27) * a (.virt 74) ∧
    a (.wire 11 15) = a (.wire 3 27) * a (.virt 75) ∧
    a (.wire 11 19) = a (.wire 3 27) * a (.virt 76) ∧
    a (.wire 11 23) = a (.wire 3 27) * a (.virt 77) ∧
    a (.wire 11 27) = a (.wire 3 27) * a (.virt 78) ∧
    a (.wire 11 31) = a (.wire 3 27) * a (.virt 79) ∧
    a (.wire 11 35) = a (.wire 3 27) * a (.virt 80) ∧
    a (.wire 11 39) = a (.wire 3 27) * a (.virt 81) ∧
    a (.wire 11 43) = a (.wire 3 63) * a (.virt 100) ∧
    a (.wire 11 47) = a (.wire 3 63) * a (.virt 101) ∧
    a (.wire 11 51) = a (.wire 3 63) * a (.virt 102) ∧
    a (.wire 11 55) = a (.wire 3 63) * a (.virt 103) ∧
    a (.wire 11 59) = a (.wire 3 63) * a (.virt 104) ∧
    a (.wire 11 63) = a (.wire 3 63) * a (.virt 105) ∧
    a (.wire 11 67) = a (.wire 3 63) * a (.virt 106) ∧
    a (.wire 11 71) = a (.wire 3 63) * a (.virt 107)) :=
  ⟨⟨publicBatchWrapper4_f0 a h, publicBatchWrapper4_f1 a h, publicBatchWrapper4_f2 a h, publicBatchWrapper4_f3 a h, publicBatchWrapper4_f4 a h, publicBatchWrapper4_f5 a h, publicBatchWrapper4_f6 a h, publicBatchWrapper4_f7 a h, publicBatchWrapper4_f8 a h, publicBatchWrapper4_f9 a h, publicBatchWrapper4_f10 a h, publicBatchWrapper4_f11 a h, publicBatchWrapper4_f12 a h, publicBatchWrapper4_f13 a h, publicBatchWrapper4_f14 a h, publicBatchWrapper4_f15 a h, publicBatchWrapper4_f16 a h, publicBatchWrapper4_f17 a h, publicBatchWrapper4_f18 a h, publicBatchWrapper4_f19 a h, publicBatchWrapper4_f20 a h, publicBatchWrapper4_f21 a h, publicBatchWrapper4_f22 a h, publicBatchWrapper4_f23 a h, publicBatchWrapper4_f24 a h, publicBatchWrapper4_f25 a h, publicBatchWrapper4_f26 a h, publicBatchWrapper4_f27 a h, publicBatchWrapper4_f28 a h, publicBatchWrapper4_f29 a h, publicBatchWrapper4_f30 a h, publicBatchWrapper4_f31 a h⟩, ⟨publicBatchWrapper4_f32 a h, publicBatchWrapper4_f33 a h, publicBatchWrapper4_f34 a h, publicBatchWrapper4_f35 a h, publicBatchWrapper4_f36 a h, publicBatchWrapper4_f37 a h, publicBatchWrapper4_f38 a h, publicBatchWrapper4_f39 a h, publicBatchWrapper4_f40 a h, publicBatchWrapper4_f41 a h, publicBatchWrapper4_f42 a h, publicBatchWrapper4_f43 a h, publicBatchWrapper4_f44 a h, publicBatchWrapper4_f45 a h, publicBatchWrapper4_f46 a h, publicBatchWrapper4_f47 a h, publicBatchWrapper4_f48 a h, publicBatchWrapper4_f49 a h, publicBatchWrapper4_f50 a h, publicBatchWrapper4_f51 a h, publicBatchWrapper4_f52 a h, publicBatchWrapper4_f53 a h, publicBatchWrapper4_f54 a h, publicBatchWrapper4_f55 a h, publicBatchWrapper4_f56 a h, publicBatchWrapper4_f57 a h, publicBatchWrapper4_f58 a h, publicBatchWrapper4_f59 a h, publicBatchWrapper4_f60 a h, publicBatchWrapper4_f61 a h, publicBatchWrapper4_f62 a h, publicBatchWrapper4_f63 a h⟩, ⟨publicBatchWrapper4_f64 a h, publicBatchWrapper4_f65 a h, publicBatchWrapper4_f66 a h, publicBatchWrapper4_f67 a h, publicBatchWrapper4_f68 a h, publicBatchWrapper4_f69 a h, publicBatchWrapper4_f70 a h, publicBatchWrapper4_f71 a h, publicBatchWrapper4_f72 a h, publicBatchWrapper4_f73 a h, publicBatchWrapper4_f74 a h, publicBatchWrapper4_f75 a h, publicBatchWrapper4_f76 a h, publicBatchWrapper4_f77 a h, publicBatchWrapper4_f78 a h, publicBatchWrapper4_f79 a h, publicBatchWrapper4_f80 a h, publicBatchWrapper4_f81 a h, publicBatchWrapper4_f82 a h, publicBatchWrapper4_f83 a h, publicBatchWrapper4_f84 a h, publicBatchWrapper4_f85 a h, publicBatchWrapper4_f86 a h, publicBatchWrapper4_f87 a h, publicBatchWrapper4_f88 a h, publicBatchWrapper4_f89 a h, publicBatchWrapper4_f90 a h, publicBatchWrapper4_f91 a h, publicBatchWrapper4_f92 a h, publicBatchWrapper4_f93 a h, publicBatchWrapper4_f94 a h, publicBatchWrapper4_f95 a h⟩, ⟨publicBatchWrapper4_f96 a h, publicBatchWrapper4_f97 a h, publicBatchWrapper4_f98 a h, publicBatchWrapper4_f99 a h, publicBatchWrapper4_f100 a h, publicBatchWrapper4_f101 a h, publicBatchWrapper4_f102 a h, publicBatchWrapper4_f103 a h, publicBatchWrapper4_f104 a h, publicBatchWrapper4_f105 a h, publicBatchWrapper4_f106 a h, publicBatchWrapper4_f107 a h, publicBatchWrapper4_f108 a h, publicBatchWrapper4_f109 a h, publicBatchWrapper4_f110 a h, publicBatchWrapper4_f111 a h, publicBatchWrapper4_f112 a h, publicBatchWrapper4_f113 a h, publicBatchWrapper4_f114 a h, publicBatchWrapper4_f115 a h, publicBatchWrapper4_f116 a h, publicBatchWrapper4_f117 a h, publicBatchWrapper4_f118 a h, publicBatchWrapper4_f119 a h, publicBatchWrapper4_f120 a h, publicBatchWrapper4_f121 a h, publicBatchWrapper4_f122 a h, publicBatchWrapper4_f123 a h, publicBatchWrapper4_f124 a h, publicBatchWrapper4_f125 a h, publicBatchWrapper4_f126 a h, publicBatchWrapper4_f127 a h⟩, ⟨publicBatchWrapper4_f128 a h, publicBatchWrapper4_f129 a h, publicBatchWrapper4_f130 a h, publicBatchWrapper4_f131 a h, publicBatchWrapper4_f132 a h, publicBatchWrapper4_f133 a h, publicBatchWrapper4_f134 a h, publicBatchWrapper4_f135 a h, publicBatchWrapper4_f136 a h, publicBatchWrapper4_f137 a h, publicBatchWrapper4_f138 a h, publicBatchWrapper4_f139 a h, publicBatchWrapper4_f140 a h, publicBatchWrapper4_f141 a h, publicBatchWrapper4_f142 a h, publicBatchWrapper4_f143 a h, publicBatchWrapper4_f144 a h, publicBatchWrapper4_f145 a h, publicBatchWrapper4_f146 a h, publicBatchWrapper4_f147 a h, publicBatchWrapper4_f148 a h, publicBatchWrapper4_f149 a h, publicBatchWrapper4_f150 a h, publicBatchWrapper4_f151 a h, publicBatchWrapper4_f152 a h, publicBatchWrapper4_f153 a h, publicBatchWrapper4_f154 a h, publicBatchWrapper4_f155 a h, publicBatchWrapper4_f156 a h, publicBatchWrapper4_f157 a h, publicBatchWrapper4_f158 a h, publicBatchWrapper4_f159 a h⟩, ⟨publicBatchWrapper4_f160 a h, publicBatchWrapper4_f161 a h, publicBatchWrapper4_f162 a h, publicBatchWrapper4_f163 a h, publicBatchWrapper4_f164 a h, publicBatchWrapper4_f165 a h, publicBatchWrapper4_f166 a h, publicBatchWrapper4_f167 a h, publicBatchWrapper4_f168 a h, publicBatchWrapper4_f169 a h, publicBatchWrapper4_f170 a h, publicBatchWrapper4_f171 a h, publicBatchWrapper4_f172 a h, publicBatchWrapper4_f173 a h, publicBatchWrapper4_f174 a h, publicBatchWrapper4_f175 a h, publicBatchWrapper4_f176 a h, publicBatchWrapper4_f177 a h, publicBatchWrapper4_f178 a h, publicBatchWrapper4_f179 a h, publicBatchWrapper4_f180 a h, publicBatchWrapper4_f181 a h, publicBatchWrapper4_f182 a h, publicBatchWrapper4_f183 a h, publicBatchWrapper4_f184 a h, publicBatchWrapper4_f185 a h, publicBatchWrapper4_f186 a h, publicBatchWrapper4_f187 a h, publicBatchWrapper4_f188 a h, publicBatchWrapper4_f189 a h, publicBatchWrapper4_f190 a h, publicBatchWrapper4_f191 a h⟩, ⟨publicBatchWrapper4_f192 a h, publicBatchWrapper4_f193 a h, publicBatchWrapper4_f194 a h, publicBatchWrapper4_f195 a h, publicBatchWrapper4_f196 a h, publicBatchWrapper4_f197 a h, publicBatchWrapper4_f198 a h, publicBatchWrapper4_f199 a h, publicBatchWrapper4_f200 a h, publicBatchWrapper4_f201 a h, publicBatchWrapper4_f202 a h, publicBatchWrapper4_f203 a h, publicBatchWrapper4_f204 a h, publicBatchWrapper4_f205 a h, publicBatchWrapper4_f206 a h, publicBatchWrapper4_f207 a h, publicBatchWrapper4_f208 a h⟩⟩

end Plonky2Spec.Generated
