/-
  AUTO-GENERATED — do not edit by hand.

  Produced by `qp-plonky2-constraint-exporter` (`gadget.rs`) from the leaf circuit trace
  (`qp-zk-circuits/formal/traces/leaf_circuit.json`, recorded by `TracingBuilder`
  while `build_leaf_constraints` ran on the real builder): the
  pre-`build` constraint system and the gadget calls recorded while building it.
  Each theorem's proof is generated too, one block per recorded gadget call, from
  the ops and copy constraints the builder emitted for it.
  Regenerate with:

      cargo run -p qp-plonky2-constraint-exporter --bin export-constraints
-/
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.LinearCombination
import Plonky2Spec.WiringGadgets
import Plonky2Spec.WiringSponge

namespace Plonky2Spec.Generated

open Plonky2Spec.Wiring
open Plonky2Spec.Poseidon2 (St)
open Plonky2Spec.Sponge (spongeHash pad10 addBlock rate absorbMsg_block8 absorbMsg_nil)

set_option linter.all false

variable {p : ℕ} [Fact p.Prime]

/-- `leafCircuit.copies`, items `0..32`. -/
noncomputable def leafCircuit.copies0 : List (Target × Target) := [
    (.virt 12, .wire 0 0),
    (.virt 12, .wire 0 1),
    (.virt 12, .wire 0 2),
    (.wire 0 3, .virt 13),
    (.virt 14, .wire 0 4),
    (.virt 14, .wire 0 5),
    (.virt 14, .wire 0 6),
    (.wire 0 7, .virt 13),
    (.virt 15, .wire 0 8),
    (.virt 15, .wire 0 9),
    (.virt 15, .wire 0 10),
    (.wire 0 11, .virt 13),
    (.virt 16, .wire 0 12),
    (.virt 16, .wire 0 13),
    (.virt 16, .wire 0 14),
    (.wire 0 15, .virt 13),
    (.virt 17, .wire 0 16),
    (.virt 17, .wire 0 17),
    (.virt 17, .wire 0 18),
    (.wire 0 19, .virt 13),
    (.virt 18, .wire 0 20),
    (.virt 18, .wire 0 21),
    (.virt 18, .wire 0 22),
    (.wire 0 23, .virt 13),
    (.virt 19, .wire 0 24),
    (.virt 19, .wire 0 25),
    (.virt 19, .wire 0 26),
    (.wire 0 27, .virt 13),
    (.virt 20, .wire 0 28),
    (.virt 20, .wire 0 29),
    (.virt 20, .wire 0 30),
    (.wire 0 31, .virt 13)
  ]

/-- `leafCircuit.copies`, items `32..64`. -/
noncomputable def leafCircuit.copies1 : List (Target × Target) := [
    (.virt 21, .wire 0 32),
    (.virt 21, .wire 0 33),
    (.virt 21, .wire 0 34),
    (.wire 0 35, .virt 13),
    (.virt 22, .wire 0 36),
    (.virt 22, .wire 0 37),
    (.virt 22, .wire 0 38),
    (.wire 0 39, .virt 13),
    (.virt 23, .wire 0 40),
    (.virt 23, .wire 0 41),
    (.virt 23, .wire 0 42),
    (.wire 0 43, .virt 13),
    (.virt 24, .wire 0 44),
    (.virt 24, .wire 0 45),
    (.virt 24, .wire 0 46),
    (.wire 0 47, .virt 13),
    (.virt 25, .wire 0 48),
    (.virt 25, .wire 0 49),
    (.virt 25, .wire 0 50),
    (.wire 0 51, .virt 13),
    (.virt 26, .wire 0 52),
    (.virt 26, .wire 0 53),
    (.virt 26, .wire 0 54),
    (.wire 0 55, .virt 13),
    (.virt 27, .wire 0 56),
    (.virt 27, .wire 0 57),
    (.virt 27, .wire 0 58),
    (.wire 0 59, .virt 13),
    (.virt 28, .wire 1 0),
    (.virt 28, .wire 1 1),
    (.virt 28, .wire 1 2),
    (.wire 1 3, .virt 13)
  ]

/-- `leafCircuit.copies`, items `64..96`. -/
noncomputable def leafCircuit.copies2 : List (Target × Target) := [
    (.virt 285, .wire 1 4),
    (.virt 285, .wire 1 5),
    (.virt 285, .wire 1 6),
    (.wire 1 7, .virt 13),
    (.virt 286, .wire 1 8),
    (.virt 286, .wire 1 9),
    (.virt 286, .wire 1 10),
    (.wire 1 11, .virt 13),
    (.virt 287, .wire 1 12),
    (.virt 287, .wire 1 13),
    (.virt 287, .wire 1 14),
    (.wire 1 15, .virt 13),
    (.virt 288, .wire 1 16),
    (.virt 288, .wire 1 17),
    (.virt 288, .wire 1 18),
    (.wire 1 19, .virt 13),
    (.virt 289, .wire 1 20),
    (.virt 289, .wire 1 21),
    (.virt 289, .wire 1 22),
    (.wire 1 23, .virt 13),
    (.virt 290, .wire 1 24),
    (.virt 290, .wire 1 25),
    (.virt 290, .wire 1 26),
    (.wire 1 27, .virt 13),
    (.virt 291, .wire 1 28),
    (.virt 291, .wire 1 29),
    (.virt 291, .wire 1 30),
    (.wire 1 31, .virt 13),
    (.virt 292, .wire 1 32),
    (.virt 292, .wire 1 33),
    (.virt 292, .wire 1 34),
    (.wire 1 35, .virt 13)
  ]

/-- `leafCircuit.copies`, items `96..128`. -/
noncomputable def leafCircuit.copies3 : List (Target × Target) := [
    (.virt 293, .wire 1 36),
    (.virt 293, .wire 1 37),
    (.virt 293, .wire 1 38),
    (.wire 1 39, .virt 13),
    (.virt 294, .wire 1 40),
    (.virt 294, .wire 1 41),
    (.virt 294, .wire 1 42),
    (.wire 1 43, .virt 13),
    (.virt 295, .wire 1 44),
    (.virt 295, .wire 1 45),
    (.virt 295, .wire 1 46),
    (.wire 1 47, .virt 13),
    (.virt 296, .wire 1 48),
    (.virt 296, .wire 1 49),
    (.virt 296, .wire 1 50),
    (.wire 1 51, .virt 13),
    (.virt 297, .wire 1 52),
    (.virt 297, .wire 1 53),
    (.virt 297, .wire 1 54),
    (.wire 1 55, .virt 13),
    (.virt 298, .wire 1 56),
    (.virt 298, .wire 1 57),
    (.virt 298, .wire 1 58),
    (.wire 1 59, .virt 13),
    (.virt 299, .wire 2 0),
    (.virt 299, .wire 2 1),
    (.virt 299, .wire 2 2),
    (.wire 2 3, .virt 13),
    (.virt 300, .wire 2 4),
    (.virt 300, .wire 2 5),
    (.virt 300, .wire 2 6),
    (.wire 2 7, .virt 13)
  ]

/-- `leafCircuit.copies`, items `128..160`. -/
noncomputable def leafCircuit.copies4 : List (Target × Target) := [
    (.virt 301, .wire 2 8),
    (.virt 301, .wire 2 9),
    (.virt 301, .wire 2 10),
    (.wire 2 11, .virt 13),
    (.virt 302, .wire 2 12),
    (.virt 302, .wire 2 13),
    (.virt 302, .wire 2 14),
    (.wire 2 15, .virt 13),
    (.virt 303, .wire 2 16),
    (.virt 303, .wire 2 17),
    (.virt 303, .wire 2 18),
    (.wire 2 19, .virt 13),
    (.virt 304, .wire 2 20),
    (.virt 304, .wire 2 21),
    (.virt 304, .wire 2 22),
    (.wire 2 23, .virt 13),
    (.virt 305, .wire 2 24),
    (.virt 305, .wire 2 25),
    (.virt 305, .wire 2 26),
    (.wire 2 27, .virt 13),
    (.virt 306, .wire 2 28),
    (.virt 306, .wire 2 29),
    (.virt 306, .wire 2 30),
    (.wire 2 31, .virt 13),
    (.virt 307, .wire 2 32),
    (.virt 307, .wire 2 33),
    (.virt 307, .wire 2 34),
    (.wire 2 35, .virt 13),
    (.virt 308, .wire 2 36),
    (.virt 308, .wire 2 37),
    (.virt 308, .wire 2 38),
    (.wire 2 39, .virt 13)
  ]

/-- `leafCircuit.copies`, items `160..192`. -/
noncomputable def leafCircuit.copies5 : List (Target × Target) := [
    (.virt 309, .wire 2 40),
    (.virt 309, .wire 2 41),
    (.virt 309, .wire 2 42),
    (.wire 2 43, .virt 13),
    (.virt 310, .wire 2 44),
    (.virt 310, .wire 2 45),
    (.virt 310, .wire 2 46),
    (.wire 2 47, .virt 13),
    (.virt 311, .wire 2 48),
    (.virt 311, .wire 2 49),
    (.virt 311, .wire 2 50),
    (.wire 2 51, .virt 13),
    (.virt 312, .wire 2 52),
    (.virt 312, .wire 2 53),
    (.virt 312, .wire 2 54),
    (.wire 2 55, .virt 13),
    (.virt 313, .wire 2 56),
    (.virt 313, .wire 2 57),
    (.virt 313, .wire 2 58),
    (.wire 2 59, .virt 13),
    (.virt 314, .wire 3 0),
    (.virt 314, .wire 3 1),
    (.virt 314, .wire 3 2),
    (.wire 3 3, .virt 13),
    (.virt 315, .wire 3 4),
    (.virt 315, .wire 3 5),
    (.virt 315, .wire 3 6),
    (.wire 3 7, .virt 13),
    (.virt 316, .wire 3 8),
    (.virt 316, .wire 3 9),
    (.virt 316, .wire 3 10),
    (.wire 3 11, .virt 13)
  ]

/-- `leafCircuit.copies`, items `192..224`. -/
noncomputable def leafCircuit.copies6 : List (Target × Target) := [
    (.virt 384, .wire 4 0),
    (.virt 385, .wire 4 1),
    (.virt 386, .wire 4 2),
    (.virt 331, .wire 4 3),
    (.virt 332, .wire 4 4),
    (.virt 333, .wire 4 5),
    (.virt 334, .wire 4 6),
    (.virt 386, .wire 4 7),
    (.virt 13, .wire 4 8),
    (.virt 13, .wire 4 9),
    (.virt 13, .wire 4 10),
    (.virt 13, .wire 4 11),
    (.wire 4 12, .wire 5 0),
    (.wire 4 13, .wire 5 1),
    (.wire 4 14, .wire 5 2),
    (.wire 4 15, .wire 5 3),
    (.virt 386, .wire 5 4),
    (.virt 13, .wire 5 5),
    (.virt 13, .wire 5 6),
    (.virt 13, .wire 5 7),
    (.virt 13, .wire 5 8),
    (.virt 13, .wire 5 9),
    (.virt 13, .wire 5 10),
    (.virt 13, .wire 5 11),
    (.wire 5 12, .virt 327),
    (.wire 5 13, .virt 328),
    (.wire 5 14, .virt 329),
    (.wire 5 15, .virt 330),
    (.wire 6 33, .virt 13),
    (.wire 6 34, .virt 13),
    (.wire 6 35, .virt 13),
    (.wire 6 36, .virt 13)
  ]

/-- `leafCircuit.copies`, items `224..256`. -/
noncomputable def leafCircuit.copies7 : List (Target × Target) := [
    (.wire 6 37, .virt 13),
    (.wire 6 38, .virt 13),
    (.wire 6 39, .virt 13),
    (.wire 6 40, .virt 13),
    (.wire 6 41, .virt 13),
    (.wire 6 42, .virt 13),
    (.wire 6 43, .virt 13),
    (.wire 6 44, .virt 13),
    (.wire 6 45, .virt 13),
    (.wire 6 46, .virt 13),
    (.wire 6 47, .virt 13),
    (.wire 6 48, .virt 13),
    (.wire 6 49, .virt 13),
    (.wire 6 50, .virt 13),
    (.wire 6 51, .virt 13),
    (.wire 6 52, .virt 13),
    (.wire 6 53, .virt 13),
    (.wire 6 54, .virt 13),
    (.wire 6 55, .virt 13),
    (.wire 6 56, .virt 13),
    (.wire 6 57, .virt 13),
    (.wire 6 58, .virt 13),
    (.wire 6 59, .virt 13),
    (.wire 6 0, .virt 5),
    (.wire 7 33, .virt 13),
    (.wire 7 34, .virt 13),
    (.wire 7 35, .virt 13),
    (.wire 7 36, .virt 13),
    (.wire 7 37, .virt 13),
    (.wire 7 38, .virt 13),
    (.wire 7 39, .virt 13),
    (.wire 7 40, .virt 13)
  ]

/-- `leafCircuit.copies`, items `256..288`. -/
noncomputable def leafCircuit.copies8 : List (Target × Target) := [
    (.wire 7 41, .virt 13),
    (.wire 7 42, .virt 13),
    (.wire 7 43, .virt 13),
    (.wire 7 44, .virt 13),
    (.wire 7 45, .virt 13),
    (.wire 7 46, .virt 13),
    (.wire 7 47, .virt 13),
    (.wire 7 48, .virt 13),
    (.wire 7 49, .virt 13),
    (.wire 7 50, .virt 13),
    (.wire 7 51, .virt 13),
    (.wire 7 52, .virt 13),
    (.wire 7 53, .virt 13),
    (.wire 7 54, .virt 13),
    (.wire 7 55, .virt 13),
    (.wire 7 56, .virt 13),
    (.wire 7 57, .virt 13),
    (.wire 7 58, .virt 13),
    (.wire 7 59, .virt 13),
    (.wire 7 0, .virt 6),
    (.wire 8 33, .virt 13),
    (.wire 8 34, .virt 13),
    (.wire 8 35, .virt 13),
    (.wire 8 36, .virt 13),
    (.wire 8 37, .virt 13),
    (.wire 8 38, .virt 13),
    (.wire 8 39, .virt 13),
    (.wire 8 40, .virt 13),
    (.wire 8 41, .virt 13),
    (.wire 8 42, .virt 13),
    (.wire 8 43, .virt 13),
    (.wire 8 44, .virt 13)
  ]

/-- `leafCircuit.copies`, items `288..320`. -/
noncomputable def leafCircuit.copies9 : List (Target × Target) := [
    (.wire 8 45, .virt 13),
    (.wire 8 46, .virt 13),
    (.wire 8 47, .virt 13),
    (.wire 8 48, .virt 13),
    (.wire 8 49, .virt 13),
    (.wire 8 50, .virt 13),
    (.wire 8 51, .virt 13),
    (.wire 8 52, .virt 13),
    (.wire 8 53, .virt 13),
    (.wire 8 54, .virt 13),
    (.wire 8 55, .virt 13),
    (.wire 8 56, .virt 13),
    (.wire 8 57, .virt 13),
    (.wire 8 58, .virt 13),
    (.wire 8 59, .virt 13),
    (.wire 8 0, .virt 0),
    (.wire 9 33, .virt 13),
    (.wire 9 34, .virt 13),
    (.wire 9 35, .virt 13),
    (.wire 9 36, .virt 13),
    (.wire 9 37, .virt 13),
    (.wire 9 38, .virt 13),
    (.wire 9 39, .virt 13),
    (.wire 9 40, .virt 13),
    (.wire 9 41, .virt 13),
    (.wire 9 42, .virt 13),
    (.wire 9 43, .virt 13),
    (.wire 9 44, .virt 13),
    (.wire 9 45, .virt 13),
    (.wire 9 46, .virt 13),
    (.wire 9 47, .virt 13),
    (.wire 9 48, .virt 13)
  ]

/-- `leafCircuit.copies`, items `320..352`. -/
noncomputable def leafCircuit.copies10 : List (Target × Target) := [
    (.wire 9 49, .virt 13),
    (.wire 9 50, .virt 13),
    (.wire 9 51, .virt 13),
    (.wire 9 52, .virt 13),
    (.wire 9 53, .virt 13),
    (.wire 9 54, .virt 13),
    (.wire 9 55, .virt 13),
    (.wire 9 56, .virt 13),
    (.wire 9 57, .virt 13),
    (.wire 9 58, .virt 13),
    (.wire 9 59, .virt 13),
    (.wire 9 0, .virt 7),
    (.virt 1, .wire 10 0),
    (.virt 2, .wire 10 1),
    (.virt 3, .wire 10 2),
    (.virt 4, .wire 10 3),
    (.virt 5, .wire 10 4),
    (.virt 6, .wire 10 5),
    (.virt 0, .wire 10 6),
    (.virt 7, .wire 10 7),
    (.virt 13, .wire 10 8),
    (.virt 13, .wire 10 9),
    (.virt 13, .wire 10 10),
    (.virt 13, .wire 10 11),
    (.wire 10 12, .wire 11 0),
    (.virt 386, .wire 11 1),
    (.virt 386, .wire 11 2),
    (.wire 11 3, .wire 12 0),
    (.wire 10 13, .wire 12 1),
    (.wire 10 14, .wire 12 2),
    (.wire 10 15, .wire 12 3),
    (.wire 10 16, .wire 12 4)
  ]

/-- `leafCircuit.copies`, items `352..384`. -/
noncomputable def leafCircuit.copies11 : List (Target × Target) := [
    (.wire 10 17, .wire 12 5),
    (.wire 10 18, .wire 12 6),
    (.wire 10 19, .wire 12 7),
    (.wire 10 20, .wire 12 8),
    (.wire 10 21, .wire 12 9),
    (.wire 10 22, .wire 12 10),
    (.wire 10 23, .wire 12 11),
    (.virt 12, .wire 13 0),
    (.virt 14, .wire 13 1),
    (.virt 12, .wire 13 2),
    (.wire 13 3, .virt 14),
    (.virt 14, .wire 13 4),
    (.virt 15, .wire 13 5),
    (.virt 14, .wire 13 6),
    (.wire 13 7, .virt 15),
    (.virt 15, .wire 13 8),
    (.virt 16, .wire 13 9),
    (.virt 15, .wire 13 10),
    (.wire 13 11, .virt 16),
    (.virt 16, .wire 13 12),
    (.virt 17, .wire 13 13),
    (.virt 16, .wire 13 14),
    (.wire 13 15, .virt 17),
    (.virt 17, .wire 13 16),
    (.virt 18, .wire 13 17),
    (.virt 17, .wire 13 18),
    (.wire 13 19, .virt 18),
    (.virt 18, .wire 13 20),
    (.virt 19, .wire 13 21),
    (.virt 18, .wire 13 22),
    (.wire 13 23, .virt 19),
    (.virt 19, .wire 13 24)
  ]

/-- `leafCircuit.copies`, items `384..416`. -/
noncomputable def leafCircuit.copies12 : List (Target × Target) := [
    (.virt 20, .wire 13 25),
    (.virt 19, .wire 13 26),
    (.wire 13 27, .virt 20),
    (.virt 20, .wire 13 28),
    (.virt 21, .wire 13 29),
    (.virt 20, .wire 13 30),
    (.wire 13 31, .virt 21),
    (.virt 21, .wire 13 32),
    (.virt 22, .wire 13 33),
    (.virt 21, .wire 13 34),
    (.wire 13 35, .virt 22),
    (.virt 22, .wire 13 36),
    (.virt 23, .wire 13 37),
    (.virt 22, .wire 13 38),
    (.wire 13 39, .virt 23),
    (.virt 23, .wire 13 40),
    (.virt 24, .wire 13 41),
    (.virt 23, .wire 13 42),
    (.wire 13 43, .virt 24),
    (.virt 24, .wire 13 44),
    (.virt 25, .wire 13 45),
    (.virt 24, .wire 13 46),
    (.wire 13 47, .virt 25),
    (.virt 25, .wire 13 48),
    (.virt 26, .wire 13 49),
    (.virt 25, .wire 13 50),
    (.wire 13 51, .virt 26),
    (.virt 26, .wire 13 52),
    (.virt 27, .wire 13 53),
    (.virt 26, .wire 13 54),
    (.wire 13 55, .virt 27),
    (.virt 27, .wire 13 56)
  ]

/-- `leafCircuit.copies`, items `416..448`. -/
noncomputable def leafCircuit.copies13 : List (Target × Target) := [
    (.virt 28, .wire 13 57),
    (.virt 27, .wire 13 58),
    (.wire 13 59, .virt 28),
    (.virt 285, .wire 3 12),
    (.virt 29, .wire 3 13),
    (.virt 29, .wire 3 14),
    (.virt 285, .wire 3 16),
    (.virt 33, .wire 3 17),
    (.wire 3 15, .wire 3 18),
    (.virt 285, .wire 3 20),
    (.virt 37, .wire 3 21),
    (.virt 37, .wire 3 22),
    (.virt 285, .wire 3 24),
    (.virt 41, .wire 3 25),
    (.wire 3 23, .wire 3 26),
    (.virt 286, .wire 3 28),
    (.wire 3 19, .wire 3 29),
    (.wire 3 19, .wire 3 30),
    (.virt 286, .wire 3 32),
    (.wire 3 27, .wire 3 33),
    (.wire 3 31, .wire 3 34),
    (.wire 3 35, .wire 12 12),
    (.virt 285, .wire 3 36),
    (.virt 30, .wire 3 37),
    (.virt 30, .wire 3 38),
    (.virt 285, .wire 3 40),
    (.virt 34, .wire 3 41),
    (.wire 3 39, .wire 3 42),
    (.virt 285, .wire 3 44),
    (.virt 38, .wire 3 45),
    (.virt 38, .wire 3 46),
    (.virt 285, .wire 3 48)
  ]

/-- `leafCircuit.copies`, items `448..480`. -/
noncomputable def leafCircuit.copies14 : List (Target × Target) := [
    (.virt 42, .wire 3 49),
    (.wire 3 47, .wire 3 50),
    (.virt 286, .wire 3 52),
    (.wire 3 43, .wire 3 53),
    (.wire 3 43, .wire 3 54),
    (.virt 286, .wire 3 56),
    (.wire 3 51, .wire 3 57),
    (.wire 3 55, .wire 3 58),
    (.wire 3 59, .wire 12 13),
    (.virt 285, .wire 14 0),
    (.virt 31, .wire 14 1),
    (.virt 31, .wire 14 2),
    (.virt 285, .wire 14 4),
    (.virt 35, .wire 14 5),
    (.wire 14 3, .wire 14 6),
    (.virt 285, .wire 14 8),
    (.virt 39, .wire 14 9),
    (.virt 39, .wire 14 10),
    (.virt 285, .wire 14 12),
    (.virt 43, .wire 14 13),
    (.wire 14 11, .wire 14 14),
    (.virt 286, .wire 14 16),
    (.wire 14 7, .wire 14 17),
    (.wire 14 7, .wire 14 18),
    (.virt 286, .wire 14 20),
    (.wire 14 15, .wire 14 21),
    (.wire 14 19, .wire 14 22),
    (.wire 14 23, .wire 12 14),
    (.virt 285, .wire 14 24),
    (.virt 32, .wire 14 25),
    (.virt 32, .wire 14 26),
    (.virt 285, .wire 14 28)
  ]

/-- `leafCircuit.copies`, items `480..512`. -/
noncomputable def leafCircuit.copies15 : List (Target × Target) := [
    (.virt 36, .wire 14 29),
    (.wire 14 27, .wire 14 30),
    (.virt 285, .wire 14 32),
    (.virt 40, .wire 14 33),
    (.virt 40, .wire 14 34),
    (.virt 285, .wire 14 36),
    (.virt 44, .wire 14 37),
    (.wire 14 35, .wire 14 38),
    (.virt 286, .wire 14 40),
    (.wire 14 31, .wire 14 41),
    (.wire 14 31, .wire 14 42),
    (.virt 286, .wire 14 44),
    (.wire 14 39, .wire 14 45),
    (.wire 14 43, .wire 14 46),
    (.wire 14 47, .wire 12 15),
    (.virt 29, .wire 15 0),
    (.virt 30, .wire 15 1),
    (.virt 31, .wire 15 2),
    (.virt 32, .wire 15 3),
    (.virt 33, .wire 15 4),
    (.virt 34, .wire 15 5),
    (.virt 35, .wire 15 6),
    (.virt 36, .wire 15 7),
    (.virt 13, .wire 15 8),
    (.virt 13, .wire 15 9),
    (.virt 13, .wire 15 10),
    (.virt 13, .wire 15 11),
    (.wire 15 12, .wire 11 4),
    (.virt 386, .wire 11 5),
    (.virt 37, .wire 11 6),
    (.wire 15 13, .wire 11 8),
    (.virt 386, .wire 11 9)
  ]

/-- `leafCircuit.copies`, items `512..544`. -/
noncomputable def leafCircuit.copies16 : List (Target × Target) := [
    (.virt 38, .wire 11 10),
    (.wire 15 14, .wire 11 12),
    (.virt 386, .wire 11 13),
    (.virt 39, .wire 11 14),
    (.wire 15 15, .wire 11 16),
    (.virt 386, .wire 11 17),
    (.virt 40, .wire 11 18),
    (.wire 15 16, .wire 11 20),
    (.virt 386, .wire 11 21),
    (.virt 41, .wire 11 22),
    (.wire 15 17, .wire 11 24),
    (.virt 386, .wire 11 25),
    (.virt 42, .wire 11 26),
    (.wire 15 18, .wire 11 28),
    (.virt 386, .wire 11 29),
    (.virt 43, .wire 11 30),
    (.wire 15 19, .wire 11 32),
    (.virt 386, .wire 11 33),
    (.virt 44, .wire 11 34),
    (.wire 11 7, .wire 16 0),
    (.wire 11 11, .wire 16 1),
    (.wire 11 15, .wire 16 2),
    (.wire 11 19, .wire 16 3),
    (.wire 11 23, .wire 16 4),
    (.wire 11 27, .wire 16 5),
    (.wire 11 31, .wire 16 6),
    (.wire 11 35, .wire 16 7),
    (.wire 15 20, .wire 16 8),
    (.wire 15 21, .wire 16 9),
    (.wire 15 22, .wire 16 10),
    (.wire 15 23, .wire 16 11),
    (.wire 16 12, .wire 11 36)
  ]

/-- `leafCircuit.copies`, items `544..576`. -/
noncomputable def leafCircuit.copies17 : List (Target × Target) := [
    (.virt 386, .wire 11 37),
    (.virt 386, .wire 11 38),
    (.wire 11 39, .wire 17 0),
    (.wire 16 13, .wire 17 1),
    (.wire 16 14, .wire 17 2),
    (.wire 16 15, .wire 17 3),
    (.wire 16 16, .wire 17 4),
    (.wire 16 17, .wire 17 5),
    (.wire 16 18, .wire 17 6),
    (.wire 16 19, .wire 17 7),
    (.wire 16 20, .wire 17 8),
    (.wire 16 21, .wire 17 9),
    (.wire 16 22, .wire 17 10),
    (.wire 16 23, .wire 17 11),
    (.virt 12, .wire 14 48),
    (.wire 12 12, .wire 14 49),
    (.wire 12 12, .wire 14 50),
    (.virt 12, .wire 14 52),
    (.wire 17 12, .wire 14 53),
    (.wire 14 51, .wire 14 54),
    (.virt 12, .wire 14 56),
    (.wire 12 13, .wire 14 57),
    (.wire 12 13, .wire 14 58),
    (.virt 12, .wire 18 0),
    (.wire 17 13, .wire 18 1),
    (.wire 14 59, .wire 18 2),
    (.virt 12, .wire 18 4),
    (.wire 12 14, .wire 18 5),
    (.wire 12 14, .wire 18 6),
    (.virt 12, .wire 18 8),
    (.wire 17 14, .wire 18 9),
    (.wire 18 7, .wire 18 10)
  ]

/-- `leafCircuit.copies`, items `576..608`. -/
noncomputable def leafCircuit.copies18 : List (Target × Target) := [
    (.virt 12, .wire 18 12),
    (.wire 12 15, .wire 18 13),
    (.wire 12 15, .wire 18 14),
    (.virt 12, .wire 18 16),
    (.wire 17 15, .wire 18 17),
    (.wire 18 15, .wire 18 18),
    (.virt 287, .wire 18 20),
    (.virt 45, .wire 18 21),
    (.virt 45, .wire 18 22),
    (.virt 287, .wire 18 24),
    (.virt 49, .wire 18 25),
    (.wire 18 23, .wire 18 26),
    (.virt 287, .wire 18 28),
    (.virt 53, .wire 18 29),
    (.virt 53, .wire 18 30),
    (.virt 287, .wire 18 32),
    (.virt 57, .wire 18 33),
    (.wire 18 31, .wire 18 34),
    (.virt 288, .wire 18 36),
    (.wire 18 27, .wire 18 37),
    (.wire 18 27, .wire 18 38),
    (.virt 288, .wire 18 40),
    (.wire 18 35, .wire 18 41),
    (.wire 18 39, .wire 18 42),
    (.wire 18 43, .wire 14 55),
    (.virt 287, .wire 18 44),
    (.virt 46, .wire 18 45),
    (.virt 46, .wire 18 46),
    (.virt 287, .wire 18 48),
    (.virt 50, .wire 18 49),
    (.wire 18 47, .wire 18 50),
    (.virt 287, .wire 18 52)
  ]

/-- `leafCircuit.copies`, items `608..640`. -/
noncomputable def leafCircuit.copies19 : List (Target × Target) := [
    (.virt 54, .wire 18 53),
    (.virt 54, .wire 18 54),
    (.virt 287, .wire 18 56),
    (.virt 58, .wire 18 57),
    (.wire 18 55, .wire 18 58),
    (.virt 288, .wire 19 0),
    (.wire 18 51, .wire 19 1),
    (.wire 18 51, .wire 19 2),
    (.virt 288, .wire 19 4),
    (.wire 18 59, .wire 19 5),
    (.wire 19 3, .wire 19 6),
    (.wire 19 7, .wire 18 3),
    (.virt 287, .wire 19 8),
    (.virt 47, .wire 19 9),
    (.virt 47, .wire 19 10),
    (.virt 287, .wire 19 12),
    (.virt 51, .wire 19 13),
    (.wire 19 11, .wire 19 14),
    (.virt 287, .wire 19 16),
    (.virt 55, .wire 19 17),
    (.virt 55, .wire 19 18),
    (.virt 287, .wire 19 20),
    (.virt 59, .wire 19 21),
    (.wire 19 19, .wire 19 22),
    (.virt 288, .wire 19 24),
    (.wire 19 15, .wire 19 25),
    (.wire 19 15, .wire 19 26),
    (.virt 288, .wire 19 28),
    (.wire 19 23, .wire 19 29),
    (.wire 19 27, .wire 19 30),
    (.wire 19 31, .wire 18 11),
    (.virt 287, .wire 19 32)
  ]

/-- `leafCircuit.copies`, items `640..672`. -/
noncomputable def leafCircuit.copies20 : List (Target × Target) := [
    (.virt 48, .wire 19 33),
    (.virt 48, .wire 19 34),
    (.virt 287, .wire 19 36),
    (.virt 52, .wire 19 37),
    (.wire 19 35, .wire 19 38),
    (.virt 287, .wire 19 40),
    (.virt 56, .wire 19 41),
    (.virt 56, .wire 19 42),
    (.virt 287, .wire 19 44),
    (.virt 60, .wire 19 45),
    (.wire 19 43, .wire 19 46),
    (.virt 288, .wire 19 48),
    (.wire 19 39, .wire 19 49),
    (.wire 19 39, .wire 19 50),
    (.virt 288, .wire 19 52),
    (.wire 19 47, .wire 19 53),
    (.wire 19 51, .wire 19 54),
    (.wire 19 55, .wire 18 19),
    (.virt 45, .wire 20 0),
    (.virt 46, .wire 20 1),
    (.virt 47, .wire 20 2),
    (.virt 48, .wire 20 3),
    (.virt 49, .wire 20 4),
    (.virt 50, .wire 20 5),
    (.virt 51, .wire 20 6),
    (.virt 52, .wire 20 7),
    (.virt 13, .wire 20 8),
    (.virt 13, .wire 20 9),
    (.virt 13, .wire 20 10),
    (.virt 13, .wire 20 11),
    (.wire 20 12, .wire 11 40),
    (.virt 386, .wire 11 41)
  ]

/-- `leafCircuit.copies`, items `672..704`. -/
noncomputable def leafCircuit.copies21 : List (Target × Target) := [
    (.virt 53, .wire 11 42),
    (.wire 20 13, .wire 11 44),
    (.virt 386, .wire 11 45),
    (.virt 54, .wire 11 46),
    (.wire 20 14, .wire 11 48),
    (.virt 386, .wire 11 49),
    (.virt 55, .wire 11 50),
    (.wire 20 15, .wire 11 52),
    (.virt 386, .wire 11 53),
    (.virt 56, .wire 11 54),
    (.wire 20 16, .wire 11 56),
    (.virt 386, .wire 11 57),
    (.virt 57, .wire 11 58),
    (.wire 20 17, .wire 21 0),
    (.virt 386, .wire 21 1),
    (.virt 58, .wire 21 2),
    (.wire 20 18, .wire 21 4),
    (.virt 386, .wire 21 5),
    (.virt 59, .wire 21 6),
    (.wire 20 19, .wire 21 8),
    (.virt 386, .wire 21 9),
    (.virt 60, .wire 21 10),
    (.wire 11 43, .wire 22 0),
    (.wire 11 47, .wire 22 1),
    (.wire 11 51, .wire 22 2),
    (.wire 11 55, .wire 22 3),
    (.wire 11 59, .wire 22 4),
    (.wire 21 3, .wire 22 5),
    (.wire 21 7, .wire 22 6),
    (.wire 21 11, .wire 22 7),
    (.wire 20 20, .wire 22 8),
    (.wire 20 21, .wire 22 9)
  ]

/-- `leafCircuit.copies`, items `704..736`. -/
noncomputable def leafCircuit.copies22 : List (Target × Target) := [
    (.wire 20 22, .wire 22 10),
    (.wire 20 23, .wire 22 11),
    (.wire 22 12, .wire 21 12),
    (.virt 386, .wire 21 13),
    (.virt 386, .wire 21 14),
    (.wire 21 15, .wire 23 0),
    (.wire 22 13, .wire 23 1),
    (.wire 22 14, .wire 23 2),
    (.wire 22 15, .wire 23 3),
    (.wire 22 16, .wire 23 4),
    (.wire 22 17, .wire 23 5),
    (.wire 22 18, .wire 23 6),
    (.wire 22 19, .wire 23 7),
    (.wire 22 20, .wire 23 8),
    (.wire 22 21, .wire 23 9),
    (.wire 22 22, .wire 23 10),
    (.wire 22 23, .wire 23 11),
    (.virt 14, .wire 19 56),
    (.wire 14 55, .wire 19 57),
    (.wire 14 55, .wire 19 58),
    (.virt 14, .wire 24 0),
    (.wire 23 12, .wire 24 1),
    (.wire 19 59, .wire 24 2),
    (.virt 14, .wire 24 4),
    (.wire 18 3, .wire 24 5),
    (.wire 18 3, .wire 24 6),
    (.virt 14, .wire 24 8),
    (.wire 23 13, .wire 24 9),
    (.wire 24 7, .wire 24 10),
    (.virt 14, .wire 24 12),
    (.wire 18 11, .wire 24 13),
    (.wire 18 11, .wire 24 14)
  ]

/-- `leafCircuit.copies`, items `736..768`. -/
noncomputable def leafCircuit.copies23 : List (Target × Target) := [
    (.virt 14, .wire 24 16),
    (.wire 23 14, .wire 24 17),
    (.wire 24 15, .wire 24 18),
    (.virt 14, .wire 24 20),
    (.wire 18 19, .wire 24 21),
    (.wire 18 19, .wire 24 22),
    (.virt 14, .wire 24 24),
    (.wire 23 15, .wire 24 25),
    (.wire 24 23, .wire 24 26),
    (.virt 289, .wire 24 28),
    (.virt 61, .wire 24 29),
    (.virt 61, .wire 24 30),
    (.virt 289, .wire 24 32),
    (.virt 65, .wire 24 33),
    (.wire 24 31, .wire 24 34),
    (.virt 289, .wire 24 36),
    (.virt 69, .wire 24 37),
    (.virt 69, .wire 24 38),
    (.virt 289, .wire 24 40),
    (.virt 73, .wire 24 41),
    (.wire 24 39, .wire 24 42),
    (.virt 290, .wire 24 44),
    (.wire 24 35, .wire 24 45),
    (.wire 24 35, .wire 24 46),
    (.virt 290, .wire 24 48),
    (.wire 24 43, .wire 24 49),
    (.wire 24 47, .wire 24 50),
    (.wire 24 51, .wire 24 3),
    (.virt 289, .wire 24 52),
    (.virt 62, .wire 24 53),
    (.virt 62, .wire 24 54),
    (.virt 289, .wire 24 56)
  ]

/-- `leafCircuit.copies`, items `768..800`. -/
noncomputable def leafCircuit.copies24 : List (Target × Target) := [
    (.virt 66, .wire 24 57),
    (.wire 24 55, .wire 24 58),
    (.virt 289, .wire 25 0),
    (.virt 70, .wire 25 1),
    (.virt 70, .wire 25 2),
    (.virt 289, .wire 25 4),
    (.virt 74, .wire 25 5),
    (.wire 25 3, .wire 25 6),
    (.virt 290, .wire 25 8),
    (.wire 24 59, .wire 25 9),
    (.wire 24 59, .wire 25 10),
    (.virt 290, .wire 25 12),
    (.wire 25 7, .wire 25 13),
    (.wire 25 11, .wire 25 14),
    (.wire 25 15, .wire 24 11),
    (.virt 289, .wire 25 16),
    (.virt 63, .wire 25 17),
    (.virt 63, .wire 25 18),
    (.virt 289, .wire 25 20),
    (.virt 67, .wire 25 21),
    (.wire 25 19, .wire 25 22),
    (.virt 289, .wire 25 24),
    (.virt 71, .wire 25 25),
    (.virt 71, .wire 25 26),
    (.virt 289, .wire 25 28),
    (.virt 75, .wire 25 29),
    (.wire 25 27, .wire 25 30),
    (.virt 290, .wire 25 32),
    (.wire 25 23, .wire 25 33),
    (.wire 25 23, .wire 25 34),
    (.virt 290, .wire 25 36),
    (.wire 25 31, .wire 25 37)
  ]

/-- `leafCircuit.copies`, items `800..832`. -/
noncomputable def leafCircuit.copies25 : List (Target × Target) := [
    (.wire 25 35, .wire 25 38),
    (.wire 25 39, .wire 24 19),
    (.virt 289, .wire 25 40),
    (.virt 64, .wire 25 41),
    (.virt 64, .wire 25 42),
    (.virt 289, .wire 25 44),
    (.virt 68, .wire 25 45),
    (.wire 25 43, .wire 25 46),
    (.virt 289, .wire 25 48),
    (.virt 72, .wire 25 49),
    (.virt 72, .wire 25 50),
    (.virt 289, .wire 25 52),
    (.virt 76, .wire 25 53),
    (.wire 25 51, .wire 25 54),
    (.virt 290, .wire 25 56),
    (.wire 25 47, .wire 25 57),
    (.wire 25 47, .wire 25 58),
    (.virt 290, .wire 26 0),
    (.wire 25 55, .wire 26 1),
    (.wire 25 59, .wire 26 2),
    (.wire 26 3, .wire 24 27),
    (.virt 61, .wire 27 0),
    (.virt 62, .wire 27 1),
    (.virt 63, .wire 27 2),
    (.virt 64, .wire 27 3),
    (.virt 65, .wire 27 4),
    (.virt 66, .wire 27 5),
    (.virt 67, .wire 27 6),
    (.virt 68, .wire 27 7),
    (.virt 13, .wire 27 8),
    (.virt 13, .wire 27 9),
    (.virt 13, .wire 27 10)
  ]

/-- `leafCircuit.copies`, items `832..864`. -/
noncomputable def leafCircuit.copies26 : List (Target × Target) := [
    (.virt 13, .wire 27 11),
    (.wire 27 12, .wire 21 16),
    (.virt 386, .wire 21 17),
    (.virt 69, .wire 21 18),
    (.wire 27 13, .wire 21 20),
    (.virt 386, .wire 21 21),
    (.virt 70, .wire 21 22),
    (.wire 27 14, .wire 21 24),
    (.virt 386, .wire 21 25),
    (.virt 71, .wire 21 26),
    (.wire 27 15, .wire 21 28),
    (.virt 386, .wire 21 29),
    (.virt 72, .wire 21 30),
    (.wire 27 16, .wire 21 32),
    (.virt 386, .wire 21 33),
    (.virt 73, .wire 21 34),
    (.wire 27 17, .wire 21 36),
    (.virt 386, .wire 21 37),
    (.virt 74, .wire 21 38),
    (.wire 27 18, .wire 21 40),
    (.virt 386, .wire 21 41),
    (.virt 75, .wire 21 42),
    (.wire 27 19, .wire 21 44),
    (.virt 386, .wire 21 45),
    (.virt 76, .wire 21 46),
    (.wire 21 19, .wire 28 0),
    (.wire 21 23, .wire 28 1),
    (.wire 21 27, .wire 28 2),
    (.wire 21 31, .wire 28 3),
    (.wire 21 35, .wire 28 4),
    (.wire 21 39, .wire 28 5),
    (.wire 21 43, .wire 28 6)
  ]

/-- `leafCircuit.copies`, items `864..896`. -/
noncomputable def leafCircuit.copies27 : List (Target × Target) := [
    (.wire 21 47, .wire 28 7),
    (.wire 27 20, .wire 28 8),
    (.wire 27 21, .wire 28 9),
    (.wire 27 22, .wire 28 10),
    (.wire 27 23, .wire 28 11),
    (.wire 28 12, .wire 21 48),
    (.virt 386, .wire 21 49),
    (.virt 386, .wire 21 50),
    (.wire 21 51, .wire 29 0),
    (.wire 28 13, .wire 29 1),
    (.wire 28 14, .wire 29 2),
    (.wire 28 15, .wire 29 3),
    (.wire 28 16, .wire 29 4),
    (.wire 28 17, .wire 29 5),
    (.wire 28 18, .wire 29 6),
    (.wire 28 19, .wire 29 7),
    (.wire 28 20, .wire 29 8),
    (.wire 28 21, .wire 29 9),
    (.wire 28 22, .wire 29 10),
    (.wire 28 23, .wire 29 11),
    (.virt 15, .wire 26 4),
    (.wire 24 3, .wire 26 5),
    (.wire 24 3, .wire 26 6),
    (.virt 15, .wire 26 8),
    (.wire 29 12, .wire 26 9),
    (.wire 26 7, .wire 26 10),
    (.virt 15, .wire 26 12),
    (.wire 24 11, .wire 26 13),
    (.wire 24 11, .wire 26 14),
    (.virt 15, .wire 26 16),
    (.wire 29 13, .wire 26 17),
    (.wire 26 15, .wire 26 18)
  ]

/-- `leafCircuit.copies`, items `896..928`. -/
noncomputable def leafCircuit.copies28 : List (Target × Target) := [
    (.virt 15, .wire 26 20),
    (.wire 24 19, .wire 26 21),
    (.wire 24 19, .wire 26 22),
    (.virt 15, .wire 26 24),
    (.wire 29 14, .wire 26 25),
    (.wire 26 23, .wire 26 26),
    (.virt 15, .wire 26 28),
    (.wire 24 27, .wire 26 29),
    (.wire 24 27, .wire 26 30),
    (.virt 15, .wire 26 32),
    (.wire 29 15, .wire 26 33),
    (.wire 26 31, .wire 26 34),
    (.virt 291, .wire 26 36),
    (.virt 77, .wire 26 37),
    (.virt 77, .wire 26 38),
    (.virt 291, .wire 26 40),
    (.virt 81, .wire 26 41),
    (.wire 26 39, .wire 26 42),
    (.virt 291, .wire 26 44),
    (.virt 85, .wire 26 45),
    (.virt 85, .wire 26 46),
    (.virt 291, .wire 26 48),
    (.virt 89, .wire 26 49),
    (.wire 26 47, .wire 26 50),
    (.virt 292, .wire 26 52),
    (.wire 26 43, .wire 26 53),
    (.wire 26 43, .wire 26 54),
    (.virt 292, .wire 26 56),
    (.wire 26 51, .wire 26 57),
    (.wire 26 55, .wire 26 58),
    (.wire 26 59, .wire 26 11),
    (.virt 291, .wire 30 0)
  ]

/-- `leafCircuit.copies`, items `928..960`. -/
noncomputable def leafCircuit.copies29 : List (Target × Target) := [
    (.virt 78, .wire 30 1),
    (.virt 78, .wire 30 2),
    (.virt 291, .wire 30 4),
    (.virt 82, .wire 30 5),
    (.wire 30 3, .wire 30 6),
    (.virt 291, .wire 30 8),
    (.virt 86, .wire 30 9),
    (.virt 86, .wire 30 10),
    (.virt 291, .wire 30 12),
    (.virt 90, .wire 30 13),
    (.wire 30 11, .wire 30 14),
    (.virt 292, .wire 30 16),
    (.wire 30 7, .wire 30 17),
    (.wire 30 7, .wire 30 18),
    (.virt 292, .wire 30 20),
    (.wire 30 15, .wire 30 21),
    (.wire 30 19, .wire 30 22),
    (.wire 30 23, .wire 26 19),
    (.virt 291, .wire 30 24),
    (.virt 79, .wire 30 25),
    (.virt 79, .wire 30 26),
    (.virt 291, .wire 30 28),
    (.virt 83, .wire 30 29),
    (.wire 30 27, .wire 30 30),
    (.virt 291, .wire 30 32),
    (.virt 87, .wire 30 33),
    (.virt 87, .wire 30 34),
    (.virt 291, .wire 30 36),
    (.virt 91, .wire 30 37),
    (.wire 30 35, .wire 30 38),
    (.virt 292, .wire 30 40),
    (.wire 30 31, .wire 30 41)
  ]

/-- `leafCircuit.copies`, items `960..992`. -/
noncomputable def leafCircuit.copies30 : List (Target × Target) := [
    (.wire 30 31, .wire 30 42),
    (.virt 292, .wire 30 44),
    (.wire 30 39, .wire 30 45),
    (.wire 30 43, .wire 30 46),
    (.wire 30 47, .wire 26 27),
    (.virt 291, .wire 30 48),
    (.virt 80, .wire 30 49),
    (.virt 80, .wire 30 50),
    (.virt 291, .wire 30 52),
    (.virt 84, .wire 30 53),
    (.wire 30 51, .wire 30 54),
    (.virt 291, .wire 30 56),
    (.virt 88, .wire 30 57),
    (.virt 88, .wire 30 58),
    (.virt 291, .wire 31 0),
    (.virt 92, .wire 31 1),
    (.wire 30 59, .wire 31 2),
    (.virt 292, .wire 31 4),
    (.wire 30 55, .wire 31 5),
    (.wire 30 55, .wire 31 6),
    (.virt 292, .wire 31 8),
    (.wire 31 3, .wire 31 9),
    (.wire 31 7, .wire 31 10),
    (.wire 31 11, .wire 26 35),
    (.virt 77, .wire 32 0),
    (.virt 78, .wire 32 1),
    (.virt 79, .wire 32 2),
    (.virt 80, .wire 32 3),
    (.virt 81, .wire 32 4),
    (.virt 82, .wire 32 5),
    (.virt 83, .wire 32 6),
    (.virt 84, .wire 32 7)
  ]

/-- `leafCircuit.copies`, items `992..1024`. -/
noncomputable def leafCircuit.copies31 : List (Target × Target) := [
    (.virt 13, .wire 32 8),
    (.virt 13, .wire 32 9),
    (.virt 13, .wire 32 10),
    (.virt 13, .wire 32 11),
    (.wire 32 12, .wire 21 52),
    (.virt 386, .wire 21 53),
    (.virt 85, .wire 21 54),
    (.wire 32 13, .wire 21 56),
    (.virt 386, .wire 21 57),
    (.virt 86, .wire 21 58),
    (.wire 32 14, .wire 33 0),
    (.virt 386, .wire 33 1),
    (.virt 87, .wire 33 2),
    (.wire 32 15, .wire 33 4),
    (.virt 386, .wire 33 5),
    (.virt 88, .wire 33 6),
    (.wire 32 16, .wire 33 8),
    (.virt 386, .wire 33 9),
    (.virt 89, .wire 33 10),
    (.wire 32 17, .wire 33 12),
    (.virt 386, .wire 33 13),
    (.virt 90, .wire 33 14),
    (.wire 32 18, .wire 33 16),
    (.virt 386, .wire 33 17),
    (.virt 91, .wire 33 18),
    (.wire 32 19, .wire 33 20),
    (.virt 386, .wire 33 21),
    (.virt 92, .wire 33 22),
    (.wire 21 55, .wire 34 0),
    (.wire 21 59, .wire 34 1),
    (.wire 33 3, .wire 34 2),
    (.wire 33 7, .wire 34 3)
  ]

/-- `leafCircuit.copies`, items `1024..1056`. -/
noncomputable def leafCircuit.copies32 : List (Target × Target) := [
    (.wire 33 11, .wire 34 4),
    (.wire 33 15, .wire 34 5),
    (.wire 33 19, .wire 34 6),
    (.wire 33 23, .wire 34 7),
    (.wire 32 20, .wire 34 8),
    (.wire 32 21, .wire 34 9),
    (.wire 32 22, .wire 34 10),
    (.wire 32 23, .wire 34 11),
    (.wire 34 12, .wire 33 24),
    (.virt 386, .wire 33 25),
    (.virt 386, .wire 33 26),
    (.wire 33 27, .wire 35 0),
    (.wire 34 13, .wire 35 1),
    (.wire 34 14, .wire 35 2),
    (.wire 34 15, .wire 35 3),
    (.wire 34 16, .wire 35 4),
    (.wire 34 17, .wire 35 5),
    (.wire 34 18, .wire 35 6),
    (.wire 34 19, .wire 35 7),
    (.wire 34 20, .wire 35 8),
    (.wire 34 21, .wire 35 9),
    (.wire 34 22, .wire 35 10),
    (.wire 34 23, .wire 35 11),
    (.virt 16, .wire 31 12),
    (.wire 26 11, .wire 31 13),
    (.wire 26 11, .wire 31 14),
    (.virt 16, .wire 31 16),
    (.wire 35 12, .wire 31 17),
    (.wire 31 15, .wire 31 18),
    (.virt 16, .wire 31 20),
    (.wire 26 19, .wire 31 21),
    (.wire 26 19, .wire 31 22)
  ]

/-- `leafCircuit.copies`, items `1056..1088`. -/
noncomputable def leafCircuit.copies33 : List (Target × Target) := [
    (.virt 16, .wire 31 24),
    (.wire 35 13, .wire 31 25),
    (.wire 31 23, .wire 31 26),
    (.virt 16, .wire 31 28),
    (.wire 26 27, .wire 31 29),
    (.wire 26 27, .wire 31 30),
    (.virt 16, .wire 31 32),
    (.wire 35 14, .wire 31 33),
    (.wire 31 31, .wire 31 34),
    (.virt 16, .wire 31 36),
    (.wire 26 35, .wire 31 37),
    (.wire 26 35, .wire 31 38),
    (.virt 16, .wire 31 40),
    (.wire 35 15, .wire 31 41),
    (.wire 31 39, .wire 31 42),
    (.virt 293, .wire 31 44),
    (.virt 93, .wire 31 45),
    (.virt 93, .wire 31 46),
    (.virt 293, .wire 31 48),
    (.virt 97, .wire 31 49),
    (.wire 31 47, .wire 31 50),
    (.virt 293, .wire 31 52),
    (.virt 101, .wire 31 53),
    (.virt 101, .wire 31 54),
    (.virt 293, .wire 31 56),
    (.virt 105, .wire 31 57),
    (.wire 31 55, .wire 31 58),
    (.virt 294, .wire 36 0),
    (.wire 31 51, .wire 36 1),
    (.wire 31 51, .wire 36 2),
    (.virt 294, .wire 36 4),
    (.wire 31 59, .wire 36 5)
  ]

/-- `leafCircuit.copies`, items `1088..1120`. -/
noncomputable def leafCircuit.copies34 : List (Target × Target) := [
    (.wire 36 3, .wire 36 6),
    (.wire 36 7, .wire 31 19),
    (.virt 293, .wire 36 8),
    (.virt 94, .wire 36 9),
    (.virt 94, .wire 36 10),
    (.virt 293, .wire 36 12),
    (.virt 98, .wire 36 13),
    (.wire 36 11, .wire 36 14),
    (.virt 293, .wire 36 16),
    (.virt 102, .wire 36 17),
    (.virt 102, .wire 36 18),
    (.virt 293, .wire 36 20),
    (.virt 106, .wire 36 21),
    (.wire 36 19, .wire 36 22),
    (.virt 294, .wire 36 24),
    (.wire 36 15, .wire 36 25),
    (.wire 36 15, .wire 36 26),
    (.virt 294, .wire 36 28),
    (.wire 36 23, .wire 36 29),
    (.wire 36 27, .wire 36 30),
    (.wire 36 31, .wire 31 27),
    (.virt 293, .wire 36 32),
    (.virt 95, .wire 36 33),
    (.virt 95, .wire 36 34),
    (.virt 293, .wire 36 36),
    (.virt 99, .wire 36 37),
    (.wire 36 35, .wire 36 38),
    (.virt 293, .wire 36 40),
    (.virt 103, .wire 36 41),
    (.virt 103, .wire 36 42),
    (.virt 293, .wire 36 44),
    (.virt 107, .wire 36 45)
  ]

/-- `leafCircuit.copies`, items `1120..1152`. -/
noncomputable def leafCircuit.copies35 : List (Target × Target) := [
    (.wire 36 43, .wire 36 46),
    (.virt 294, .wire 36 48),
    (.wire 36 39, .wire 36 49),
    (.wire 36 39, .wire 36 50),
    (.virt 294, .wire 36 52),
    (.wire 36 47, .wire 36 53),
    (.wire 36 51, .wire 36 54),
    (.wire 36 55, .wire 31 35),
    (.virt 293, .wire 36 56),
    (.virt 96, .wire 36 57),
    (.virt 96, .wire 36 58),
    (.virt 293, .wire 37 0),
    (.virt 100, .wire 37 1),
    (.wire 36 59, .wire 37 2),
    (.virt 293, .wire 37 4),
    (.virt 104, .wire 37 5),
    (.virt 104, .wire 37 6),
    (.virt 293, .wire 37 8),
    (.virt 108, .wire 37 9),
    (.wire 37 7, .wire 37 10),
    (.virt 294, .wire 37 12),
    (.wire 37 3, .wire 37 13),
    (.wire 37 3, .wire 37 14),
    (.virt 294, .wire 37 16),
    (.wire 37 11, .wire 37 17),
    (.wire 37 15, .wire 37 18),
    (.wire 37 19, .wire 31 43),
    (.virt 93, .wire 38 0),
    (.virt 94, .wire 38 1),
    (.virt 95, .wire 38 2),
    (.virt 96, .wire 38 3),
    (.virt 97, .wire 38 4)
  ]

/-- `leafCircuit.copies`, items `1152..1184`. -/
noncomputable def leafCircuit.copies36 : List (Target × Target) := [
    (.virt 98, .wire 38 5),
    (.virt 99, .wire 38 6),
    (.virt 100, .wire 38 7),
    (.virt 13, .wire 38 8),
    (.virt 13, .wire 38 9),
    (.virt 13, .wire 38 10),
    (.virt 13, .wire 38 11),
    (.wire 38 12, .wire 33 28),
    (.virt 386, .wire 33 29),
    (.virt 101, .wire 33 30),
    (.wire 38 13, .wire 33 32),
    (.virt 386, .wire 33 33),
    (.virt 102, .wire 33 34),
    (.wire 38 14, .wire 33 36),
    (.virt 386, .wire 33 37),
    (.virt 103, .wire 33 38),
    (.wire 38 15, .wire 33 40),
    (.virt 386, .wire 33 41),
    (.virt 104, .wire 33 42),
    (.wire 38 16, .wire 33 44),
    (.virt 386, .wire 33 45),
    (.virt 105, .wire 33 46),
    (.wire 38 17, .wire 33 48),
    (.virt 386, .wire 33 49),
    (.virt 106, .wire 33 50),
    (.wire 38 18, .wire 33 52),
    (.virt 386, .wire 33 53),
    (.virt 107, .wire 33 54),
    (.wire 38 19, .wire 33 56),
    (.virt 386, .wire 33 57),
    (.virt 108, .wire 33 58),
    (.wire 33 31, .wire 39 0)
  ]

/-- `leafCircuit.copies`, items `1184..1216`. -/
noncomputable def leafCircuit.copies37 : List (Target × Target) := [
    (.wire 33 35, .wire 39 1),
    (.wire 33 39, .wire 39 2),
    (.wire 33 43, .wire 39 3),
    (.wire 33 47, .wire 39 4),
    (.wire 33 51, .wire 39 5),
    (.wire 33 55, .wire 39 6),
    (.wire 33 59, .wire 39 7),
    (.wire 38 20, .wire 39 8),
    (.wire 38 21, .wire 39 9),
    (.wire 38 22, .wire 39 10),
    (.wire 38 23, .wire 39 11),
    (.wire 39 12, .wire 40 0),
    (.virt 386, .wire 40 1),
    (.virt 386, .wire 40 2),
    (.wire 40 3, .wire 41 0),
    (.wire 39 13, .wire 41 1),
    (.wire 39 14, .wire 41 2),
    (.wire 39 15, .wire 41 3),
    (.wire 39 16, .wire 41 4),
    (.wire 39 17, .wire 41 5),
    (.wire 39 18, .wire 41 6),
    (.wire 39 19, .wire 41 7),
    (.wire 39 20, .wire 41 8),
    (.wire 39 21, .wire 41 9),
    (.wire 39 22, .wire 41 10),
    (.wire 39 23, .wire 41 11),
    (.virt 17, .wire 37 20),
    (.wire 31 19, .wire 37 21),
    (.wire 31 19, .wire 37 22),
    (.virt 17, .wire 37 24),
    (.wire 41 12, .wire 37 25),
    (.wire 37 23, .wire 37 26)
  ]

/-- `leafCircuit.copies`, items `1216..1248`. -/
noncomputable def leafCircuit.copies38 : List (Target × Target) := [
    (.virt 17, .wire 37 28),
    (.wire 31 27, .wire 37 29),
    (.wire 31 27, .wire 37 30),
    (.virt 17, .wire 37 32),
    (.wire 41 13, .wire 37 33),
    (.wire 37 31, .wire 37 34),
    (.virt 17, .wire 37 36),
    (.wire 31 35, .wire 37 37),
    (.wire 31 35, .wire 37 38),
    (.virt 17, .wire 37 40),
    (.wire 41 14, .wire 37 41),
    (.wire 37 39, .wire 37 42),
    (.virt 17, .wire 37 44),
    (.wire 31 43, .wire 37 45),
    (.wire 31 43, .wire 37 46),
    (.virt 17, .wire 37 48),
    (.wire 41 15, .wire 37 49),
    (.wire 37 47, .wire 37 50),
    (.virt 295, .wire 37 52),
    (.virt 109, .wire 37 53),
    (.virt 109, .wire 37 54),
    (.virt 295, .wire 37 56),
    (.virt 113, .wire 37 57),
    (.wire 37 55, .wire 37 58),
    (.virt 295, .wire 42 0),
    (.virt 117, .wire 42 1),
    (.virt 117, .wire 42 2),
    (.virt 295, .wire 42 4),
    (.virt 121, .wire 42 5),
    (.wire 42 3, .wire 42 6),
    (.virt 296, .wire 42 8),
    (.wire 37 59, .wire 42 9)
  ]

/-- `leafCircuit.copies`, items `1248..1280`. -/
noncomputable def leafCircuit.copies39 : List (Target × Target) := [
    (.wire 37 59, .wire 42 10),
    (.virt 296, .wire 42 12),
    (.wire 42 7, .wire 42 13),
    (.wire 42 11, .wire 42 14),
    (.wire 42 15, .wire 37 27),
    (.virt 295, .wire 42 16),
    (.virt 110, .wire 42 17),
    (.virt 110, .wire 42 18),
    (.virt 295, .wire 42 20),
    (.virt 114, .wire 42 21),
    (.wire 42 19, .wire 42 22),
    (.virt 295, .wire 42 24),
    (.virt 118, .wire 42 25),
    (.virt 118, .wire 42 26),
    (.virt 295, .wire 42 28),
    (.virt 122, .wire 42 29),
    (.wire 42 27, .wire 42 30),
    (.virt 296, .wire 42 32),
    (.wire 42 23, .wire 42 33),
    (.wire 42 23, .wire 42 34),
    (.virt 296, .wire 42 36),
    (.wire 42 31, .wire 42 37),
    (.wire 42 35, .wire 42 38),
    (.wire 42 39, .wire 37 35),
    (.virt 295, .wire 42 40),
    (.virt 111, .wire 42 41),
    (.virt 111, .wire 42 42),
    (.virt 295, .wire 42 44),
    (.virt 115, .wire 42 45),
    (.wire 42 43, .wire 42 46),
    (.virt 295, .wire 42 48),
    (.virt 119, .wire 42 49)
  ]

/-- `leafCircuit.copies`, items `1280..1312`. -/
noncomputable def leafCircuit.copies40 : List (Target × Target) := [
    (.virt 119, .wire 42 50),
    (.virt 295, .wire 42 52),
    (.virt 123, .wire 42 53),
    (.wire 42 51, .wire 42 54),
    (.virt 296, .wire 42 56),
    (.wire 42 47, .wire 42 57),
    (.wire 42 47, .wire 42 58),
    (.virt 296, .wire 43 0),
    (.wire 42 55, .wire 43 1),
    (.wire 42 59, .wire 43 2),
    (.wire 43 3, .wire 37 43),
    (.virt 295, .wire 43 4),
    (.virt 112, .wire 43 5),
    (.virt 112, .wire 43 6),
    (.virt 295, .wire 43 8),
    (.virt 116, .wire 43 9),
    (.wire 43 7, .wire 43 10),
    (.virt 295, .wire 43 12),
    (.virt 120, .wire 43 13),
    (.virt 120, .wire 43 14),
    (.virt 295, .wire 43 16),
    (.virt 124, .wire 43 17),
    (.wire 43 15, .wire 43 18),
    (.virt 296, .wire 43 20),
    (.wire 43 11, .wire 43 21),
    (.wire 43 11, .wire 43 22),
    (.virt 296, .wire 43 24),
    (.wire 43 19, .wire 43 25),
    (.wire 43 23, .wire 43 26),
    (.wire 43 27, .wire 37 51),
    (.virt 109, .wire 44 0),
    (.virt 110, .wire 44 1)
  ]

/-- `leafCircuit.copies`, items `1312..1344`. -/
noncomputable def leafCircuit.copies41 : List (Target × Target) := [
    (.virt 111, .wire 44 2),
    (.virt 112, .wire 44 3),
    (.virt 113, .wire 44 4),
    (.virt 114, .wire 44 5),
    (.virt 115, .wire 44 6),
    (.virt 116, .wire 44 7),
    (.virt 13, .wire 44 8),
    (.virt 13, .wire 44 9),
    (.virt 13, .wire 44 10),
    (.virt 13, .wire 44 11),
    (.wire 44 12, .wire 40 4),
    (.virt 386, .wire 40 5),
    (.virt 117, .wire 40 6),
    (.wire 44 13, .wire 40 8),
    (.virt 386, .wire 40 9),
    (.virt 118, .wire 40 10),
    (.wire 44 14, .wire 40 12),
    (.virt 386, .wire 40 13),
    (.virt 119, .wire 40 14),
    (.wire 44 15, .wire 40 16),
    (.virt 386, .wire 40 17),
    (.virt 120, .wire 40 18),
    (.wire 44 16, .wire 40 20),
    (.virt 386, .wire 40 21),
    (.virt 121, .wire 40 22),
    (.wire 44 17, .wire 40 24),
    (.virt 386, .wire 40 25),
    (.virt 122, .wire 40 26),
    (.wire 44 18, .wire 40 28),
    (.virt 386, .wire 40 29),
    (.virt 123, .wire 40 30),
    (.wire 44 19, .wire 40 32)
  ]

/-- `leafCircuit.copies`, items `1344..1376`. -/
noncomputable def leafCircuit.copies42 : List (Target × Target) := [
    (.virt 386, .wire 40 33),
    (.virt 124, .wire 40 34),
    (.wire 40 7, .wire 45 0),
    (.wire 40 11, .wire 45 1),
    (.wire 40 15, .wire 45 2),
    (.wire 40 19, .wire 45 3),
    (.wire 40 23, .wire 45 4),
    (.wire 40 27, .wire 45 5),
    (.wire 40 31, .wire 45 6),
    (.wire 40 35, .wire 45 7),
    (.wire 44 20, .wire 45 8),
    (.wire 44 21, .wire 45 9),
    (.wire 44 22, .wire 45 10),
    (.wire 44 23, .wire 45 11),
    (.wire 45 12, .wire 40 36),
    (.virt 386, .wire 40 37),
    (.virt 386, .wire 40 38),
    (.wire 40 39, .wire 46 0),
    (.wire 45 13, .wire 46 1),
    (.wire 45 14, .wire 46 2),
    (.wire 45 15, .wire 46 3),
    (.wire 45 16, .wire 46 4),
    (.wire 45 17, .wire 46 5),
    (.wire 45 18, .wire 46 6),
    (.wire 45 19, .wire 46 7),
    (.wire 45 20, .wire 46 8),
    (.wire 45 21, .wire 46 9),
    (.wire 45 22, .wire 46 10),
    (.wire 45 23, .wire 46 11),
    (.virt 18, .wire 43 28),
    (.wire 37 27, .wire 43 29),
    (.wire 37 27, .wire 43 30)
  ]

/-- `leafCircuit.copies`, items `1376..1408`. -/
noncomputable def leafCircuit.copies43 : List (Target × Target) := [
    (.virt 18, .wire 43 32),
    (.wire 46 12, .wire 43 33),
    (.wire 43 31, .wire 43 34),
    (.virt 18, .wire 43 36),
    (.wire 37 35, .wire 43 37),
    (.wire 37 35, .wire 43 38),
    (.virt 18, .wire 43 40),
    (.wire 46 13, .wire 43 41),
    (.wire 43 39, .wire 43 42),
    (.virt 18, .wire 43 44),
    (.wire 37 43, .wire 43 45),
    (.wire 37 43, .wire 43 46),
    (.virt 18, .wire 43 48),
    (.wire 46 14, .wire 43 49),
    (.wire 43 47, .wire 43 50),
    (.virt 18, .wire 43 52),
    (.wire 37 51, .wire 43 53),
    (.wire 37 51, .wire 43 54),
    (.virt 18, .wire 43 56),
    (.wire 46 15, .wire 43 57),
    (.wire 43 55, .wire 43 58),
    (.virt 297, .wire 47 0),
    (.virt 125, .wire 47 1),
    (.virt 125, .wire 47 2),
    (.virt 297, .wire 47 4),
    (.virt 129, .wire 47 5),
    (.wire 47 3, .wire 47 6),
    (.virt 297, .wire 47 8),
    (.virt 133, .wire 47 9),
    (.virt 133, .wire 47 10),
    (.virt 297, .wire 47 12),
    (.virt 137, .wire 47 13)
  ]

/-- `leafCircuit.copies`, items `1408..1440`. -/
noncomputable def leafCircuit.copies44 : List (Target × Target) := [
    (.wire 47 11, .wire 47 14),
    (.virt 298, .wire 47 16),
    (.wire 47 7, .wire 47 17),
    (.wire 47 7, .wire 47 18),
    (.virt 298, .wire 47 20),
    (.wire 47 15, .wire 47 21),
    (.wire 47 19, .wire 47 22),
    (.wire 47 23, .wire 43 35),
    (.virt 297, .wire 47 24),
    (.virt 126, .wire 47 25),
    (.virt 126, .wire 47 26),
    (.virt 297, .wire 47 28),
    (.virt 130, .wire 47 29),
    (.wire 47 27, .wire 47 30),
    (.virt 297, .wire 47 32),
    (.virt 134, .wire 47 33),
    (.virt 134, .wire 47 34),
    (.virt 297, .wire 47 36),
    (.virt 138, .wire 47 37),
    (.wire 47 35, .wire 47 38),
    (.virt 298, .wire 47 40),
    (.wire 47 31, .wire 47 41),
    (.wire 47 31, .wire 47 42),
    (.virt 298, .wire 47 44),
    (.wire 47 39, .wire 47 45),
    (.wire 47 43, .wire 47 46),
    (.wire 47 47, .wire 43 43),
    (.virt 297, .wire 47 48),
    (.virt 127, .wire 47 49),
    (.virt 127, .wire 47 50),
    (.virt 297, .wire 47 52),
    (.virt 131, .wire 47 53)
  ]

/-- `leafCircuit.copies`, items `1440..1472`. -/
noncomputable def leafCircuit.copies45 : List (Target × Target) := [
    (.wire 47 51, .wire 47 54),
    (.virt 297, .wire 47 56),
    (.virt 135, .wire 47 57),
    (.virt 135, .wire 47 58),
    (.virt 297, .wire 48 0),
    (.virt 139, .wire 48 1),
    (.wire 47 59, .wire 48 2),
    (.virt 298, .wire 48 4),
    (.wire 47 55, .wire 48 5),
    (.wire 47 55, .wire 48 6),
    (.virt 298, .wire 48 8),
    (.wire 48 3, .wire 48 9),
    (.wire 48 7, .wire 48 10),
    (.wire 48 11, .wire 43 51),
    (.virt 297, .wire 48 12),
    (.virt 128, .wire 48 13),
    (.virt 128, .wire 48 14),
    (.virt 297, .wire 48 16),
    (.virt 132, .wire 48 17),
    (.wire 48 15, .wire 48 18),
    (.virt 297, .wire 48 20),
    (.virt 136, .wire 48 21),
    (.virt 136, .wire 48 22),
    (.virt 297, .wire 48 24),
    (.virt 140, .wire 48 25),
    (.wire 48 23, .wire 48 26),
    (.virt 298, .wire 48 28),
    (.wire 48 19, .wire 48 29),
    (.wire 48 19, .wire 48 30),
    (.virt 298, .wire 48 32),
    (.wire 48 27, .wire 48 33),
    (.wire 48 31, .wire 48 34)
  ]

/-- `leafCircuit.copies`, items `1472..1504`. -/
noncomputable def leafCircuit.copies46 : List (Target × Target) := [
    (.wire 48 35, .wire 43 59),
    (.virt 125, .wire 49 0),
    (.virt 126, .wire 49 1),
    (.virt 127, .wire 49 2),
    (.virt 128, .wire 49 3),
    (.virt 129, .wire 49 4),
    (.virt 130, .wire 49 5),
    (.virt 131, .wire 49 6),
    (.virt 132, .wire 49 7),
    (.virt 13, .wire 49 8),
    (.virt 13, .wire 49 9),
    (.virt 13, .wire 49 10),
    (.virt 13, .wire 49 11),
    (.wire 49 12, .wire 40 40),
    (.virt 386, .wire 40 41),
    (.virt 133, .wire 40 42),
    (.wire 49 13, .wire 40 44),
    (.virt 386, .wire 40 45),
    (.virt 134, .wire 40 46),
    (.wire 49 14, .wire 40 48),
    (.virt 386, .wire 40 49),
    (.virt 135, .wire 40 50),
    (.wire 49 15, .wire 40 52),
    (.virt 386, .wire 40 53),
    (.virt 136, .wire 40 54),
    (.wire 49 16, .wire 40 56),
    (.virt 386, .wire 40 57),
    (.virt 137, .wire 40 58),
    (.wire 49 17, .wire 50 0),
    (.virt 386, .wire 50 1),
    (.virt 138, .wire 50 2),
    (.wire 49 18, .wire 50 4)
  ]

/-- `leafCircuit.copies`, items `1504..1536`. -/
noncomputable def leafCircuit.copies47 : List (Target × Target) := [
    (.virt 386, .wire 50 5),
    (.virt 139, .wire 50 6),
    (.wire 49 19, .wire 50 8),
    (.virt 386, .wire 50 9),
    (.virt 140, .wire 50 10),
    (.wire 40 43, .wire 51 0),
    (.wire 40 47, .wire 51 1),
    (.wire 40 51, .wire 51 2),
    (.wire 40 55, .wire 51 3),
    (.wire 40 59, .wire 51 4),
    (.wire 50 3, .wire 51 5),
    (.wire 50 7, .wire 51 6),
    (.wire 50 11, .wire 51 7),
    (.wire 49 20, .wire 51 8),
    (.wire 49 21, .wire 51 9),
    (.wire 49 22, .wire 51 10),
    (.wire 49 23, .wire 51 11),
    (.wire 51 12, .wire 50 12),
    (.virt 386, .wire 50 13),
    (.virt 386, .wire 50 14),
    (.wire 50 15, .wire 52 0),
    (.wire 51 13, .wire 52 1),
    (.wire 51 14, .wire 52 2),
    (.wire 51 15, .wire 52 3),
    (.wire 51 16, .wire 52 4),
    (.wire 51 17, .wire 52 5),
    (.wire 51 18, .wire 52 6),
    (.wire 51 19, .wire 52 7),
    (.wire 51 20, .wire 52 8),
    (.wire 51 21, .wire 52 9),
    (.wire 51 22, .wire 52 10),
    (.wire 51 23, .wire 52 11)
  ]

/-- `leafCircuit.copies`, items `1536..1568`. -/
noncomputable def leafCircuit.copies48 : List (Target × Target) := [
    (.virt 19, .wire 48 36),
    (.wire 43 35, .wire 48 37),
    (.wire 43 35, .wire 48 38),
    (.virt 19, .wire 48 40),
    (.wire 52 12, .wire 48 41),
    (.wire 48 39, .wire 48 42),
    (.virt 19, .wire 48 44),
    (.wire 43 43, .wire 48 45),
    (.wire 43 43, .wire 48 46),
    (.virt 19, .wire 48 48),
    (.wire 52 13, .wire 48 49),
    (.wire 48 47, .wire 48 50),
    (.virt 19, .wire 48 52),
    (.wire 43 51, .wire 48 53),
    (.wire 43 51, .wire 48 54),
    (.virt 19, .wire 48 56),
    (.wire 52 14, .wire 48 57),
    (.wire 48 55, .wire 48 58),
    (.virt 19, .wire 53 0),
    (.wire 43 59, .wire 53 1),
    (.wire 43 59, .wire 53 2),
    (.virt 19, .wire 53 4),
    (.wire 52 15, .wire 53 5),
    (.wire 53 3, .wire 53 6),
    (.virt 299, .wire 53 8),
    (.virt 141, .wire 53 9),
    (.virt 141, .wire 53 10),
    (.virt 299, .wire 53 12),
    (.virt 145, .wire 53 13),
    (.wire 53 11, .wire 53 14),
    (.virt 299, .wire 53 16),
    (.virt 149, .wire 53 17)
  ]

/-- `leafCircuit.copies`, items `1568..1600`. -/
noncomputable def leafCircuit.copies49 : List (Target × Target) := [
    (.virt 149, .wire 53 18),
    (.virt 299, .wire 53 20),
    (.virt 153, .wire 53 21),
    (.wire 53 19, .wire 53 22),
    (.virt 300, .wire 53 24),
    (.wire 53 15, .wire 53 25),
    (.wire 53 15, .wire 53 26),
    (.virt 300, .wire 53 28),
    (.wire 53 23, .wire 53 29),
    (.wire 53 27, .wire 53 30),
    (.wire 53 31, .wire 48 43),
    (.virt 299, .wire 53 32),
    (.virt 142, .wire 53 33),
    (.virt 142, .wire 53 34),
    (.virt 299, .wire 53 36),
    (.virt 146, .wire 53 37),
    (.wire 53 35, .wire 53 38),
    (.virt 299, .wire 53 40),
    (.virt 150, .wire 53 41),
    (.virt 150, .wire 53 42),
    (.virt 299, .wire 53 44),
    (.virt 154, .wire 53 45),
    (.wire 53 43, .wire 53 46),
    (.virt 300, .wire 53 48),
    (.wire 53 39, .wire 53 49),
    (.wire 53 39, .wire 53 50),
    (.virt 300, .wire 53 52),
    (.wire 53 47, .wire 53 53),
    (.wire 53 51, .wire 53 54),
    (.wire 53 55, .wire 48 51),
    (.virt 299, .wire 53 56),
    (.virt 143, .wire 53 57)
  ]

/-- `leafCircuit.copies`, items `1600..1632`. -/
noncomputable def leafCircuit.copies50 : List (Target × Target) := [
    (.virt 143, .wire 53 58),
    (.virt 299, .wire 54 0),
    (.virt 147, .wire 54 1),
    (.wire 53 59, .wire 54 2),
    (.virt 299, .wire 54 4),
    (.virt 151, .wire 54 5),
    (.virt 151, .wire 54 6),
    (.virt 299, .wire 54 8),
    (.virt 155, .wire 54 9),
    (.wire 54 7, .wire 54 10),
    (.virt 300, .wire 54 12),
    (.wire 54 3, .wire 54 13),
    (.wire 54 3, .wire 54 14),
    (.virt 300, .wire 54 16),
    (.wire 54 11, .wire 54 17),
    (.wire 54 15, .wire 54 18),
    (.wire 54 19, .wire 48 59),
    (.virt 299, .wire 54 20),
    (.virt 144, .wire 54 21),
    (.virt 144, .wire 54 22),
    (.virt 299, .wire 54 24),
    (.virt 148, .wire 54 25),
    (.wire 54 23, .wire 54 26),
    (.virt 299, .wire 54 28),
    (.virt 152, .wire 54 29),
    (.virt 152, .wire 54 30),
    (.virt 299, .wire 54 32),
    (.virt 156, .wire 54 33),
    (.wire 54 31, .wire 54 34),
    (.virt 300, .wire 54 36),
    (.wire 54 27, .wire 54 37),
    (.wire 54 27, .wire 54 38)
  ]

/-- `leafCircuit.copies`, items `1632..1664`. -/
noncomputable def leafCircuit.copies51 : List (Target × Target) := [
    (.virt 300, .wire 54 40),
    (.wire 54 35, .wire 54 41),
    (.wire 54 39, .wire 54 42),
    (.wire 54 43, .wire 53 7),
    (.virt 141, .wire 55 0),
    (.virt 142, .wire 55 1),
    (.virt 143, .wire 55 2),
    (.virt 144, .wire 55 3),
    (.virt 145, .wire 55 4),
    (.virt 146, .wire 55 5),
    (.virt 147, .wire 55 6),
    (.virt 148, .wire 55 7),
    (.virt 13, .wire 55 8),
    (.virt 13, .wire 55 9),
    (.virt 13, .wire 55 10),
    (.virt 13, .wire 55 11),
    (.wire 55 12, .wire 50 16),
    (.virt 386, .wire 50 17),
    (.virt 149, .wire 50 18),
    (.wire 55 13, .wire 50 20),
    (.virt 386, .wire 50 21),
    (.virt 150, .wire 50 22),
    (.wire 55 14, .wire 50 24),
    (.virt 386, .wire 50 25),
    (.virt 151, .wire 50 26),
    (.wire 55 15, .wire 50 28),
    (.virt 386, .wire 50 29),
    (.virt 152, .wire 50 30),
    (.wire 55 16, .wire 50 32),
    (.virt 386, .wire 50 33),
    (.virt 153, .wire 50 34),
    (.wire 55 17, .wire 50 36)
  ]

/-- `leafCircuit.copies`, items `1664..1696`. -/
noncomputable def leafCircuit.copies52 : List (Target × Target) := [
    (.virt 386, .wire 50 37),
    (.virt 154, .wire 50 38),
    (.wire 55 18, .wire 50 40),
    (.virt 386, .wire 50 41),
    (.virt 155, .wire 50 42),
    (.wire 55 19, .wire 50 44),
    (.virt 386, .wire 50 45),
    (.virt 156, .wire 50 46),
    (.wire 50 19, .wire 56 0),
    (.wire 50 23, .wire 56 1),
    (.wire 50 27, .wire 56 2),
    (.wire 50 31, .wire 56 3),
    (.wire 50 35, .wire 56 4),
    (.wire 50 39, .wire 56 5),
    (.wire 50 43, .wire 56 6),
    (.wire 50 47, .wire 56 7),
    (.wire 55 20, .wire 56 8),
    (.wire 55 21, .wire 56 9),
    (.wire 55 22, .wire 56 10),
    (.wire 55 23, .wire 56 11),
    (.wire 56 12, .wire 50 48),
    (.virt 386, .wire 50 49),
    (.virt 386, .wire 50 50),
    (.wire 50 51, .wire 57 0),
    (.wire 56 13, .wire 57 1),
    (.wire 56 14, .wire 57 2),
    (.wire 56 15, .wire 57 3),
    (.wire 56 16, .wire 57 4),
    (.wire 56 17, .wire 57 5),
    (.wire 56 18, .wire 57 6),
    (.wire 56 19, .wire 57 7),
    (.wire 56 20, .wire 57 8)
  ]

/-- `leafCircuit.copies`, items `1696..1728`. -/
noncomputable def leafCircuit.copies53 : List (Target × Target) := [
    (.wire 56 21, .wire 57 9),
    (.wire 56 22, .wire 57 10),
    (.wire 56 23, .wire 57 11),
    (.virt 20, .wire 54 44),
    (.wire 48 43, .wire 54 45),
    (.wire 48 43, .wire 54 46),
    (.virt 20, .wire 54 48),
    (.wire 57 12, .wire 54 49),
    (.wire 54 47, .wire 54 50),
    (.virt 20, .wire 54 52),
    (.wire 48 51, .wire 54 53),
    (.wire 48 51, .wire 54 54),
    (.virt 20, .wire 54 56),
    (.wire 57 13, .wire 54 57),
    (.wire 54 55, .wire 54 58),
    (.virt 20, .wire 58 0),
    (.wire 48 59, .wire 58 1),
    (.wire 48 59, .wire 58 2),
    (.virt 20, .wire 58 4),
    (.wire 57 14, .wire 58 5),
    (.wire 58 3, .wire 58 6),
    (.virt 20, .wire 58 8),
    (.wire 53 7, .wire 58 9),
    (.wire 53 7, .wire 58 10),
    (.virt 20, .wire 58 12),
    (.wire 57 15, .wire 58 13),
    (.wire 58 11, .wire 58 14),
    (.virt 301, .wire 58 16),
    (.virt 157, .wire 58 17),
    (.virt 157, .wire 58 18),
    (.virt 301, .wire 58 20),
    (.virt 161, .wire 58 21)
  ]

/-- `leafCircuit.copies`, items `1728..1760`. -/
noncomputable def leafCircuit.copies54 : List (Target × Target) := [
    (.wire 58 19, .wire 58 22),
    (.virt 301, .wire 58 24),
    (.virt 165, .wire 58 25),
    (.virt 165, .wire 58 26),
    (.virt 301, .wire 58 28),
    (.virt 169, .wire 58 29),
    (.wire 58 27, .wire 58 30),
    (.virt 302, .wire 58 32),
    (.wire 58 23, .wire 58 33),
    (.wire 58 23, .wire 58 34),
    (.virt 302, .wire 58 36),
    (.wire 58 31, .wire 58 37),
    (.wire 58 35, .wire 58 38),
    (.wire 58 39, .wire 54 51),
    (.virt 301, .wire 58 40),
    (.virt 158, .wire 58 41),
    (.virt 158, .wire 58 42),
    (.virt 301, .wire 58 44),
    (.virt 162, .wire 58 45),
    (.wire 58 43, .wire 58 46),
    (.virt 301, .wire 58 48),
    (.virt 166, .wire 58 49),
    (.virt 166, .wire 58 50),
    (.virt 301, .wire 58 52),
    (.virt 170, .wire 58 53),
    (.wire 58 51, .wire 58 54),
    (.virt 302, .wire 58 56),
    (.wire 58 47, .wire 58 57),
    (.wire 58 47, .wire 58 58),
    (.virt 302, .wire 59 0),
    (.wire 58 55, .wire 59 1),
    (.wire 58 59, .wire 59 2)
  ]

/-- `leafCircuit.copies`, items `1760..1792`. -/
noncomputable def leafCircuit.copies55 : List (Target × Target) := [
    (.wire 59 3, .wire 54 59),
    (.virt 301, .wire 59 4),
    (.virt 159, .wire 59 5),
    (.virt 159, .wire 59 6),
    (.virt 301, .wire 59 8),
    (.virt 163, .wire 59 9),
    (.wire 59 7, .wire 59 10),
    (.virt 301, .wire 59 12),
    (.virt 167, .wire 59 13),
    (.virt 167, .wire 59 14),
    (.virt 301, .wire 59 16),
    (.virt 171, .wire 59 17),
    (.wire 59 15, .wire 59 18),
    (.virt 302, .wire 59 20),
    (.wire 59 11, .wire 59 21),
    (.wire 59 11, .wire 59 22),
    (.virt 302, .wire 59 24),
    (.wire 59 19, .wire 59 25),
    (.wire 59 23, .wire 59 26),
    (.wire 59 27, .wire 58 7),
    (.virt 301, .wire 59 28),
    (.virt 160, .wire 59 29),
    (.virt 160, .wire 59 30),
    (.virt 301, .wire 59 32),
    (.virt 164, .wire 59 33),
    (.wire 59 31, .wire 59 34),
    (.virt 301, .wire 59 36),
    (.virt 168, .wire 59 37),
    (.virt 168, .wire 59 38),
    (.virt 301, .wire 59 40),
    (.virt 172, .wire 59 41),
    (.wire 59 39, .wire 59 42)
  ]

/-- `leafCircuit.copies`, items `1792..1824`. -/
noncomputable def leafCircuit.copies56 : List (Target × Target) := [
    (.virt 302, .wire 59 44),
    (.wire 59 35, .wire 59 45),
    (.wire 59 35, .wire 59 46),
    (.virt 302, .wire 59 48),
    (.wire 59 43, .wire 59 49),
    (.wire 59 47, .wire 59 50),
    (.wire 59 51, .wire 58 15),
    (.virt 157, .wire 60 0),
    (.virt 158, .wire 60 1),
    (.virt 159, .wire 60 2),
    (.virt 160, .wire 60 3),
    (.virt 161, .wire 60 4),
    (.virt 162, .wire 60 5),
    (.virt 163, .wire 60 6),
    (.virt 164, .wire 60 7),
    (.virt 13, .wire 60 8),
    (.virt 13, .wire 60 9),
    (.virt 13, .wire 60 10),
    (.virt 13, .wire 60 11),
    (.wire 60 12, .wire 50 52),
    (.virt 386, .wire 50 53),
    (.virt 165, .wire 50 54),
    (.wire 60 13, .wire 50 56),
    (.virt 386, .wire 50 57),
    (.virt 166, .wire 50 58),
    (.wire 60 14, .wire 61 0),
    (.virt 386, .wire 61 1),
    (.virt 167, .wire 61 2),
    (.wire 60 15, .wire 61 4),
    (.virt 386, .wire 61 5),
    (.virt 168, .wire 61 6),
    (.wire 60 16, .wire 61 8)
  ]

/-- `leafCircuit.copies`, items `1824..1856`. -/
noncomputable def leafCircuit.copies57 : List (Target × Target) := [
    (.virt 386, .wire 61 9),
    (.virt 169, .wire 61 10),
    (.wire 60 17, .wire 61 12),
    (.virt 386, .wire 61 13),
    (.virt 170, .wire 61 14),
    (.wire 60 18, .wire 61 16),
    (.virt 386, .wire 61 17),
    (.virt 171, .wire 61 18),
    (.wire 60 19, .wire 61 20),
    (.virt 386, .wire 61 21),
    (.virt 172, .wire 61 22),
    (.wire 50 55, .wire 62 0),
    (.wire 50 59, .wire 62 1),
    (.wire 61 3, .wire 62 2),
    (.wire 61 7, .wire 62 3),
    (.wire 61 11, .wire 62 4),
    (.wire 61 15, .wire 62 5),
    (.wire 61 19, .wire 62 6),
    (.wire 61 23, .wire 62 7),
    (.wire 60 20, .wire 62 8),
    (.wire 60 21, .wire 62 9),
    (.wire 60 22, .wire 62 10),
    (.wire 60 23, .wire 62 11),
    (.wire 62 12, .wire 61 24),
    (.virt 386, .wire 61 25),
    (.virt 386, .wire 61 26),
    (.wire 61 27, .wire 63 0),
    (.wire 62 13, .wire 63 1),
    (.wire 62 14, .wire 63 2),
    (.wire 62 15, .wire 63 3),
    (.wire 62 16, .wire 63 4),
    (.wire 62 17, .wire 63 5)
  ]

/-- `leafCircuit.copies`, items `1856..1888`. -/
noncomputable def leafCircuit.copies58 : List (Target × Target) := [
    (.wire 62 18, .wire 63 6),
    (.wire 62 19, .wire 63 7),
    (.wire 62 20, .wire 63 8),
    (.wire 62 21, .wire 63 9),
    (.wire 62 22, .wire 63 10),
    (.wire 62 23, .wire 63 11),
    (.virt 21, .wire 59 52),
    (.wire 54 51, .wire 59 53),
    (.wire 54 51, .wire 59 54),
    (.virt 21, .wire 59 56),
    (.wire 63 12, .wire 59 57),
    (.wire 59 55, .wire 59 58),
    (.virt 21, .wire 64 0),
    (.wire 54 59, .wire 64 1),
    (.wire 54 59, .wire 64 2),
    (.virt 21, .wire 64 4),
    (.wire 63 13, .wire 64 5),
    (.wire 64 3, .wire 64 6),
    (.virt 21, .wire 64 8),
    (.wire 58 7, .wire 64 9),
    (.wire 58 7, .wire 64 10),
    (.virt 21, .wire 64 12),
    (.wire 63 14, .wire 64 13),
    (.wire 64 11, .wire 64 14),
    (.virt 21, .wire 64 16),
    (.wire 58 15, .wire 64 17),
    (.wire 58 15, .wire 64 18),
    (.virt 21, .wire 64 20),
    (.wire 63 15, .wire 64 21),
    (.wire 64 19, .wire 64 22),
    (.virt 303, .wire 64 24),
    (.virt 173, .wire 64 25)
  ]

/-- `leafCircuit.copies`, items `1888..1920`. -/
noncomputable def leafCircuit.copies59 : List (Target × Target) := [
    (.virt 173, .wire 64 26),
    (.virt 303, .wire 64 28),
    (.virt 177, .wire 64 29),
    (.wire 64 27, .wire 64 30),
    (.virt 303, .wire 64 32),
    (.virt 181, .wire 64 33),
    (.virt 181, .wire 64 34),
    (.virt 303, .wire 64 36),
    (.virt 185, .wire 64 37),
    (.wire 64 35, .wire 64 38),
    (.virt 304, .wire 64 40),
    (.wire 64 31, .wire 64 41),
    (.wire 64 31, .wire 64 42),
    (.virt 304, .wire 64 44),
    (.wire 64 39, .wire 64 45),
    (.wire 64 43, .wire 64 46),
    (.wire 64 47, .wire 59 59),
    (.virt 303, .wire 64 48),
    (.virt 174, .wire 64 49),
    (.virt 174, .wire 64 50),
    (.virt 303, .wire 64 52),
    (.virt 178, .wire 64 53),
    (.wire 64 51, .wire 64 54),
    (.virt 303, .wire 64 56),
    (.virt 182, .wire 64 57),
    (.virt 182, .wire 64 58),
    (.virt 303, .wire 65 0),
    (.virt 186, .wire 65 1),
    (.wire 64 59, .wire 65 2),
    (.virt 304, .wire 65 4),
    (.wire 64 55, .wire 65 5),
    (.wire 64 55, .wire 65 6)
  ]

/-- `leafCircuit.copies`, items `1920..1952`. -/
noncomputable def leafCircuit.copies60 : List (Target × Target) := [
    (.virt 304, .wire 65 8),
    (.wire 65 3, .wire 65 9),
    (.wire 65 7, .wire 65 10),
    (.wire 65 11, .wire 64 7),
    (.virt 303, .wire 65 12),
    (.virt 175, .wire 65 13),
    (.virt 175, .wire 65 14),
    (.virt 303, .wire 65 16),
    (.virt 179, .wire 65 17),
    (.wire 65 15, .wire 65 18),
    (.virt 303, .wire 65 20),
    (.virt 183, .wire 65 21),
    (.virt 183, .wire 65 22),
    (.virt 303, .wire 65 24),
    (.virt 187, .wire 65 25),
    (.wire 65 23, .wire 65 26),
    (.virt 304, .wire 65 28),
    (.wire 65 19, .wire 65 29),
    (.wire 65 19, .wire 65 30),
    (.virt 304, .wire 65 32),
    (.wire 65 27, .wire 65 33),
    (.wire 65 31, .wire 65 34),
    (.wire 65 35, .wire 64 15),
    (.virt 303, .wire 65 36),
    (.virt 176, .wire 65 37),
    (.virt 176, .wire 65 38),
    (.virt 303, .wire 65 40),
    (.virt 180, .wire 65 41),
    (.wire 65 39, .wire 65 42),
    (.virt 303, .wire 65 44),
    (.virt 184, .wire 65 45),
    (.virt 184, .wire 65 46)
  ]

/-- `leafCircuit.copies`, items `1952..1984`. -/
noncomputable def leafCircuit.copies61 : List (Target × Target) := [
    (.virt 303, .wire 65 48),
    (.virt 188, .wire 65 49),
    (.wire 65 47, .wire 65 50),
    (.virt 304, .wire 65 52),
    (.wire 65 43, .wire 65 53),
    (.wire 65 43, .wire 65 54),
    (.virt 304, .wire 65 56),
    (.wire 65 51, .wire 65 57),
    (.wire 65 55, .wire 65 58),
    (.wire 65 59, .wire 64 23),
    (.virt 173, .wire 66 0),
    (.virt 174, .wire 66 1),
    (.virt 175, .wire 66 2),
    (.virt 176, .wire 66 3),
    (.virt 177, .wire 66 4),
    (.virt 178, .wire 66 5),
    (.virt 179, .wire 66 6),
    (.virt 180, .wire 66 7),
    (.virt 13, .wire 66 8),
    (.virt 13, .wire 66 9),
    (.virt 13, .wire 66 10),
    (.virt 13, .wire 66 11),
    (.wire 66 12, .wire 61 28),
    (.virt 386, .wire 61 29),
    (.virt 181, .wire 61 30),
    (.wire 66 13, .wire 61 32),
    (.virt 386, .wire 61 33),
    (.virt 182, .wire 61 34),
    (.wire 66 14, .wire 61 36),
    (.virt 386, .wire 61 37),
    (.virt 183, .wire 61 38),
    (.wire 66 15, .wire 61 40)
  ]

/-- `leafCircuit.copies`, items `1984..2016`. -/
noncomputable def leafCircuit.copies62 : List (Target × Target) := [
    (.virt 386, .wire 61 41),
    (.virt 184, .wire 61 42),
    (.wire 66 16, .wire 61 44),
    (.virt 386, .wire 61 45),
    (.virt 185, .wire 61 46),
    (.wire 66 17, .wire 61 48),
    (.virt 386, .wire 61 49),
    (.virt 186, .wire 61 50),
    (.wire 66 18, .wire 61 52),
    (.virt 386, .wire 61 53),
    (.virt 187, .wire 61 54),
    (.wire 66 19, .wire 61 56),
    (.virt 386, .wire 61 57),
    (.virt 188, .wire 61 58),
    (.wire 61 31, .wire 67 0),
    (.wire 61 35, .wire 67 1),
    (.wire 61 39, .wire 67 2),
    (.wire 61 43, .wire 67 3),
    (.wire 61 47, .wire 67 4),
    (.wire 61 51, .wire 67 5),
    (.wire 61 55, .wire 67 6),
    (.wire 61 59, .wire 67 7),
    (.wire 66 20, .wire 67 8),
    (.wire 66 21, .wire 67 9),
    (.wire 66 22, .wire 67 10),
    (.wire 66 23, .wire 67 11),
    (.wire 67 12, .wire 68 0),
    (.virt 386, .wire 68 1),
    (.virt 386, .wire 68 2),
    (.wire 68 3, .wire 69 0),
    (.wire 67 13, .wire 69 1),
    (.wire 67 14, .wire 69 2)
  ]

/-- `leafCircuit.copies`, items `2016..2048`. -/
noncomputable def leafCircuit.copies63 : List (Target × Target) := [
    (.wire 67 15, .wire 69 3),
    (.wire 67 16, .wire 69 4),
    (.wire 67 17, .wire 69 5),
    (.wire 67 18, .wire 69 6),
    (.wire 67 19, .wire 69 7),
    (.wire 67 20, .wire 69 8),
    (.wire 67 21, .wire 69 9),
    (.wire 67 22, .wire 69 10),
    (.wire 67 23, .wire 69 11),
    (.virt 22, .wire 70 0),
    (.wire 59 59, .wire 70 1),
    (.wire 59 59, .wire 70 2),
    (.virt 22, .wire 70 4),
    (.wire 69 12, .wire 70 5),
    (.wire 70 3, .wire 70 6),
    (.virt 22, .wire 70 8),
    (.wire 64 7, .wire 70 9),
    (.wire 64 7, .wire 70 10),
    (.virt 22, .wire 70 12),
    (.wire 69 13, .wire 70 13),
    (.wire 70 11, .wire 70 14),
    (.virt 22, .wire 70 16),
    (.wire 64 15, .wire 70 17),
    (.wire 64 15, .wire 70 18),
    (.virt 22, .wire 70 20),
    (.wire 69 14, .wire 70 21),
    (.wire 70 19, .wire 70 22),
    (.virt 22, .wire 70 24),
    (.wire 64 23, .wire 70 25),
    (.wire 64 23, .wire 70 26),
    (.virt 22, .wire 70 28),
    (.wire 69 15, .wire 70 29)
  ]

/-- `leafCircuit.copies`, items `2048..2080`. -/
noncomputable def leafCircuit.copies64 : List (Target × Target) := [
    (.wire 70 27, .wire 70 30),
    (.virt 305, .wire 70 32),
    (.virt 189, .wire 70 33),
    (.virt 189, .wire 70 34),
    (.virt 305, .wire 70 36),
    (.virt 193, .wire 70 37),
    (.wire 70 35, .wire 70 38),
    (.virt 305, .wire 70 40),
    (.virt 197, .wire 70 41),
    (.virt 197, .wire 70 42),
    (.virt 305, .wire 70 44),
    (.virt 201, .wire 70 45),
    (.wire 70 43, .wire 70 46),
    (.virt 306, .wire 70 48),
    (.wire 70 39, .wire 70 49),
    (.wire 70 39, .wire 70 50),
    (.virt 306, .wire 70 52),
    (.wire 70 47, .wire 70 53),
    (.wire 70 51, .wire 70 54),
    (.wire 70 55, .wire 70 7),
    (.virt 305, .wire 70 56),
    (.virt 190, .wire 70 57),
    (.virt 190, .wire 70 58),
    (.virt 305, .wire 71 0),
    (.virt 194, .wire 71 1),
    (.wire 70 59, .wire 71 2),
    (.virt 305, .wire 71 4),
    (.virt 198, .wire 71 5),
    (.virt 198, .wire 71 6),
    (.virt 305, .wire 71 8),
    (.virt 202, .wire 71 9),
    (.wire 71 7, .wire 71 10)
  ]

/-- `leafCircuit.copies`, items `2080..2112`. -/
noncomputable def leafCircuit.copies65 : List (Target × Target) := [
    (.virt 306, .wire 71 12),
    (.wire 71 3, .wire 71 13),
    (.wire 71 3, .wire 71 14),
    (.virt 306, .wire 71 16),
    (.wire 71 11, .wire 71 17),
    (.wire 71 15, .wire 71 18),
    (.wire 71 19, .wire 70 15),
    (.virt 305, .wire 71 20),
    (.virt 191, .wire 71 21),
    (.virt 191, .wire 71 22),
    (.virt 305, .wire 71 24),
    (.virt 195, .wire 71 25),
    (.wire 71 23, .wire 71 26),
    (.virt 305, .wire 71 28),
    (.virt 199, .wire 71 29),
    (.virt 199, .wire 71 30),
    (.virt 305, .wire 71 32),
    (.virt 203, .wire 71 33),
    (.wire 71 31, .wire 71 34),
    (.virt 306, .wire 71 36),
    (.wire 71 27, .wire 71 37),
    (.wire 71 27, .wire 71 38),
    (.virt 306, .wire 71 40),
    (.wire 71 35, .wire 71 41),
    (.wire 71 39, .wire 71 42),
    (.wire 71 43, .wire 70 23),
    (.virt 305, .wire 71 44),
    (.virt 192, .wire 71 45),
    (.virt 192, .wire 71 46),
    (.virt 305, .wire 71 48),
    (.virt 196, .wire 71 49),
    (.wire 71 47, .wire 71 50)
  ]

/-- `leafCircuit.copies`, items `2112..2144`. -/
noncomputable def leafCircuit.copies66 : List (Target × Target) := [
    (.virt 305, .wire 71 52),
    (.virt 200, .wire 71 53),
    (.virt 200, .wire 71 54),
    (.virt 305, .wire 71 56),
    (.virt 204, .wire 71 57),
    (.wire 71 55, .wire 71 58),
    (.virt 306, .wire 72 0),
    (.wire 71 51, .wire 72 1),
    (.wire 71 51, .wire 72 2),
    (.virt 306, .wire 72 4),
    (.wire 71 59, .wire 72 5),
    (.wire 72 3, .wire 72 6),
    (.wire 72 7, .wire 70 31),
    (.virt 189, .wire 73 0),
    (.virt 190, .wire 73 1),
    (.virt 191, .wire 73 2),
    (.virt 192, .wire 73 3),
    (.virt 193, .wire 73 4),
    (.virt 194, .wire 73 5),
    (.virt 195, .wire 73 6),
    (.virt 196, .wire 73 7),
    (.virt 13, .wire 73 8),
    (.virt 13, .wire 73 9),
    (.virt 13, .wire 73 10),
    (.virt 13, .wire 73 11),
    (.wire 73 12, .wire 68 4),
    (.virt 386, .wire 68 5),
    (.virt 197, .wire 68 6),
    (.wire 73 13, .wire 68 8),
    (.virt 386, .wire 68 9),
    (.virt 198, .wire 68 10),
    (.wire 73 14, .wire 68 12)
  ]

/-- `leafCircuit.copies`, items `2144..2176`. -/
noncomputable def leafCircuit.copies67 : List (Target × Target) := [
    (.virt 386, .wire 68 13),
    (.virt 199, .wire 68 14),
    (.wire 73 15, .wire 68 16),
    (.virt 386, .wire 68 17),
    (.virt 200, .wire 68 18),
    (.wire 73 16, .wire 68 20),
    (.virt 386, .wire 68 21),
    (.virt 201, .wire 68 22),
    (.wire 73 17, .wire 68 24),
    (.virt 386, .wire 68 25),
    (.virt 202, .wire 68 26),
    (.wire 73 18, .wire 68 28),
    (.virt 386, .wire 68 29),
    (.virt 203, .wire 68 30),
    (.wire 73 19, .wire 68 32),
    (.virt 386, .wire 68 33),
    (.virt 204, .wire 68 34),
    (.wire 68 7, .wire 74 0),
    (.wire 68 11, .wire 74 1),
    (.wire 68 15, .wire 74 2),
    (.wire 68 19, .wire 74 3),
    (.wire 68 23, .wire 74 4),
    (.wire 68 27, .wire 74 5),
    (.wire 68 31, .wire 74 6),
    (.wire 68 35, .wire 74 7),
    (.wire 73 20, .wire 74 8),
    (.wire 73 21, .wire 74 9),
    (.wire 73 22, .wire 74 10),
    (.wire 73 23, .wire 74 11),
    (.wire 74 12, .wire 68 36),
    (.virt 386, .wire 68 37),
    (.virt 386, .wire 68 38)
  ]

/-- `leafCircuit.copies`, items `2176..2208`. -/
noncomputable def leafCircuit.copies68 : List (Target × Target) := [
    (.wire 68 39, .wire 75 0),
    (.wire 74 13, .wire 75 1),
    (.wire 74 14, .wire 75 2),
    (.wire 74 15, .wire 75 3),
    (.wire 74 16, .wire 75 4),
    (.wire 74 17, .wire 75 5),
    (.wire 74 18, .wire 75 6),
    (.wire 74 19, .wire 75 7),
    (.wire 74 20, .wire 75 8),
    (.wire 74 21, .wire 75 9),
    (.wire 74 22, .wire 75 10),
    (.wire 74 23, .wire 75 11),
    (.virt 23, .wire 72 8),
    (.wire 70 7, .wire 72 9),
    (.wire 70 7, .wire 72 10),
    (.virt 23, .wire 72 12),
    (.wire 75 12, .wire 72 13),
    (.wire 72 11, .wire 72 14),
    (.virt 23, .wire 72 16),
    (.wire 70 15, .wire 72 17),
    (.wire 70 15, .wire 72 18),
    (.virt 23, .wire 72 20),
    (.wire 75 13, .wire 72 21),
    (.wire 72 19, .wire 72 22),
    (.virt 23, .wire 72 24),
    (.wire 70 23, .wire 72 25),
    (.wire 70 23, .wire 72 26),
    (.virt 23, .wire 72 28),
    (.wire 75 14, .wire 72 29),
    (.wire 72 27, .wire 72 30),
    (.virt 23, .wire 72 32),
    (.wire 70 31, .wire 72 33)
  ]

/-- `leafCircuit.copies`, items `2208..2240`. -/
noncomputable def leafCircuit.copies69 : List (Target × Target) := [
    (.wire 70 31, .wire 72 34),
    (.virt 23, .wire 72 36),
    (.wire 75 15, .wire 72 37),
    (.wire 72 35, .wire 72 38),
    (.virt 307, .wire 72 40),
    (.virt 205, .wire 72 41),
    (.virt 205, .wire 72 42),
    (.virt 307, .wire 72 44),
    (.virt 209, .wire 72 45),
    (.wire 72 43, .wire 72 46),
    (.virt 307, .wire 72 48),
    (.virt 213, .wire 72 49),
    (.virt 213, .wire 72 50),
    (.virt 307, .wire 72 52),
    (.virt 217, .wire 72 53),
    (.wire 72 51, .wire 72 54),
    (.virt 308, .wire 72 56),
    (.wire 72 47, .wire 72 57),
    (.wire 72 47, .wire 72 58),
    (.virt 308, .wire 76 0),
    (.wire 72 55, .wire 76 1),
    (.wire 72 59, .wire 76 2),
    (.wire 76 3, .wire 72 15),
    (.virt 307, .wire 76 4),
    (.virt 206, .wire 76 5),
    (.virt 206, .wire 76 6),
    (.virt 307, .wire 76 8),
    (.virt 210, .wire 76 9),
    (.wire 76 7, .wire 76 10),
    (.virt 307, .wire 76 12),
    (.virt 214, .wire 76 13),
    (.virt 214, .wire 76 14)
  ]

/-- `leafCircuit.copies`, items `2240..2272`. -/
noncomputable def leafCircuit.copies70 : List (Target × Target) := [
    (.virt 307, .wire 76 16),
    (.virt 218, .wire 76 17),
    (.wire 76 15, .wire 76 18),
    (.virt 308, .wire 76 20),
    (.wire 76 11, .wire 76 21),
    (.wire 76 11, .wire 76 22),
    (.virt 308, .wire 76 24),
    (.wire 76 19, .wire 76 25),
    (.wire 76 23, .wire 76 26),
    (.wire 76 27, .wire 72 23),
    (.virt 307, .wire 76 28),
    (.virt 207, .wire 76 29),
    (.virt 207, .wire 76 30),
    (.virt 307, .wire 76 32),
    (.virt 211, .wire 76 33),
    (.wire 76 31, .wire 76 34),
    (.virt 307, .wire 76 36),
    (.virt 215, .wire 76 37),
    (.virt 215, .wire 76 38),
    (.virt 307, .wire 76 40),
    (.virt 219, .wire 76 41),
    (.wire 76 39, .wire 76 42),
    (.virt 308, .wire 76 44),
    (.wire 76 35, .wire 76 45),
    (.wire 76 35, .wire 76 46),
    (.virt 308, .wire 76 48),
    (.wire 76 43, .wire 76 49),
    (.wire 76 47, .wire 76 50),
    (.wire 76 51, .wire 72 31),
    (.virt 307, .wire 76 52),
    (.virt 208, .wire 76 53),
    (.virt 208, .wire 76 54)
  ]

/-- `leafCircuit.copies`, items `2272..2304`. -/
noncomputable def leafCircuit.copies71 : List (Target × Target) := [
    (.virt 307, .wire 76 56),
    (.virt 212, .wire 76 57),
    (.wire 76 55, .wire 76 58),
    (.virt 307, .wire 77 0),
    (.virt 216, .wire 77 1),
    (.virt 216, .wire 77 2),
    (.virt 307, .wire 77 4),
    (.virt 220, .wire 77 5),
    (.wire 77 3, .wire 77 6),
    (.virt 308, .wire 77 8),
    (.wire 76 59, .wire 77 9),
    (.wire 76 59, .wire 77 10),
    (.virt 308, .wire 77 12),
    (.wire 77 7, .wire 77 13),
    (.wire 77 11, .wire 77 14),
    (.wire 77 15, .wire 72 39),
    (.virt 205, .wire 78 0),
    (.virt 206, .wire 78 1),
    (.virt 207, .wire 78 2),
    (.virt 208, .wire 78 3),
    (.virt 209, .wire 78 4),
    (.virt 210, .wire 78 5),
    (.virt 211, .wire 78 6),
    (.virt 212, .wire 78 7),
    (.virt 13, .wire 78 8),
    (.virt 13, .wire 78 9),
    (.virt 13, .wire 78 10),
    (.virt 13, .wire 78 11),
    (.wire 78 12, .wire 68 40),
    (.virt 386, .wire 68 41),
    (.virt 213, .wire 68 42),
    (.wire 78 13, .wire 68 44)
  ]

/-- `leafCircuit.copies`, items `2304..2336`. -/
noncomputable def leafCircuit.copies72 : List (Target × Target) := [
    (.virt 386, .wire 68 45),
    (.virt 214, .wire 68 46),
    (.wire 78 14, .wire 68 48),
    (.virt 386, .wire 68 49),
    (.virt 215, .wire 68 50),
    (.wire 78 15, .wire 68 52),
    (.virt 386, .wire 68 53),
    (.virt 216, .wire 68 54),
    (.wire 78 16, .wire 68 56),
    (.virt 386, .wire 68 57),
    (.virt 217, .wire 68 58),
    (.wire 78 17, .wire 79 0),
    (.virt 386, .wire 79 1),
    (.virt 218, .wire 79 2),
    (.wire 78 18, .wire 79 4),
    (.virt 386, .wire 79 5),
    (.virt 219, .wire 79 6),
    (.wire 78 19, .wire 79 8),
    (.virt 386, .wire 79 9),
    (.virt 220, .wire 79 10),
    (.wire 68 43, .wire 80 0),
    (.wire 68 47, .wire 80 1),
    (.wire 68 51, .wire 80 2),
    (.wire 68 55, .wire 80 3),
    (.wire 68 59, .wire 80 4),
    (.wire 79 3, .wire 80 5),
    (.wire 79 7, .wire 80 6),
    (.wire 79 11, .wire 80 7),
    (.wire 78 20, .wire 80 8),
    (.wire 78 21, .wire 80 9),
    (.wire 78 22, .wire 80 10),
    (.wire 78 23, .wire 80 11)
  ]

/-- `leafCircuit.copies`, items `2336..2368`. -/
noncomputable def leafCircuit.copies73 : List (Target × Target) := [
    (.wire 80 12, .wire 79 12),
    (.virt 386, .wire 79 13),
    (.virt 386, .wire 79 14),
    (.wire 79 15, .wire 81 0),
    (.wire 80 13, .wire 81 1),
    (.wire 80 14, .wire 81 2),
    (.wire 80 15, .wire 81 3),
    (.wire 80 16, .wire 81 4),
    (.wire 80 17, .wire 81 5),
    (.wire 80 18, .wire 81 6),
    (.wire 80 19, .wire 81 7),
    (.wire 80 20, .wire 81 8),
    (.wire 80 21, .wire 81 9),
    (.wire 80 22, .wire 81 10),
    (.wire 80 23, .wire 81 11),
    (.virt 24, .wire 77 16),
    (.wire 72 15, .wire 77 17),
    (.wire 72 15, .wire 77 18),
    (.virt 24, .wire 77 20),
    (.wire 81 12, .wire 77 21),
    (.wire 77 19, .wire 77 22),
    (.virt 24, .wire 77 24),
    (.wire 72 23, .wire 77 25),
    (.wire 72 23, .wire 77 26),
    (.virt 24, .wire 77 28),
    (.wire 81 13, .wire 77 29),
    (.wire 77 27, .wire 77 30),
    (.virt 24, .wire 77 32),
    (.wire 72 31, .wire 77 33),
    (.wire 72 31, .wire 77 34),
    (.virt 24, .wire 77 36),
    (.wire 81 14, .wire 77 37)
  ]

/-- `leafCircuit.copies`, items `2368..2400`. -/
noncomputable def leafCircuit.copies74 : List (Target × Target) := [
    (.wire 77 35, .wire 77 38),
    (.virt 24, .wire 77 40),
    (.wire 72 39, .wire 77 41),
    (.wire 72 39, .wire 77 42),
    (.virt 24, .wire 77 44),
    (.wire 81 15, .wire 77 45),
    (.wire 77 43, .wire 77 46),
    (.virt 309, .wire 77 48),
    (.virt 221, .wire 77 49),
    (.virt 221, .wire 77 50),
    (.virt 309, .wire 77 52),
    (.virt 225, .wire 77 53),
    (.wire 77 51, .wire 77 54),
    (.virt 309, .wire 77 56),
    (.virt 229, .wire 77 57),
    (.virt 229, .wire 77 58),
    (.virt 309, .wire 82 0),
    (.virt 233, .wire 82 1),
    (.wire 77 59, .wire 82 2),
    (.virt 310, .wire 82 4),
    (.wire 77 55, .wire 82 5),
    (.wire 77 55, .wire 82 6),
    (.virt 310, .wire 82 8),
    (.wire 82 3, .wire 82 9),
    (.wire 82 7, .wire 82 10),
    (.wire 82 11, .wire 77 23),
    (.virt 309, .wire 82 12),
    (.virt 222, .wire 82 13),
    (.virt 222, .wire 82 14),
    (.virt 309, .wire 82 16),
    (.virt 226, .wire 82 17),
    (.wire 82 15, .wire 82 18)
  ]

/-- `leafCircuit.copies`, items `2400..2432`. -/
noncomputable def leafCircuit.copies75 : List (Target × Target) := [
    (.virt 309, .wire 82 20),
    (.virt 230, .wire 82 21),
    (.virt 230, .wire 82 22),
    (.virt 309, .wire 82 24),
    (.virt 234, .wire 82 25),
    (.wire 82 23, .wire 82 26),
    (.virt 310, .wire 82 28),
    (.wire 82 19, .wire 82 29),
    (.wire 82 19, .wire 82 30),
    (.virt 310, .wire 82 32),
    (.wire 82 27, .wire 82 33),
    (.wire 82 31, .wire 82 34),
    (.wire 82 35, .wire 77 31),
    (.virt 309, .wire 82 36),
    (.virt 223, .wire 82 37),
    (.virt 223, .wire 82 38),
    (.virt 309, .wire 82 40),
    (.virt 227, .wire 82 41),
    (.wire 82 39, .wire 82 42),
    (.virt 309, .wire 82 44),
    (.virt 231, .wire 82 45),
    (.virt 231, .wire 82 46),
    (.virt 309, .wire 82 48),
    (.virt 235, .wire 82 49),
    (.wire 82 47, .wire 82 50),
    (.virt 310, .wire 82 52),
    (.wire 82 43, .wire 82 53),
    (.wire 82 43, .wire 82 54),
    (.virt 310, .wire 82 56),
    (.wire 82 51, .wire 82 57),
    (.wire 82 55, .wire 82 58),
    (.wire 82 59, .wire 77 39)
  ]

/-- `leafCircuit.copies`, items `2432..2464`. -/
noncomputable def leafCircuit.copies76 : List (Target × Target) := [
    (.virt 309, .wire 83 0),
    (.virt 224, .wire 83 1),
    (.virt 224, .wire 83 2),
    (.virt 309, .wire 83 4),
    (.virt 228, .wire 83 5),
    (.wire 83 3, .wire 83 6),
    (.virt 309, .wire 83 8),
    (.virt 232, .wire 83 9),
    (.virt 232, .wire 83 10),
    (.virt 309, .wire 83 12),
    (.virt 236, .wire 83 13),
    (.wire 83 11, .wire 83 14),
    (.virt 310, .wire 83 16),
    (.wire 83 7, .wire 83 17),
    (.wire 83 7, .wire 83 18),
    (.virt 310, .wire 83 20),
    (.wire 83 15, .wire 83 21),
    (.wire 83 19, .wire 83 22),
    (.wire 83 23, .wire 77 47),
    (.virt 221, .wire 84 0),
    (.virt 222, .wire 84 1),
    (.virt 223, .wire 84 2),
    (.virt 224, .wire 84 3),
    (.virt 225, .wire 84 4),
    (.virt 226, .wire 84 5),
    (.virt 227, .wire 84 6),
    (.virt 228, .wire 84 7),
    (.virt 13, .wire 84 8),
    (.virt 13, .wire 84 9),
    (.virt 13, .wire 84 10),
    (.virt 13, .wire 84 11),
    (.wire 84 12, .wire 79 16)
  ]

/-- `leafCircuit.copies`, items `2464..2496`. -/
noncomputable def leafCircuit.copies77 : List (Target × Target) := [
    (.virt 386, .wire 79 17),
    (.virt 229, .wire 79 18),
    (.wire 84 13, .wire 79 20),
    (.virt 386, .wire 79 21),
    (.virt 230, .wire 79 22),
    (.wire 84 14, .wire 79 24),
    (.virt 386, .wire 79 25),
    (.virt 231, .wire 79 26),
    (.wire 84 15, .wire 79 28),
    (.virt 386, .wire 79 29),
    (.virt 232, .wire 79 30),
    (.wire 84 16, .wire 79 32),
    (.virt 386, .wire 79 33),
    (.virt 233, .wire 79 34),
    (.wire 84 17, .wire 79 36),
    (.virt 386, .wire 79 37),
    (.virt 234, .wire 79 38),
    (.wire 84 18, .wire 79 40),
    (.virt 386, .wire 79 41),
    (.virt 235, .wire 79 42),
    (.wire 84 19, .wire 79 44),
    (.virt 386, .wire 79 45),
    (.virt 236, .wire 79 46),
    (.wire 79 19, .wire 85 0),
    (.wire 79 23, .wire 85 1),
    (.wire 79 27, .wire 85 2),
    (.wire 79 31, .wire 85 3),
    (.wire 79 35, .wire 85 4),
    (.wire 79 39, .wire 85 5),
    (.wire 79 43, .wire 85 6),
    (.wire 79 47, .wire 85 7),
    (.wire 84 20, .wire 85 8)
  ]

/-- `leafCircuit.copies`, items `2496..2528`. -/
noncomputable def leafCircuit.copies78 : List (Target × Target) := [
    (.wire 84 21, .wire 85 9),
    (.wire 84 22, .wire 85 10),
    (.wire 84 23, .wire 85 11),
    (.wire 85 12, .wire 79 48),
    (.virt 386, .wire 79 49),
    (.virt 386, .wire 79 50),
    (.wire 79 51, .wire 86 0),
    (.wire 85 13, .wire 86 1),
    (.wire 85 14, .wire 86 2),
    (.wire 85 15, .wire 86 3),
    (.wire 85 16, .wire 86 4),
    (.wire 85 17, .wire 86 5),
    (.wire 85 18, .wire 86 6),
    (.wire 85 19, .wire 86 7),
    (.wire 85 20, .wire 86 8),
    (.wire 85 21, .wire 86 9),
    (.wire 85 22, .wire 86 10),
    (.wire 85 23, .wire 86 11),
    (.virt 25, .wire 83 24),
    (.wire 77 23, .wire 83 25),
    (.wire 77 23, .wire 83 26),
    (.virt 25, .wire 83 28),
    (.wire 86 12, .wire 83 29),
    (.wire 83 27, .wire 83 30),
    (.virt 25, .wire 83 32),
    (.wire 77 31, .wire 83 33),
    (.wire 77 31, .wire 83 34),
    (.virt 25, .wire 83 36),
    (.wire 86 13, .wire 83 37),
    (.wire 83 35, .wire 83 38),
    (.virt 25, .wire 83 40),
    (.wire 77 39, .wire 83 41)
  ]

/-- `leafCircuit.copies`, items `2528..2560`. -/
noncomputable def leafCircuit.copies79 : List (Target × Target) := [
    (.wire 77 39, .wire 83 42),
    (.virt 25, .wire 83 44),
    (.wire 86 14, .wire 83 45),
    (.wire 83 43, .wire 83 46),
    (.virt 25, .wire 83 48),
    (.wire 77 47, .wire 83 49),
    (.wire 77 47, .wire 83 50),
    (.virt 25, .wire 83 52),
    (.wire 86 15, .wire 83 53),
    (.wire 83 51, .wire 83 54),
    (.virt 311, .wire 83 56),
    (.virt 237, .wire 83 57),
    (.virt 237, .wire 83 58),
    (.virt 311, .wire 87 0),
    (.virt 241, .wire 87 1),
    (.wire 83 59, .wire 87 2),
    (.virt 311, .wire 87 4),
    (.virt 245, .wire 87 5),
    (.virt 245, .wire 87 6),
    (.virt 311, .wire 87 8),
    (.virt 249, .wire 87 9),
    (.wire 87 7, .wire 87 10),
    (.virt 312, .wire 87 12),
    (.wire 87 3, .wire 87 13),
    (.wire 87 3, .wire 87 14),
    (.virt 312, .wire 87 16),
    (.wire 87 11, .wire 87 17),
    (.wire 87 15, .wire 87 18),
    (.wire 87 19, .wire 83 31),
    (.virt 311, .wire 87 20),
    (.virt 238, .wire 87 21),
    (.virt 238, .wire 87 22)
  ]

/-- `leafCircuit.copies`, items `2560..2592`. -/
noncomputable def leafCircuit.copies80 : List (Target × Target) := [
    (.virt 311, .wire 87 24),
    (.virt 242, .wire 87 25),
    (.wire 87 23, .wire 87 26),
    (.virt 311, .wire 87 28),
    (.virt 246, .wire 87 29),
    (.virt 246, .wire 87 30),
    (.virt 311, .wire 87 32),
    (.virt 250, .wire 87 33),
    (.wire 87 31, .wire 87 34),
    (.virt 312, .wire 87 36),
    (.wire 87 27, .wire 87 37),
    (.wire 87 27, .wire 87 38),
    (.virt 312, .wire 87 40),
    (.wire 87 35, .wire 87 41),
    (.wire 87 39, .wire 87 42),
    (.wire 87 43, .wire 83 39),
    (.virt 311, .wire 87 44),
    (.virt 239, .wire 87 45),
    (.virt 239, .wire 87 46),
    (.virt 311, .wire 87 48),
    (.virt 243, .wire 87 49),
    (.wire 87 47, .wire 87 50),
    (.virt 311, .wire 87 52),
    (.virt 247, .wire 87 53),
    (.virt 247, .wire 87 54),
    (.virt 311, .wire 87 56),
    (.virt 251, .wire 87 57),
    (.wire 87 55, .wire 87 58),
    (.virt 312, .wire 88 0),
    (.wire 87 51, .wire 88 1),
    (.wire 87 51, .wire 88 2),
    (.virt 312, .wire 88 4)
  ]

/-- `leafCircuit.copies`, items `2592..2624`. -/
noncomputable def leafCircuit.copies81 : List (Target × Target) := [
    (.wire 87 59, .wire 88 5),
    (.wire 88 3, .wire 88 6),
    (.wire 88 7, .wire 83 47),
    (.virt 311, .wire 88 8),
    (.virt 240, .wire 88 9),
    (.virt 240, .wire 88 10),
    (.virt 311, .wire 88 12),
    (.virt 244, .wire 88 13),
    (.wire 88 11, .wire 88 14),
    (.virt 311, .wire 88 16),
    (.virt 248, .wire 88 17),
    (.virt 248, .wire 88 18),
    (.virt 311, .wire 88 20),
    (.virt 252, .wire 88 21),
    (.wire 88 19, .wire 88 22),
    (.virt 312, .wire 88 24),
    (.wire 88 15, .wire 88 25),
    (.wire 88 15, .wire 88 26),
    (.virt 312, .wire 88 28),
    (.wire 88 23, .wire 88 29),
    (.wire 88 27, .wire 88 30),
    (.wire 88 31, .wire 83 55),
    (.virt 237, .wire 89 0),
    (.virt 238, .wire 89 1),
    (.virt 239, .wire 89 2),
    (.virt 240, .wire 89 3),
    (.virt 241, .wire 89 4),
    (.virt 242, .wire 89 5),
    (.virt 243, .wire 89 6),
    (.virt 244, .wire 89 7),
    (.virt 13, .wire 89 8),
    (.virt 13, .wire 89 9)
  ]

/-- `leafCircuit.copies`, items `2624..2656`. -/
noncomputable def leafCircuit.copies82 : List (Target × Target) := [
    (.virt 13, .wire 89 10),
    (.virt 13, .wire 89 11),
    (.wire 89 12, .wire 79 52),
    (.virt 386, .wire 79 53),
    (.virt 245, .wire 79 54),
    (.wire 89 13, .wire 79 56),
    (.virt 386, .wire 79 57),
    (.virt 246, .wire 79 58),
    (.wire 89 14, .wire 90 0),
    (.virt 386, .wire 90 1),
    (.virt 247, .wire 90 2),
    (.wire 89 15, .wire 90 4),
    (.virt 386, .wire 90 5),
    (.virt 248, .wire 90 6),
    (.wire 89 16, .wire 90 8),
    (.virt 386, .wire 90 9),
    (.virt 249, .wire 90 10),
    (.wire 89 17, .wire 90 12),
    (.virt 386, .wire 90 13),
    (.virt 250, .wire 90 14),
    (.wire 89 18, .wire 90 16),
    (.virt 386, .wire 90 17),
    (.virt 251, .wire 90 18),
    (.wire 89 19, .wire 90 20),
    (.virt 386, .wire 90 21),
    (.virt 252, .wire 90 22),
    (.wire 79 55, .wire 91 0),
    (.wire 79 59, .wire 91 1),
    (.wire 90 3, .wire 91 2),
    (.wire 90 7, .wire 91 3),
    (.wire 90 11, .wire 91 4),
    (.wire 90 15, .wire 91 5)
  ]

/-- `leafCircuit.copies`, items `2656..2688`. -/
noncomputable def leafCircuit.copies83 : List (Target × Target) := [
    (.wire 90 19, .wire 91 6),
    (.wire 90 23, .wire 91 7),
    (.wire 89 20, .wire 91 8),
    (.wire 89 21, .wire 91 9),
    (.wire 89 22, .wire 91 10),
    (.wire 89 23, .wire 91 11),
    (.wire 91 12, .wire 90 24),
    (.virt 386, .wire 90 25),
    (.virt 386, .wire 90 26),
    (.wire 90 27, .wire 92 0),
    (.wire 91 13, .wire 92 1),
    (.wire 91 14, .wire 92 2),
    (.wire 91 15, .wire 92 3),
    (.wire 91 16, .wire 92 4),
    (.wire 91 17, .wire 92 5),
    (.wire 91 18, .wire 92 6),
    (.wire 91 19, .wire 92 7),
    (.wire 91 20, .wire 92 8),
    (.wire 91 21, .wire 92 9),
    (.wire 91 22, .wire 92 10),
    (.wire 91 23, .wire 92 11),
    (.virt 26, .wire 88 32),
    (.wire 83 31, .wire 88 33),
    (.wire 83 31, .wire 88 34),
    (.virt 26, .wire 88 36),
    (.wire 92 12, .wire 88 37),
    (.wire 88 35, .wire 88 38),
    (.virt 26, .wire 88 40),
    (.wire 83 39, .wire 88 41),
    (.wire 83 39, .wire 88 42),
    (.virt 26, .wire 88 44),
    (.wire 92 13, .wire 88 45)
  ]

/-- `leafCircuit.copies`, items `2688..2720`. -/
noncomputable def leafCircuit.copies84 : List (Target × Target) := [
    (.wire 88 43, .wire 88 46),
    (.virt 26, .wire 88 48),
    (.wire 83 47, .wire 88 49),
    (.wire 83 47, .wire 88 50),
    (.virt 26, .wire 88 52),
    (.wire 92 14, .wire 88 53),
    (.wire 88 51, .wire 88 54),
    (.virt 26, .wire 88 56),
    (.wire 83 55, .wire 88 57),
    (.wire 83 55, .wire 88 58),
    (.virt 26, .wire 93 0),
    (.wire 92 15, .wire 93 1),
    (.wire 88 59, .wire 93 2),
    (.virt 313, .wire 93 4),
    (.virt 253, .wire 93 5),
    (.virt 253, .wire 93 6),
    (.virt 313, .wire 93 8),
    (.virt 257, .wire 93 9),
    (.wire 93 7, .wire 93 10),
    (.virt 313, .wire 93 12),
    (.virt 261, .wire 93 13),
    (.virt 261, .wire 93 14),
    (.virt 313, .wire 93 16),
    (.virt 265, .wire 93 17),
    (.wire 93 15, .wire 93 18),
    (.virt 314, .wire 93 20),
    (.wire 93 11, .wire 93 21),
    (.wire 93 11, .wire 93 22),
    (.virt 314, .wire 93 24),
    (.wire 93 19, .wire 93 25),
    (.wire 93 23, .wire 93 26),
    (.wire 93 27, .wire 88 39)
  ]

/-- `leafCircuit.copies`, items `2720..2752`. -/
noncomputable def leafCircuit.copies85 : List (Target × Target) := [
    (.virt 313, .wire 93 28),
    (.virt 254, .wire 93 29),
    (.virt 254, .wire 93 30),
    (.virt 313, .wire 93 32),
    (.virt 258, .wire 93 33),
    (.wire 93 31, .wire 93 34),
    (.virt 313, .wire 93 36),
    (.virt 262, .wire 93 37),
    (.virt 262, .wire 93 38),
    (.virt 313, .wire 93 40),
    (.virt 266, .wire 93 41),
    (.wire 93 39, .wire 93 42),
    (.virt 314, .wire 93 44),
    (.wire 93 35, .wire 93 45),
    (.wire 93 35, .wire 93 46),
    (.virt 314, .wire 93 48),
    (.wire 93 43, .wire 93 49),
    (.wire 93 47, .wire 93 50),
    (.wire 93 51, .wire 88 47),
    (.virt 313, .wire 93 52),
    (.virt 255, .wire 93 53),
    (.virt 255, .wire 93 54),
    (.virt 313, .wire 93 56),
    (.virt 259, .wire 93 57),
    (.wire 93 55, .wire 93 58),
    (.virt 313, .wire 94 0),
    (.virt 263, .wire 94 1),
    (.virt 263, .wire 94 2),
    (.virt 313, .wire 94 4),
    (.virt 267, .wire 94 5),
    (.wire 94 3, .wire 94 6),
    (.virt 314, .wire 94 8)
  ]

/-- `leafCircuit.copies`, items `2752..2784`. -/
noncomputable def leafCircuit.copies86 : List (Target × Target) := [
    (.wire 93 59, .wire 94 9),
    (.wire 93 59, .wire 94 10),
    (.virt 314, .wire 94 12),
    (.wire 94 7, .wire 94 13),
    (.wire 94 11, .wire 94 14),
    (.wire 94 15, .wire 88 55),
    (.virt 313, .wire 94 16),
    (.virt 256, .wire 94 17),
    (.virt 256, .wire 94 18),
    (.virt 313, .wire 94 20),
    (.virt 260, .wire 94 21),
    (.wire 94 19, .wire 94 22),
    (.virt 313, .wire 94 24),
    (.virt 264, .wire 94 25),
    (.virt 264, .wire 94 26),
    (.virt 313, .wire 94 28),
    (.virt 268, .wire 94 29),
    (.wire 94 27, .wire 94 30),
    (.virt 314, .wire 94 32),
    (.wire 94 23, .wire 94 33),
    (.wire 94 23, .wire 94 34),
    (.virt 314, .wire 94 36),
    (.wire 94 31, .wire 94 37),
    (.wire 94 35, .wire 94 38),
    (.wire 94 39, .wire 93 3),
    (.virt 253, .wire 95 0),
    (.virt 254, .wire 95 1),
    (.virt 255, .wire 95 2),
    (.virt 256, .wire 95 3),
    (.virt 257, .wire 95 4),
    (.virt 258, .wire 95 5),
    (.virt 259, .wire 95 6)
  ]

/-- `leafCircuit.copies`, items `2784..2816`. -/
noncomputable def leafCircuit.copies87 : List (Target × Target) := [
    (.virt 260, .wire 95 7),
    (.virt 13, .wire 95 8),
    (.virt 13, .wire 95 9),
    (.virt 13, .wire 95 10),
    (.virt 13, .wire 95 11),
    (.wire 95 12, .wire 90 28),
    (.virt 386, .wire 90 29),
    (.virt 261, .wire 90 30),
    (.wire 95 13, .wire 90 32),
    (.virt 386, .wire 90 33),
    (.virt 262, .wire 90 34),
    (.wire 95 14, .wire 90 36),
    (.virt 386, .wire 90 37),
    (.virt 263, .wire 90 38),
    (.wire 95 15, .wire 90 40),
    (.virt 386, .wire 90 41),
    (.virt 264, .wire 90 42),
    (.wire 95 16, .wire 90 44),
    (.virt 386, .wire 90 45),
    (.virt 265, .wire 90 46),
    (.wire 95 17, .wire 90 48),
    (.virt 386, .wire 90 49),
    (.virt 266, .wire 90 50),
    (.wire 95 18, .wire 90 52),
    (.virt 386, .wire 90 53),
    (.virt 267, .wire 90 54),
    (.wire 95 19, .wire 90 56),
    (.virt 386, .wire 90 57),
    (.virt 268, .wire 90 58),
    (.wire 90 31, .wire 96 0),
    (.wire 90 35, .wire 96 1),
    (.wire 90 39, .wire 96 2)
  ]

/-- `leafCircuit.copies`, items `2816..2848`. -/
noncomputable def leafCircuit.copies88 : List (Target × Target) := [
    (.wire 90 43, .wire 96 3),
    (.wire 90 47, .wire 96 4),
    (.wire 90 51, .wire 96 5),
    (.wire 90 55, .wire 96 6),
    (.wire 90 59, .wire 96 7),
    (.wire 95 20, .wire 96 8),
    (.wire 95 21, .wire 96 9),
    (.wire 95 22, .wire 96 10),
    (.wire 95 23, .wire 96 11),
    (.wire 96 12, .wire 97 0),
    (.virt 386, .wire 97 1),
    (.virt 386, .wire 97 2),
    (.wire 97 3, .wire 98 0),
    (.wire 96 13, .wire 98 1),
    (.wire 96 14, .wire 98 2),
    (.wire 96 15, .wire 98 3),
    (.wire 96 16, .wire 98 4),
    (.wire 96 17, .wire 98 5),
    (.wire 96 18, .wire 98 6),
    (.wire 96 19, .wire 98 7),
    (.wire 96 20, .wire 98 8),
    (.wire 96 21, .wire 98 9),
    (.wire 96 22, .wire 98 10),
    (.wire 96 23, .wire 98 11),
    (.virt 27, .wire 94 40),
    (.wire 88 39, .wire 94 41),
    (.wire 88 39, .wire 94 42),
    (.virt 27, .wire 94 44),
    (.wire 98 12, .wire 94 45),
    (.wire 94 43, .wire 94 46),
    (.virt 27, .wire 94 48),
    (.wire 88 47, .wire 94 49)
  ]

/-- `leafCircuit.copies`, items `2848..2880`. -/
noncomputable def leafCircuit.copies89 : List (Target × Target) := [
    (.wire 88 47, .wire 94 50),
    (.virt 27, .wire 94 52),
    (.wire 98 13, .wire 94 53),
    (.wire 94 51, .wire 94 54),
    (.virt 27, .wire 94 56),
    (.wire 88 55, .wire 94 57),
    (.wire 88 55, .wire 94 58),
    (.virt 27, .wire 99 0),
    (.wire 98 14, .wire 99 1),
    (.wire 94 59, .wire 99 2),
    (.virt 27, .wire 99 4),
    (.wire 93 3, .wire 99 5),
    (.wire 93 3, .wire 99 6),
    (.virt 27, .wire 99 8),
    (.wire 98 15, .wire 99 9),
    (.wire 99 7, .wire 99 10),
    (.virt 315, .wire 99 12),
    (.virt 269, .wire 99 13),
    (.virt 269, .wire 99 14),
    (.virt 315, .wire 99 16),
    (.virt 273, .wire 99 17),
    (.wire 99 15, .wire 99 18),
    (.virt 315, .wire 99 20),
    (.virt 277, .wire 99 21),
    (.virt 277, .wire 99 22),
    (.virt 315, .wire 99 24),
    (.virt 281, .wire 99 25),
    (.wire 99 23, .wire 99 26),
    (.virt 316, .wire 99 28),
    (.wire 99 19, .wire 99 29),
    (.wire 99 19, .wire 99 30),
    (.virt 316, .wire 99 32)
  ]

/-- `leafCircuit.copies`, items `2880..2912`. -/
noncomputable def leafCircuit.copies90 : List (Target × Target) := [
    (.wire 99 27, .wire 99 33),
    (.wire 99 31, .wire 99 34),
    (.wire 99 35, .wire 94 47),
    (.virt 315, .wire 99 36),
    (.virt 270, .wire 99 37),
    (.virt 270, .wire 99 38),
    (.virt 315, .wire 99 40),
    (.virt 274, .wire 99 41),
    (.wire 99 39, .wire 99 42),
    (.virt 315, .wire 99 44),
    (.virt 278, .wire 99 45),
    (.virt 278, .wire 99 46),
    (.virt 315, .wire 99 48),
    (.virt 282, .wire 99 49),
    (.wire 99 47, .wire 99 50),
    (.virt 316, .wire 99 52),
    (.wire 99 43, .wire 99 53),
    (.wire 99 43, .wire 99 54),
    (.virt 316, .wire 99 56),
    (.wire 99 51, .wire 99 57),
    (.wire 99 55, .wire 99 58),
    (.wire 99 59, .wire 94 55),
    (.virt 315, .wire 100 0),
    (.virt 271, .wire 100 1),
    (.virt 271, .wire 100 2),
    (.virt 315, .wire 100 4),
    (.virt 275, .wire 100 5),
    (.wire 100 3, .wire 100 6),
    (.virt 315, .wire 100 8),
    (.virt 279, .wire 100 9),
    (.virt 279, .wire 100 10),
    (.virt 315, .wire 100 12)
  ]

/-- `leafCircuit.copies`, items `2912..2944`. -/
noncomputable def leafCircuit.copies91 : List (Target × Target) := [
    (.virt 283, .wire 100 13),
    (.wire 100 11, .wire 100 14),
    (.virt 316, .wire 100 16),
    (.wire 100 7, .wire 100 17),
    (.wire 100 7, .wire 100 18),
    (.virt 316, .wire 100 20),
    (.wire 100 15, .wire 100 21),
    (.wire 100 19, .wire 100 22),
    (.wire 100 23, .wire 99 3),
    (.virt 315, .wire 100 24),
    (.virt 272, .wire 100 25),
    (.virt 272, .wire 100 26),
    (.virt 315, .wire 100 28),
    (.virt 276, .wire 100 29),
    (.wire 100 27, .wire 100 30),
    (.virt 315, .wire 100 32),
    (.virt 280, .wire 100 33),
    (.virt 280, .wire 100 34),
    (.virt 315, .wire 100 36),
    (.virt 284, .wire 100 37),
    (.wire 100 35, .wire 100 38),
    (.virt 316, .wire 100 40),
    (.wire 100 31, .wire 100 41),
    (.wire 100 31, .wire 100 42),
    (.virt 316, .wire 100 44),
    (.wire 100 39, .wire 100 45),
    (.wire 100 43, .wire 100 46),
    (.wire 100 47, .wire 99 11),
    (.virt 269, .wire 101 0),
    (.virt 270, .wire 101 1),
    (.virt 271, .wire 101 2),
    (.virt 272, .wire 101 3)
  ]

/-- `leafCircuit.copies`, items `2944..2976`. -/
noncomputable def leafCircuit.copies92 : List (Target × Target) := [
    (.virt 273, .wire 101 4),
    (.virt 274, .wire 101 5),
    (.virt 275, .wire 101 6),
    (.virt 276, .wire 101 7),
    (.virt 13, .wire 101 8),
    (.virt 13, .wire 101 9),
    (.virt 13, .wire 101 10),
    (.virt 13, .wire 101 11),
    (.wire 101 12, .wire 97 4),
    (.virt 386, .wire 97 5),
    (.virt 277, .wire 97 6),
    (.wire 101 13, .wire 97 8),
    (.virt 386, .wire 97 9),
    (.virt 278, .wire 97 10),
    (.wire 101 14, .wire 97 12),
    (.virt 386, .wire 97 13),
    (.virt 279, .wire 97 14),
    (.wire 101 15, .wire 97 16),
    (.virt 386, .wire 97 17),
    (.virt 280, .wire 97 18),
    (.wire 101 16, .wire 97 20),
    (.virt 386, .wire 97 21),
    (.virt 281, .wire 97 22),
    (.wire 101 17, .wire 97 24),
    (.virt 386, .wire 97 25),
    (.virt 282, .wire 97 26),
    (.wire 101 18, .wire 97 28),
    (.virt 386, .wire 97 29),
    (.virt 283, .wire 97 30),
    (.wire 101 19, .wire 97 32),
    (.virt 386, .wire 97 33),
    (.virt 284, .wire 97 34)
  ]

/-- `leafCircuit.copies`, items `2976..3008`. -/
noncomputable def leafCircuit.copies93 : List (Target × Target) := [
    (.wire 97 7, .wire 102 0),
    (.wire 97 11, .wire 102 1),
    (.wire 97 15, .wire 102 2),
    (.wire 97 19, .wire 102 3),
    (.wire 97 23, .wire 102 4),
    (.wire 97 27, .wire 102 5),
    (.wire 97 31, .wire 102 6),
    (.wire 97 35, .wire 102 7),
    (.wire 101 20, .wire 102 8),
    (.wire 101 21, .wire 102 9),
    (.wire 101 22, .wire 102 10),
    (.wire 101 23, .wire 102 11),
    (.wire 102 12, .wire 97 36),
    (.virt 386, .wire 97 37),
    (.virt 386, .wire 97 38),
    (.wire 97 39, .wire 103 0),
    (.wire 102 13, .wire 103 1),
    (.wire 102 14, .wire 103 2),
    (.wire 102 15, .wire 103 3),
    (.wire 102 16, .wire 103 4),
    (.wire 102 17, .wire 103 5),
    (.wire 102 18, .wire 103 6),
    (.wire 102 19, .wire 103 7),
    (.wire 102 20, .wire 103 8),
    (.wire 102 21, .wire 103 9),
    (.wire 102 22, .wire 103 10),
    (.wire 102 23, .wire 103 11),
    (.virt 28, .wire 100 48),
    (.wire 94 47, .wire 100 49),
    (.wire 94 47, .wire 100 50),
    (.virt 28, .wire 100 52),
    (.wire 103 12, .wire 100 53)
  ]

/-- `leafCircuit.copies`, items `3008..3040`. -/
noncomputable def leafCircuit.copies94 : List (Target × Target) := [
    (.wire 100 51, .wire 100 54),
    (.virt 28, .wire 100 56),
    (.wire 94 55, .wire 100 57),
    (.wire 94 55, .wire 100 58),
    (.virt 28, .wire 104 0),
    (.wire 103 13, .wire 104 1),
    (.wire 100 59, .wire 104 2),
    (.virt 28, .wire 104 4),
    (.wire 99 3, .wire 104 5),
    (.wire 99 3, .wire 104 6),
    (.virt 28, .wire 104 8),
    (.wire 103 14, .wire 104 9),
    (.wire 104 7, .wire 104 10),
    (.virt 28, .wire 104 12),
    (.wire 99 11, .wire 104 13),
    (.wire 99 11, .wire 104 14),
    (.virt 28, .wire 104 16),
    (.wire 103 15, .wire 104 17),
    (.wire 104 15, .wire 104 18),
    (.wire 105 33, .virt 13),
    (.wire 105 34, .virt 13),
    (.wire 105 35, .virt 13),
    (.wire 105 36, .virt 13),
    (.wire 105 37, .virt 13),
    (.wire 105 38, .virt 13),
    (.wire 105 39, .virt 13),
    (.wire 105 40, .virt 13),
    (.wire 105 41, .virt 13),
    (.wire 105 42, .virt 13),
    (.wire 105 43, .virt 13),
    (.wire 105 44, .virt 13),
    (.wire 105 45, .virt 13)
  ]

/-- `leafCircuit.copies`, items `3040..3072`. -/
noncomputable def leafCircuit.copies95 : List (Target × Target) := [
    (.wire 105 46, .virt 13),
    (.wire 105 47, .virt 13),
    (.wire 105 48, .virt 13),
    (.wire 105 49, .virt 13),
    (.wire 105 50, .virt 13),
    (.wire 105 51, .virt 13),
    (.wire 105 52, .virt 13),
    (.wire 105 53, .virt 13),
    (.wire 105 54, .virt 13),
    (.wire 105 55, .virt 13),
    (.wire 105 56, .virt 13),
    (.wire 105 57, .virt 13),
    (.wire 105 58, .virt 13),
    (.wire 105 59, .virt 13),
    (.wire 105 0, .virt 343),
    (.virt 321, .virt 331),
    (.virt 322, .virt 332),
    (.virt 323, .virt 333),
    (.virt 324, .virt 334),
    (.virt 325, .virt 5),
    (.virt 326, .virt 6),
    (.virt 327, .virt 1),
    (.virt 328, .virt 2),
    (.virt 329, .virt 3),
    (.virt 330, .virt 4),
    (.virt 352, .virt 8),
    (.virt 353, .virt 9),
    (.virt 354, .virt 10),
    (.virt 355, .virt 11),
    (.virt 386, .wire 104 20),
    (.virt 386, .wire 104 21),
    (.virt 388, .wire 104 22)
  ]

/-- `leafCircuit.copies`, items `3072..3104`. -/
noncomputable def leafCircuit.copies96 : List (Target × Target) := [
    (.virt 388, .wire 106 0),
    (.virt 335, .wire 106 1),
    (.virt 388, .wire 106 2),
    (.virt 335, .wire 106 4),
    (.virt 389, .wire 106 5),
    (.virt 335, .wire 106 6),
    (.wire 106 7, .wire 104 24),
    (.virt 386, .wire 104 25),
    (.wire 104 23, .wire 104 26),
    (.wire 106 3, .virt 13),
    (.wire 104 27, .virt 13),
    (.virt 386, .wire 104 28),
    (.virt 386, .wire 104 29),
    (.virt 390, .wire 104 30),
    (.virt 390, .wire 106 8),
    (.virt 336, .wire 106 9),
    (.virt 390, .wire 106 10),
    (.virt 336, .wire 106 12),
    (.virt 391, .wire 106 13),
    (.virt 336, .wire 106 14),
    (.wire 106 15, .wire 104 32),
    (.virt 386, .wire 104 33),
    (.wire 104 31, .wire 104 34),
    (.wire 106 11, .virt 13),
    (.wire 104 35, .virt 13),
    (.virt 386, .wire 104 36),
    (.virt 386, .wire 104 37),
    (.virt 392, .wire 104 38),
    (.virt 392, .wire 106 16),
    (.virt 337, .wire 106 17),
    (.virt 392, .wire 106 18),
    (.virt 337, .wire 106 20)
  ]

/-- `leafCircuit.copies`, items `3104..3136`. -/
noncomputable def leafCircuit.copies97 : List (Target × Target) := [
    (.virt 393, .wire 106 21),
    (.virt 337, .wire 106 22),
    (.wire 106 23, .wire 104 40),
    (.virt 386, .wire 104 41),
    (.wire 104 39, .wire 104 42),
    (.wire 106 19, .virt 13),
    (.wire 104 43, .virt 13),
    (.virt 386, .wire 104 44),
    (.virt 386, .wire 104 45),
    (.virt 394, .wire 104 46),
    (.virt 394, .wire 106 24),
    (.virt 338, .wire 106 25),
    (.virt 394, .wire 106 26),
    (.virt 338, .wire 106 28),
    (.virt 395, .wire 106 29),
    (.virt 338, .wire 106 30),
    (.wire 106 31, .wire 104 48),
    (.virt 386, .wire 104 49),
    (.wire 104 47, .wire 104 50),
    (.wire 106 27, .virt 13),
    (.wire 104 51, .virt 13),
    (.virt 388, .wire 106 32),
    (.virt 390, .wire 106 33),
    (.virt 388, .wire 106 34),
    (.virt 392, .wire 106 36),
    (.virt 394, .wire 106 37),
    (.virt 392, .wire 106 38),
    (.wire 106 35, .wire 106 40),
    (.wire 106 39, .wire 106 41),
    (.wire 106 35, .wire 106 42),
    (.virt 386, .wire 104 52),
    (.virt 386, .wire 104 53)
  ]

/-- `leafCircuit.copies`, items `3136..3168`. -/
noncomputable def leafCircuit.copies98 : List (Target × Target) := [
    (.wire 106 43, .wire 104 54),
    (.wire 106 43, .wire 106 44),
    (.virt 7, .wire 106 45),
    (.wire 106 43, .wire 106 46),
    (.wire 106 47, .virt 13),
    (.virt 396, .wire 107 0),
    (.virt 397, .wire 107 1),
    (.virt 386, .wire 107 2),
    (.virt 321, .wire 107 3),
    (.virt 322, .wire 107 4),
    (.virt 323, .wire 107 5),
    (.virt 324, .wire 107 6),
    (.virt 325, .wire 107 7),
    (.virt 13, .wire 107 8),
    (.virt 13, .wire 107 9),
    (.virt 13, .wire 107 10),
    (.virt 13, .wire 107 11),
    (.wire 107 12, .wire 97 40),
    (.virt 386, .wire 97 41),
    (.virt 326, .wire 97 42),
    (.wire 107 13, .wire 97 44),
    (.virt 386, .wire 97 45),
    (.virt 386, .wire 97 46),
    (.wire 97 43, .wire 108 0),
    (.wire 97 47, .wire 108 1),
    (.wire 107 14, .wire 108 2),
    (.wire 107 15, .wire 108 3),
    (.wire 107 16, .wire 108 4),
    (.wire 107 17, .wire 108 5),
    (.wire 107 18, .wire 108 6),
    (.wire 107 19, .wire 108 7),
    (.wire 107 20, .wire 108 8)
  ]

/-- `leafCircuit.copies`, items `3168..3200`. -/
noncomputable def leafCircuit.copies99 : List (Target × Target) := [
    (.wire 107 21, .wire 108 9),
    (.wire 107 22, .wire 108 10),
    (.wire 107 23, .wire 108 11),
    (.wire 108 12, .wire 109 0),
    (.wire 108 13, .wire 109 1),
    (.wire 108 14, .wire 109 2),
    (.wire 108 15, .wire 109 3),
    (.virt 386, .wire 109 4),
    (.virt 13, .wire 109 5),
    (.virt 13, .wire 109 6),
    (.virt 13, .wire 109 7),
    (.virt 13, .wire 109 8),
    (.virt 13, .wire 109 9),
    (.virt 13, .wire 109 10),
    (.virt 13, .wire 109 11),
    (.virt 317, .wire 104 56),
    (.virt 386, .wire 104 57),
    (.wire 109 12, .wire 104 58),
    (.wire 104 59, .wire 106 48),
    (.wire 104 55, .wire 106 49),
    (.wire 104 59, .wire 106 50),
    (.wire 106 51, .virt 13),
    (.virt 318, .wire 110 0),
    (.virt 386, .wire 110 1),
    (.wire 109 13, .wire 110 2),
    (.wire 110 3, .wire 106 52),
    (.wire 104 55, .wire 106 53),
    (.wire 110 3, .wire 106 54),
    (.wire 106 55, .virt 13),
    (.virt 319, .wire 110 4),
    (.virt 386, .wire 110 5),
    (.wire 109 14, .wire 110 6)
  ]

/-- `leafCircuit.copies`, items `3200..3232`. -/
noncomputable def leafCircuit.copies100 : List (Target × Target) := [
    (.wire 110 7, .wire 106 56),
    (.wire 104 55, .wire 106 57),
    (.wire 110 7, .wire 106 58),
    (.wire 106 59, .virt 13),
    (.virt 320, .wire 110 8),
    (.virt 386, .wire 110 9),
    (.wire 109 15, .wire 110 10),
    (.wire 110 11, .wire 111 0),
    (.wire 104 55, .wire 111 1),
    (.wire 110 11, .wire 111 2),
    (.wire 111 3, .virt 13),
    (.virt 339, .wire 112 0),
    (.virt 340, .wire 112 1),
    (.virt 341, .wire 112 2),
    (.virt 342, .wire 112 3),
    (.virt 343, .wire 112 4),
    (.virt 344, .wire 112 5),
    (.virt 345, .wire 112 6),
    (.virt 346, .wire 112 7),
    (.virt 13, .wire 112 8),
    (.virt 13, .wire 112 9),
    (.virt 13, .wire 112 10),
    (.virt 13, .wire 112 11),
    (.wire 112 12, .wire 97 48),
    (.virt 386, .wire 97 49),
    (.virt 347, .wire 97 50),
    (.wire 112 13, .wire 97 52),
    (.virt 386, .wire 97 53),
    (.virt 348, .wire 97 54),
    (.wire 112 14, .wire 97 56),
    (.virt 386, .wire 97 57),
    (.virt 349, .wire 97 58)
  ]

/-- `leafCircuit.copies`, items `3232..3264`. -/
noncomputable def leafCircuit.copies101 : List (Target × Target) := [
    (.wire 112 15, .wire 113 0),
    (.virt 386, .wire 113 1),
    (.virt 350, .wire 113 2),
    (.wire 112 16, .wire 113 4),
    (.virt 386, .wire 113 5),
    (.virt 351, .wire 113 6),
    (.wire 112 17, .wire 113 8),
    (.virt 386, .wire 113 9),
    (.virt 352, .wire 113 10),
    (.wire 112 18, .wire 113 12),
    (.virt 386, .wire 113 13),
    (.virt 353, .wire 113 14),
    (.wire 112 19, .wire 113 16),
    (.virt 386, .wire 113 17),
    (.virt 354, .wire 113 18),
    (.wire 97 51, .wire 114 0),
    (.wire 97 55, .wire 114 1),
    (.wire 97 59, .wire 114 2),
    (.wire 113 3, .wire 114 3),
    (.wire 113 7, .wire 114 4),
    (.wire 113 11, .wire 114 5),
    (.wire 113 15, .wire 114 6),
    (.wire 113 19, .wire 114 7),
    (.wire 112 20, .wire 114 8),
    (.wire 112 21, .wire 114 9),
    (.wire 112 22, .wire 114 10),
    (.wire 112 23, .wire 114 11),
    (.wire 114 12, .wire 113 20),
    (.virt 386, .wire 113 21),
    (.virt 355, .wire 113 22),
    (.wire 114 13, .wire 113 24),
    (.virt 386, .wire 113 25)
  ]

/-- `leafCircuit.copies`, items `3264..3296`. -/
noncomputable def leafCircuit.copies102 : List (Target × Target) := [
    (.virt 356, .wire 113 26),
    (.wire 114 14, .wire 113 28),
    (.virt 386, .wire 113 29),
    (.virt 357, .wire 113 30),
    (.wire 114 15, .wire 113 32),
    (.virt 386, .wire 113 33),
    (.virt 358, .wire 113 34),
    (.wire 114 16, .wire 113 36),
    (.virt 386, .wire 113 37),
    (.virt 359, .wire 113 38),
    (.wire 114 17, .wire 113 40),
    (.virt 386, .wire 113 41),
    (.virt 360, .wire 113 42),
    (.wire 114 18, .wire 113 44),
    (.virt 386, .wire 113 45),
    (.virt 361, .wire 113 46),
    (.wire 114 19, .wire 113 48),
    (.virt 386, .wire 113 49),
    (.virt 362, .wire 113 50),
    (.wire 113 23, .wire 115 0),
    (.wire 113 27, .wire 115 1),
    (.wire 113 31, .wire 115 2),
    (.wire 113 35, .wire 115 3),
    (.wire 113 39, .wire 115 4),
    (.wire 113 43, .wire 115 5),
    (.wire 113 47, .wire 115 6),
    (.wire 113 51, .wire 115 7),
    (.wire 114 20, .wire 115 8),
    (.wire 114 21, .wire 115 9),
    (.wire 114 22, .wire 115 10),
    (.wire 114 23, .wire 115 11),
    (.wire 115 12, .wire 113 52)
  ]

/-- `leafCircuit.copies`, items `3296..3328`. -/
noncomputable def leafCircuit.copies103 : List (Target × Target) := [
    (.virt 386, .wire 113 53),
    (.virt 363, .wire 113 54),
    (.wire 115 13, .wire 113 56),
    (.virt 386, .wire 113 57),
    (.virt 364, .wire 113 58),
    (.wire 115 14, .wire 116 0),
    (.virt 386, .wire 116 1),
    (.virt 365, .wire 116 2),
    (.wire 115 15, .wire 116 4),
    (.virt 386, .wire 116 5),
    (.virt 366, .wire 116 6),
    (.wire 115 16, .wire 116 8),
    (.virt 386, .wire 116 9),
    (.virt 367, .wire 116 10),
    (.wire 115 17, .wire 116 12),
    (.virt 386, .wire 116 13),
    (.virt 368, .wire 116 14),
    (.wire 115 18, .wire 116 16),
    (.virt 386, .wire 116 17),
    (.virt 369, .wire 116 18),
    (.wire 115 19, .wire 116 20),
    (.virt 386, .wire 116 21),
    (.virt 370, .wire 116 22),
    (.wire 113 55, .wire 117 0),
    (.wire 113 59, .wire 117 1),
    (.wire 116 3, .wire 117 2),
    (.wire 116 7, .wire 117 3),
    (.wire 116 11, .wire 117 4),
    (.wire 116 15, .wire 117 5),
    (.wire 116 19, .wire 117 6),
    (.wire 116 23, .wire 117 7),
    (.wire 115 20, .wire 117 8)
  ]

/-- `leafCircuit.copies`, items `3328..3360`. -/
noncomputable def leafCircuit.copies104 : List (Target × Target) := [
    (.wire 115 21, .wire 117 9),
    (.wire 115 22, .wire 117 10),
    (.wire 115 23, .wire 117 11),
    (.wire 117 12, .wire 116 24),
    (.virt 386, .wire 116 25),
    (.virt 371, .wire 116 26),
    (.wire 117 13, .wire 116 28),
    (.virt 386, .wire 116 29),
    (.virt 372, .wire 116 30),
    (.wire 117 14, .wire 116 32),
    (.virt 386, .wire 116 33),
    (.virt 373, .wire 116 34),
    (.wire 117 15, .wire 116 36),
    (.virt 386, .wire 116 37),
    (.virt 374, .wire 116 38),
    (.wire 117 16, .wire 116 40),
    (.virt 386, .wire 116 41),
    (.virt 375, .wire 116 42),
    (.wire 117 17, .wire 116 44),
    (.virt 386, .wire 116 45),
    (.virt 376, .wire 116 46),
    (.wire 117 18, .wire 116 48),
    (.virt 386, .wire 116 49),
    (.virt 377, .wire 116 50),
    (.wire 117 19, .wire 116 52),
    (.virt 386, .wire 116 53),
    (.virt 378, .wire 116 54),
    (.wire 116 27, .wire 118 0),
    (.wire 116 31, .wire 118 1),
    (.wire 116 35, .wire 118 2),
    (.wire 116 39, .wire 118 3),
    (.wire 116 43, .wire 118 4)
  ]

/-- `leafCircuit.copies`, items `3360..3392`. -/
noncomputable def leafCircuit.copies105 : List (Target × Target) := [
    (.wire 116 47, .wire 118 5),
    (.wire 116 51, .wire 118 6),
    (.wire 116 55, .wire 118 7),
    (.wire 117 20, .wire 118 8),
    (.wire 117 21, .wire 118 9),
    (.wire 117 22, .wire 118 10),
    (.wire 117 23, .wire 118 11),
    (.wire 118 12, .wire 116 56),
    (.virt 386, .wire 116 57),
    (.virt 379, .wire 116 58),
    (.wire 118 13, .wire 119 0),
    (.virt 386, .wire 119 1),
    (.virt 380, .wire 119 2),
    (.wire 118 14, .wire 119 4),
    (.virt 386, .wire 119 5),
    (.virt 381, .wire 119 6),
    (.wire 118 15, .wire 119 8),
    (.virt 386, .wire 119 9),
    (.virt 382, .wire 119 10),
    (.wire 118 16, .wire 119 12),
    (.virt 386, .wire 119 13),
    (.virt 383, .wire 119 14),
    (.wire 118 17, .wire 119 16),
    (.virt 386, .wire 119 17),
    (.virt 386, .wire 119 18),
    (.wire 116 59, .wire 120 0),
    (.wire 119 3, .wire 120 1),
    (.wire 119 7, .wire 120 2),
    (.wire 119 11, .wire 120 3),
    (.wire 119 15, .wire 120 4),
    (.wire 119 19, .wire 120 5),
    (.wire 118 18, .wire 120 6)
  ]

/-- `leafCircuit.copies`, items `3392..3424`. -/
noncomputable def leafCircuit.copies106 : List (Target × Target) := [
    (.wire 118 19, .wire 120 7),
    (.wire 118 20, .wire 120 8),
    (.wire 118 21, .wire 120 9),
    (.wire 118 22, .wire 120 10),
    (.wire 118 23, .wire 120 11),
    (.virt 335, .wire 110 12),
    (.virt 386, .wire 110 13),
    (.wire 120 12, .wire 110 14),
    (.wire 110 15, .wire 111 4),
    (.wire 104 55, .wire 111 5),
    (.wire 110 15, .wire 111 6),
    (.wire 111 7, .virt 13),
    (.virt 336, .wire 110 16),
    (.virt 386, .wire 110 17),
    (.wire 120 13, .wire 110 18),
    (.wire 110 19, .wire 111 8),
    (.wire 104 55, .wire 111 9),
    (.wire 110 19, .wire 111 10),
    (.wire 111 11, .virt 13),
    (.virt 337, .wire 110 20),
    (.virt 386, .wire 110 21),
    (.wire 120 14, .wire 110 22),
    (.wire 110 23, .wire 111 12),
    (.wire 104 55, .wire 111 13),
    (.wire 110 23, .wire 111 14),
    (.wire 111 15, .virt 13),
    (.virt 338, .wire 110 24),
    (.virt 386, .wire 110 25),
    (.wire 120 15, .wire 110 26),
    (.wire 110 27, .wire 111 16),
    (.wire 104 55, .wire 111 17),
    (.wire 110 27, .wire 111 18)
  ]

/-- `leafCircuit.copies`, items `3424..3453`. -/
noncomputable def leafCircuit.copies107 : List (Target × Target) := [
    (.wire 111 19, .virt 13),
    (.wire 100 55, .wire 110 28),
    (.virt 386, .wire 110 29),
    (.virt 8, .wire 110 30),
    (.wire 110 31, .wire 111 20),
    (.wire 104 55, .wire 111 21),
    (.wire 110 31, .wire 111 22),
    (.wire 111 23, .virt 13),
    (.wire 104 3, .wire 110 32),
    (.virt 386, .wire 110 33),
    (.virt 9, .wire 110 34),
    (.wire 110 35, .wire 111 24),
    (.wire 104 55, .wire 111 25),
    (.wire 110 35, .wire 111 26),
    (.wire 111 27, .virt 13),
    (.wire 104 11, .wire 110 36),
    (.virt 386, .wire 110 37),
    (.virt 10, .wire 110 38),
    (.wire 110 39, .wire 111 28),
    (.wire 104 55, .wire 111 29),
    (.wire 110 39, .wire 111 30),
    (.wire 111 31, .virt 13),
    (.wire 104 19, .wire 110 40),
    (.virt 386, .wire 110 41),
    (.virt 11, .wire 110 42),
    (.wire 110 43, .wire 111 32),
    (.wire 104 55, .wire 111 33),
    (.wire 110 43, .wire 111 34),
    (.wire 111 35, .virt 13)
  ]

/-- The wormhole leaf circuit (`wormhole/circuit/src/circuit.rs`): the unspendable account, the zk-tree Merkle proof, the block header and the shared-target wiring with the nullifier, block-hash and root bindings, on the witness targets `secret`, `transfer_count`, `to_account`, `account_id`, `root_hash`, `active`, `pos_bits`, `children_0..15` and the header fields. -/
noncomputable def leafCircuit (p : ℕ) : Circuit p where
  rows := [
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 0
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 1
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 2
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 3
    ⟨.poseidon2, []⟩,  -- row 4
    ⟨.poseidon2, []⟩,  -- row 5
    ⟨.baseSum2 59, []⟩,  -- row 6
    ⟨.baseSum2 59, []⟩,  -- row 7
    ⟨.baseSum2 59, []⟩,  -- row 8
    ⟨.baseSum2 59, []⟩,  -- row 9
    ⟨.poseidon2, []⟩,  -- row 10
    ⟨.arithmetic 15, [1, 1]⟩,  -- row 11
    ⟨.poseidon2, []⟩,  -- row 12
    ⟨.arithmetic 15, [1, 0]⟩,  -- row 13
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 14
    ⟨.poseidon2, []⟩,  -- row 15
    ⟨.poseidon2, []⟩,  -- row 16
    ⟨.poseidon2, []⟩,  -- row 17
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 18
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 19
    ⟨.poseidon2, []⟩,  -- row 20
    ⟨.arithmetic 15, [1, 1]⟩,  -- row 21
    ⟨.poseidon2, []⟩,  -- row 22
    ⟨.poseidon2, []⟩,  -- row 23
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 24
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 25
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 26
    ⟨.poseidon2, []⟩,  -- row 27
    ⟨.poseidon2, []⟩,  -- row 28
    ⟨.poseidon2, []⟩,  -- row 29
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 30
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 31
    ⟨.poseidon2, []⟩,  -- row 32
    ⟨.arithmetic 15, [1, 1]⟩,  -- row 33
    ⟨.poseidon2, []⟩,  -- row 34
    ⟨.poseidon2, []⟩,  -- row 35
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 36
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 37
    ⟨.poseidon2, []⟩,  -- row 38
    ⟨.poseidon2, []⟩,  -- row 39
    ⟨.arithmetic 15, [1, 1]⟩,  -- row 40
    ⟨.poseidon2, []⟩,  -- row 41
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 42
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 43
    ⟨.poseidon2, []⟩,  -- row 44
    ⟨.poseidon2, []⟩,  -- row 45
    ⟨.poseidon2, []⟩,  -- row 46
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 47
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 48
    ⟨.poseidon2, []⟩,  -- row 49
    ⟨.arithmetic 15, [1, 1]⟩,  -- row 50
    ⟨.poseidon2, []⟩,  -- row 51
    ⟨.poseidon2, []⟩,  -- row 52
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 53
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 54
    ⟨.poseidon2, []⟩,  -- row 55
    ⟨.poseidon2, []⟩,  -- row 56
    ⟨.poseidon2, []⟩,  -- row 57
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 58
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 59
    ⟨.poseidon2, []⟩,  -- row 60
    ⟨.arithmetic 15, [1, 1]⟩,  -- row 61
    ⟨.poseidon2, []⟩,  -- row 62
    ⟨.poseidon2, []⟩,  -- row 63
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 64
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 65
    ⟨.poseidon2, []⟩,  -- row 66
    ⟨.poseidon2, []⟩,  -- row 67
    ⟨.arithmetic 15, [1, 1]⟩,  -- row 68
    ⟨.poseidon2, []⟩,  -- row 69
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 70
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 71
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 72
    ⟨.poseidon2, []⟩,  -- row 73
    ⟨.poseidon2, []⟩,  -- row 74
    ⟨.poseidon2, []⟩,  -- row 75
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 76
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 77
    ⟨.poseidon2, []⟩,  -- row 78
    ⟨.arithmetic 15, [1, 1]⟩,  -- row 79
    ⟨.poseidon2, []⟩,  -- row 80
    ⟨.poseidon2, []⟩,  -- row 81
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 82
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 83
    ⟨.poseidon2, []⟩,  -- row 84
    ⟨.poseidon2, []⟩,  -- row 85
    ⟨.poseidon2, []⟩,  -- row 86
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 87
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 88
    ⟨.poseidon2, []⟩,  -- row 89
    ⟨.arithmetic 15, [1, 1]⟩,  -- row 90
    ⟨.poseidon2, []⟩,  -- row 91
    ⟨.poseidon2, []⟩,  -- row 92
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 93
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 94
    ⟨.poseidon2, []⟩,  -- row 95
    ⟨.poseidon2, []⟩,  -- row 96
    ⟨.arithmetic 15, [1, 1]⟩,  -- row 97
    ⟨.poseidon2, []⟩,  -- row 98
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 99
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 100
    ⟨.poseidon2, []⟩,  -- row 101
    ⟨.poseidon2, []⟩,  -- row 102
    ⟨.poseidon2, []⟩,  -- row 103
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 104
    ⟨.baseSum2 59, []⟩,  -- row 105
    ⟨.arithmetic 15, [1, 0]⟩,  -- row 106
    ⟨.poseidon2, []⟩,  -- row 107
    ⟨.poseidon2, []⟩,  -- row 108
    ⟨.poseidon2, []⟩,  -- row 109
    ⟨.arithmetic 15, [1, (-1)]⟩,  -- row 110
    ⟨.arithmetic 15, [1, 0]⟩,  -- row 111
    ⟨.poseidon2, []⟩,  -- row 112
    ⟨.arithmetic 15, [1, 1]⟩,  -- row 113
    ⟨.poseidon2, []⟩,  -- row 114
    ⟨.poseidon2, []⟩,  -- row 115
    ⟨.arithmetic 15, [1, 1]⟩,  -- row 116
    ⟨.poseidon2, []⟩,  -- row 117
    ⟨.poseidon2, []⟩,  -- row 118
    ⟨.arithmetic 15, [1, 1]⟩,  -- row 119
    ⟨.poseidon2, []⟩  -- row 120
  ]
  copies := ((((((leafCircuit.copies0 ++ (leafCircuit.copies1 ++ leafCircuit.copies2)) ++ (leafCircuit.copies3 ++ (leafCircuit.copies4 ++ leafCircuit.copies5))) ++ ((leafCircuit.copies6 ++ (leafCircuit.copies7 ++ leafCircuit.copies8)) ++ ((leafCircuit.copies9 ++ leafCircuit.copies10) ++ (leafCircuit.copies11 ++ leafCircuit.copies12)))) ++ (((leafCircuit.copies13 ++ (leafCircuit.copies14 ++ leafCircuit.copies15)) ++ ((leafCircuit.copies16 ++ leafCircuit.copies17) ++ (leafCircuit.copies18 ++ leafCircuit.copies19))) ++ ((leafCircuit.copies20 ++ (leafCircuit.copies21 ++ leafCircuit.copies22)) ++ ((leafCircuit.copies23 ++ leafCircuit.copies24) ++ (leafCircuit.copies25 ++ leafCircuit.copies26))))) ++ ((((leafCircuit.copies27 ++ (leafCircuit.copies28 ++ leafCircuit.copies29)) ++ (leafCircuit.copies30 ++ (leafCircuit.copies31 ++ leafCircuit.copies32))) ++ ((leafCircuit.copies33 ++ (leafCircuit.copies34 ++ leafCircuit.copies35)) ++ ((leafCircuit.copies36 ++ leafCircuit.copies37) ++ (leafCircuit.copies38 ++ leafCircuit.copies39)))) ++ (((leafCircuit.copies40 ++ (leafCircuit.copies41 ++ leafCircuit.copies42)) ++ ((leafCircuit.copies43 ++ leafCircuit.copies44) ++ (leafCircuit.copies45 ++ leafCircuit.copies46))) ++ ((leafCircuit.copies47 ++ (leafCircuit.copies48 ++ leafCircuit.copies49)) ++ ((leafCircuit.copies50 ++ leafCircuit.copies51) ++ (leafCircuit.copies52 ++ leafCircuit.copies53)))))) ++ (((((leafCircuit.copies54 ++ (leafCircuit.copies55 ++ leafCircuit.copies56)) ++ (leafCircuit.copies57 ++ (leafCircuit.copies58 ++ leafCircuit.copies59))) ++ ((leafCircuit.copies60 ++ (leafCircuit.copies61 ++ leafCircuit.copies62)) ++ ((leafCircuit.copies63 ++ leafCircuit.copies64) ++ (leafCircuit.copies65 ++ leafCircuit.copies66)))) ++ (((leafCircuit.copies67 ++ (leafCircuit.copies68 ++ leafCircuit.copies69)) ++ ((leafCircuit.copies70 ++ leafCircuit.copies71) ++ (leafCircuit.copies72 ++ leafCircuit.copies73))) ++ ((leafCircuit.copies74 ++ (leafCircuit.copies75 ++ leafCircuit.copies76)) ++ ((leafCircuit.copies77 ++ leafCircuit.copies78) ++ (leafCircuit.copies79 ++ leafCircuit.copies80))))) ++ ((((leafCircuit.copies81 ++ (leafCircuit.copies82 ++ leafCircuit.copies83)) ++ (leafCircuit.copies84 ++ (leafCircuit.copies85 ++ leafCircuit.copies86))) ++ ((leafCircuit.copies87 ++ (leafCircuit.copies88 ++ leafCircuit.copies89)) ++ ((leafCircuit.copies90 ++ leafCircuit.copies91) ++ (leafCircuit.copies92 ++ leafCircuit.copies93)))) ++ (((leafCircuit.copies94 ++ (leafCircuit.copies95 ++ leafCircuit.copies96)) ++ ((leafCircuit.copies97 ++ leafCircuit.copies98) ++ (leafCircuit.copies99 ++ leafCircuit.copies100))) ++ ((leafCircuit.copies101 ++ (leafCircuit.copies102 ++ leafCircuit.copies103)) ++ ((leafCircuit.copies104 ++ leafCircuit.copies105) ++ (leafCircuit.copies106 ++ leafCircuit.copies107)))))))
  constants := [
    (.virt 13, 0),
    (.virt 384, 1836216183),
    (.virt 385, 1701605224),
    (.virt 386, 1),
    (.virt 387, 576460752303423488 /- canonical u64; faithful only at p = goldilocks -/),
    (.virt 396, 1819635326),
    (.virt 397, 2120640876)
  ]
  publicInputs := [
    .virt 0,
    .virt 317,
    .virt 318,
    .virt 319,
    .virt 320,
    .virt 335,
    .virt 336,
    .virt 337,
    .virt 338,
    .virt 343,
    .virt 7
  ]

/-- Named targets `secret`. -/
def leafCircuit.secret : Fin 4 → Target :=
  ![.virt 321, .virt 322, .virt 323, .virt 324]

/-- Named targets `transfer_count`. -/
def leafCircuit.transfer_count : Fin 2 → Target :=
  ![.virt 325, .virt 326]

/-- Named targets `to_account`. -/
def leafCircuit.to_account : Fin 4 → Target :=
  ![.virt 1, .virt 2, .virt 3, .virt 4]

/-- Named targets `account_id`. -/
def leafCircuit.account_id : Fin 4 → Target :=
  ![.virt 327, .virt 328, .virt 329, .virt 330]

/-- Named targets `root_hash`. -/
def leafCircuit.root_hash : Fin 4 → Target :=
  ![.virt 8, .virt 9, .virt 10, .virt 11]

/-- Named targets `active`. -/
def leafCircuit.active : Fin 16 → Target :=
  ![.virt 12, .virt 14, .virt 15, .virt 16, .virt 17, .virt 18, .virt 19, .virt 20, .virt 21, .virt 22, .virt 23, .virt 24, .virt 25, .virt 26, .virt 27, .virt 28]

/-- Named targets `pos_bits`. -/
def leafCircuit.pos_bits : Fin 32 → Target :=
  ![.virt 285, .virt 286, .virt 287, .virt 288, .virt 289, .virt 290, .virt 291, .virt 292, .virt 293, .virt 294, .virt 295, .virt 296, .virt 297, .virt 298, .virt 299, .virt 300, .virt 301, .virt 302, .virt 303, .virt 304, .virt 305, .virt 306, .virt 307, .virt 308, .virt 309, .virt 310, .virt 311, .virt 312, .virt 313, .virt 314, .virt 315, .virt 316]

/-- Named targets `children_0`. -/
def leafCircuit.children_0 : Fin 16 → Target :=
  ![.virt 29, .virt 30, .virt 31, .virt 32, .virt 33, .virt 34, .virt 35, .virt 36, .virt 37, .virt 38, .virt 39, .virt 40, .virt 41, .virt 42, .virt 43, .virt 44]

/-- Named targets `children_1`. -/
def leafCircuit.children_1 : Fin 16 → Target :=
  ![.virt 45, .virt 46, .virt 47, .virt 48, .virt 49, .virt 50, .virt 51, .virt 52, .virt 53, .virt 54, .virt 55, .virt 56, .virt 57, .virt 58, .virt 59, .virt 60]

/-- Named targets `children_2`. -/
def leafCircuit.children_2 : Fin 16 → Target :=
  ![.virt 61, .virt 62, .virt 63, .virt 64, .virt 65, .virt 66, .virt 67, .virt 68, .virt 69, .virt 70, .virt 71, .virt 72, .virt 73, .virt 74, .virt 75, .virt 76]

/-- Named targets `children_3`. -/
def leafCircuit.children_3 : Fin 16 → Target :=
  ![.virt 77, .virt 78, .virt 79, .virt 80, .virt 81, .virt 82, .virt 83, .virt 84, .virt 85, .virt 86, .virt 87, .virt 88, .virt 89, .virt 90, .virt 91, .virt 92]

/-- Named targets `children_4`. -/
def leafCircuit.children_4 : Fin 16 → Target :=
  ![.virt 93, .virt 94, .virt 95, .virt 96, .virt 97, .virt 98, .virt 99, .virt 100, .virt 101, .virt 102, .virt 103, .virt 104, .virt 105, .virt 106, .virt 107, .virt 108]

/-- Named targets `children_5`. -/
def leafCircuit.children_5 : Fin 16 → Target :=
  ![.virt 109, .virt 110, .virt 111, .virt 112, .virt 113, .virt 114, .virt 115, .virt 116, .virt 117, .virt 118, .virt 119, .virt 120, .virt 121, .virt 122, .virt 123, .virt 124]

/-- Named targets `children_6`. -/
def leafCircuit.children_6 : Fin 16 → Target :=
  ![.virt 125, .virt 126, .virt 127, .virt 128, .virt 129, .virt 130, .virt 131, .virt 132, .virt 133, .virt 134, .virt 135, .virt 136, .virt 137, .virt 138, .virt 139, .virt 140]

/-- Named targets `children_7`. -/
def leafCircuit.children_7 : Fin 16 → Target :=
  ![.virt 141, .virt 142, .virt 143, .virt 144, .virt 145, .virt 146, .virt 147, .virt 148, .virt 149, .virt 150, .virt 151, .virt 152, .virt 153, .virt 154, .virt 155, .virt 156]

/-- Named targets `children_8`. -/
def leafCircuit.children_8 : Fin 16 → Target :=
  ![.virt 157, .virt 158, .virt 159, .virt 160, .virt 161, .virt 162, .virt 163, .virt 164, .virt 165, .virt 166, .virt 167, .virt 168, .virt 169, .virt 170, .virt 171, .virt 172]

/-- Named targets `children_9`. -/
def leafCircuit.children_9 : Fin 16 → Target :=
  ![.virt 173, .virt 174, .virt 175, .virt 176, .virt 177, .virt 178, .virt 179, .virt 180, .virt 181, .virt 182, .virt 183, .virt 184, .virt 185, .virt 186, .virt 187, .virt 188]

/-- Named targets `children_10`. -/
def leafCircuit.children_10 : Fin 16 → Target :=
  ![.virt 189, .virt 190, .virt 191, .virt 192, .virt 193, .virt 194, .virt 195, .virt 196, .virt 197, .virt 198, .virt 199, .virt 200, .virt 201, .virt 202, .virt 203, .virt 204]

/-- Named targets `children_11`. -/
def leafCircuit.children_11 : Fin 16 → Target :=
  ![.virt 205, .virt 206, .virt 207, .virt 208, .virt 209, .virt 210, .virt 211, .virt 212, .virt 213, .virt 214, .virt 215, .virt 216, .virt 217, .virt 218, .virt 219, .virt 220]

/-- Named targets `children_12`. -/
def leafCircuit.children_12 : Fin 16 → Target :=
  ![.virt 221, .virt 222, .virt 223, .virt 224, .virt 225, .virt 226, .virt 227, .virt 228, .virt 229, .virt 230, .virt 231, .virt 232, .virt 233, .virt 234, .virt 235, .virt 236]

/-- Named targets `children_13`. -/
def leafCircuit.children_13 : Fin 16 → Target :=
  ![.virt 237, .virt 238, .virt 239, .virt 240, .virt 241, .virt 242, .virt 243, .virt 244, .virt 245, .virt 246, .virt 247, .virt 248, .virt 249, .virt 250, .virt 251, .virt 252]

/-- Named targets `children_14`. -/
def leafCircuit.children_14 : Fin 16 → Target :=
  ![.virt 253, .virt 254, .virt 255, .virt 256, .virt 257, .virt 258, .virt 259, .virt 260, .virt 261, .virt 262, .virt 263, .virt 264, .virt 265, .virt 266, .virt 267, .virt 268]

/-- Named targets `children_15`. -/
def leafCircuit.children_15 : Fin 16 → Target :=
  ![.virt 269, .virt 270, .virt 271, .virt 272, .virt 273, .virt 274, .virt 275, .virt 276, .virt 277, .virt 278, .virt 279, .virt 280, .virt 281, .virt 282, .virt 283, .virt 284]

/-- Named targets `header_parent_hash`. -/
def leafCircuit.header_parent_hash : Fin 4 → Target :=
  ![.virt 339, .virt 340, .virt 341, .virt 342]

/-- Named targets `header_state_root`. -/
def leafCircuit.header_state_root : Fin 4 → Target :=
  ![.virt 344, .virt 345, .virt 346, .virt 347]

/-- Named targets `header_extrinsics_root`. -/
def leafCircuit.header_extrinsics_root : Fin 4 → Target :=
  ![.virt 348, .virt 349, .virt 350, .virt 351]

/-- Named targets `header_zk_tree_root`. -/
def leafCircuit.header_zk_tree_root : Fin 4 → Target :=
  ![.virt 352, .virt 353, .virt 354, .virt 355]

/-- Named targets `header_digest`. -/
def leafCircuit.header_digest : Fin 28 → Target :=
  ![.virt 356, .virt 357, .virt 358, .virt 359, .virt 360, .virt 361, .virt 362, .virt 363, .virt 364, .virt 365, .virt 366, .virt 367, .virt 368, .virt 369, .virt 370, .virt 371, .virt 372, .virt 373, .virt 374, .virt 375, .virt 376, .virt 377, .virt 378, .virt 379, .virt 380, .virt 381, .virt 382, .virt 383]

/-- The `verify_proof` gadgets the rows above do not contain: the child circuit's trace
    name and the targets carrying its public inputs (`Recursive.children`). -/
noncomputable def leafCircuit.verifiers : List (String × List Target) :=
  []

theorem leafCircuit_copies0 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 12) = a (.wire 0 0) ∧ a (.virt 12) = a (.wire 0 1) ∧ a (.virt 12) = a (.wire 0 2) ∧ a (.wire 0 3) = a (.virt 13) ∧ a (.virt 14) = a (.wire 0 4) ∧ a (.virt 14) = a (.wire 0 5) ∧ a (.virt 14) = a (.wire 0 6) ∧ a (.wire 0 7) = a (.virt 13) ∧ a (.virt 15) = a (.wire 0 8) ∧ a (.virt 15) = a (.wire 0 9) ∧ a (.virt 15) = a (.wire 0 10) ∧ a (.wire 0 11) = a (.virt 13) ∧ a (.virt 16) = a (.wire 0 12) ∧ a (.virt 16) = a (.wire 0 13) ∧ a (.virt 16) = a (.wire 0 14) ∧ a (.wire 0 15) = a (.virt 13) ∧ a (.virt 17) = a (.wire 0 16) ∧ a (.virt 17) = a (.wire 0 17) ∧ a (.virt 17) = a (.wire 0 18) ∧ a (.wire 0 19) = a (.virt 13) ∧ a (.virt 18) = a (.wire 0 20) ∧ a (.virt 18) = a (.wire 0 21) ∧ a (.virt 18) = a (.wire 0 22) ∧ a (.wire 0 23) = a (.virt 13) ∧ a (.virt 19) = a (.wire 0 24) ∧ a (.virt 19) = a (.wire 0 25) ∧ a (.virt 19) = a (.wire 0 26) ∧ a (.wire 0 27) = a (.virt 13) ∧ a (.virt 20) = a (.wire 0 28) ∧ a (.virt 20) = a (.wire 0 29) ∧ a (.virt 20) = a (.wire 0 30) ∧ a (.wire 0 31) = a (.virt 13) := by
  have hc : ∀ q ∈ leafCircuit.copies0, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies0, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies1 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 21) = a (.wire 0 32) ∧ a (.virt 21) = a (.wire 0 33) ∧ a (.virt 21) = a (.wire 0 34) ∧ a (.wire 0 35) = a (.virt 13) ∧ a (.virt 22) = a (.wire 0 36) ∧ a (.virt 22) = a (.wire 0 37) ∧ a (.virt 22) = a (.wire 0 38) ∧ a (.wire 0 39) = a (.virt 13) ∧ a (.virt 23) = a (.wire 0 40) ∧ a (.virt 23) = a (.wire 0 41) ∧ a (.virt 23) = a (.wire 0 42) ∧ a (.wire 0 43) = a (.virt 13) ∧ a (.virt 24) = a (.wire 0 44) ∧ a (.virt 24) = a (.wire 0 45) ∧ a (.virt 24) = a (.wire 0 46) ∧ a (.wire 0 47) = a (.virt 13) ∧ a (.virt 25) = a (.wire 0 48) ∧ a (.virt 25) = a (.wire 0 49) ∧ a (.virt 25) = a (.wire 0 50) ∧ a (.wire 0 51) = a (.virt 13) ∧ a (.virt 26) = a (.wire 0 52) ∧ a (.virt 26) = a (.wire 0 53) ∧ a (.virt 26) = a (.wire 0 54) ∧ a (.wire 0 55) = a (.virt 13) ∧ a (.virt 27) = a (.wire 0 56) ∧ a (.virt 27) = a (.wire 0 57) ∧ a (.virt 27) = a (.wire 0 58) ∧ a (.wire 0 59) = a (.virt 13) ∧ a (.virt 28) = a (.wire 1 0) ∧ a (.virt 28) = a (.wire 1 1) ∧ a (.virt 28) = a (.wire 1 2) ∧ a (.wire 1 3) = a (.virt 13) := by
  have hc : ∀ q ∈ leafCircuit.copies1, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies1, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies2 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 285) = a (.wire 1 4) ∧ a (.virt 285) = a (.wire 1 5) ∧ a (.virt 285) = a (.wire 1 6) ∧ a (.wire 1 7) = a (.virt 13) ∧ a (.virt 286) = a (.wire 1 8) ∧ a (.virt 286) = a (.wire 1 9) ∧ a (.virt 286) = a (.wire 1 10) ∧ a (.wire 1 11) = a (.virt 13) ∧ a (.virt 287) = a (.wire 1 12) ∧ a (.virt 287) = a (.wire 1 13) ∧ a (.virt 287) = a (.wire 1 14) ∧ a (.wire 1 15) = a (.virt 13) ∧ a (.virt 288) = a (.wire 1 16) ∧ a (.virt 288) = a (.wire 1 17) ∧ a (.virt 288) = a (.wire 1 18) ∧ a (.wire 1 19) = a (.virt 13) ∧ a (.virt 289) = a (.wire 1 20) ∧ a (.virt 289) = a (.wire 1 21) ∧ a (.virt 289) = a (.wire 1 22) ∧ a (.wire 1 23) = a (.virt 13) ∧ a (.virt 290) = a (.wire 1 24) ∧ a (.virt 290) = a (.wire 1 25) ∧ a (.virt 290) = a (.wire 1 26) ∧ a (.wire 1 27) = a (.virt 13) ∧ a (.virt 291) = a (.wire 1 28) ∧ a (.virt 291) = a (.wire 1 29) ∧ a (.virt 291) = a (.wire 1 30) ∧ a (.wire 1 31) = a (.virt 13) ∧ a (.virt 292) = a (.wire 1 32) ∧ a (.virt 292) = a (.wire 1 33) ∧ a (.virt 292) = a (.wire 1 34) ∧ a (.wire 1 35) = a (.virt 13) := by
  have hc : ∀ q ∈ leafCircuit.copies2, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies2, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies3 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 293) = a (.wire 1 36) ∧ a (.virt 293) = a (.wire 1 37) ∧ a (.virt 293) = a (.wire 1 38) ∧ a (.wire 1 39) = a (.virt 13) ∧ a (.virt 294) = a (.wire 1 40) ∧ a (.virt 294) = a (.wire 1 41) ∧ a (.virt 294) = a (.wire 1 42) ∧ a (.wire 1 43) = a (.virt 13) ∧ a (.virt 295) = a (.wire 1 44) ∧ a (.virt 295) = a (.wire 1 45) ∧ a (.virt 295) = a (.wire 1 46) ∧ a (.wire 1 47) = a (.virt 13) ∧ a (.virt 296) = a (.wire 1 48) ∧ a (.virt 296) = a (.wire 1 49) ∧ a (.virt 296) = a (.wire 1 50) ∧ a (.wire 1 51) = a (.virt 13) ∧ a (.virt 297) = a (.wire 1 52) ∧ a (.virt 297) = a (.wire 1 53) ∧ a (.virt 297) = a (.wire 1 54) ∧ a (.wire 1 55) = a (.virt 13) ∧ a (.virt 298) = a (.wire 1 56) ∧ a (.virt 298) = a (.wire 1 57) ∧ a (.virt 298) = a (.wire 1 58) ∧ a (.wire 1 59) = a (.virt 13) ∧ a (.virt 299) = a (.wire 2 0) ∧ a (.virt 299) = a (.wire 2 1) ∧ a (.virt 299) = a (.wire 2 2) ∧ a (.wire 2 3) = a (.virt 13) ∧ a (.virt 300) = a (.wire 2 4) ∧ a (.virt 300) = a (.wire 2 5) ∧ a (.virt 300) = a (.wire 2 6) ∧ a (.wire 2 7) = a (.virt 13) := by
  have hc : ∀ q ∈ leafCircuit.copies3, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies3, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies4 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 301) = a (.wire 2 8) ∧ a (.virt 301) = a (.wire 2 9) ∧ a (.virt 301) = a (.wire 2 10) ∧ a (.wire 2 11) = a (.virt 13) ∧ a (.virt 302) = a (.wire 2 12) ∧ a (.virt 302) = a (.wire 2 13) ∧ a (.virt 302) = a (.wire 2 14) ∧ a (.wire 2 15) = a (.virt 13) ∧ a (.virt 303) = a (.wire 2 16) ∧ a (.virt 303) = a (.wire 2 17) ∧ a (.virt 303) = a (.wire 2 18) ∧ a (.wire 2 19) = a (.virt 13) ∧ a (.virt 304) = a (.wire 2 20) ∧ a (.virt 304) = a (.wire 2 21) ∧ a (.virt 304) = a (.wire 2 22) ∧ a (.wire 2 23) = a (.virt 13) ∧ a (.virt 305) = a (.wire 2 24) ∧ a (.virt 305) = a (.wire 2 25) ∧ a (.virt 305) = a (.wire 2 26) ∧ a (.wire 2 27) = a (.virt 13) ∧ a (.virt 306) = a (.wire 2 28) ∧ a (.virt 306) = a (.wire 2 29) ∧ a (.virt 306) = a (.wire 2 30) ∧ a (.wire 2 31) = a (.virt 13) ∧ a (.virt 307) = a (.wire 2 32) ∧ a (.virt 307) = a (.wire 2 33) ∧ a (.virt 307) = a (.wire 2 34) ∧ a (.wire 2 35) = a (.virt 13) ∧ a (.virt 308) = a (.wire 2 36) ∧ a (.virt 308) = a (.wire 2 37) ∧ a (.virt 308) = a (.wire 2 38) ∧ a (.wire 2 39) = a (.virt 13) := by
  have hc : ∀ q ∈ leafCircuit.copies4, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies4, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies5 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 309) = a (.wire 2 40) ∧ a (.virt 309) = a (.wire 2 41) ∧ a (.virt 309) = a (.wire 2 42) ∧ a (.wire 2 43) = a (.virt 13) ∧ a (.virt 310) = a (.wire 2 44) ∧ a (.virt 310) = a (.wire 2 45) ∧ a (.virt 310) = a (.wire 2 46) ∧ a (.wire 2 47) = a (.virt 13) ∧ a (.virt 311) = a (.wire 2 48) ∧ a (.virt 311) = a (.wire 2 49) ∧ a (.virt 311) = a (.wire 2 50) ∧ a (.wire 2 51) = a (.virt 13) ∧ a (.virt 312) = a (.wire 2 52) ∧ a (.virt 312) = a (.wire 2 53) ∧ a (.virt 312) = a (.wire 2 54) ∧ a (.wire 2 55) = a (.virt 13) ∧ a (.virt 313) = a (.wire 2 56) ∧ a (.virt 313) = a (.wire 2 57) ∧ a (.virt 313) = a (.wire 2 58) ∧ a (.wire 2 59) = a (.virt 13) ∧ a (.virt 314) = a (.wire 3 0) ∧ a (.virt 314) = a (.wire 3 1) ∧ a (.virt 314) = a (.wire 3 2) ∧ a (.wire 3 3) = a (.virt 13) ∧ a (.virt 315) = a (.wire 3 4) ∧ a (.virt 315) = a (.wire 3 5) ∧ a (.virt 315) = a (.wire 3 6) ∧ a (.wire 3 7) = a (.virt 13) ∧ a (.virt 316) = a (.wire 3 8) ∧ a (.virt 316) = a (.wire 3 9) ∧ a (.virt 316) = a (.wire 3 10) ∧ a (.wire 3 11) = a (.virt 13) := by
  have hc : ∀ q ∈ leafCircuit.copies5, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies5, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies6 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 384) = a (.wire 4 0) ∧ a (.virt 385) = a (.wire 4 1) ∧ a (.virt 386) = a (.wire 4 2) ∧ a (.virt 331) = a (.wire 4 3) ∧ a (.virt 332) = a (.wire 4 4) ∧ a (.virt 333) = a (.wire 4 5) ∧ a (.virt 334) = a (.wire 4 6) ∧ a (.virt 386) = a (.wire 4 7) ∧ a (.virt 13) = a (.wire 4 8) ∧ a (.virt 13) = a (.wire 4 9) ∧ a (.virt 13) = a (.wire 4 10) ∧ a (.virt 13) = a (.wire 4 11) ∧ a (.wire 4 12) = a (.wire 5 0) ∧ a (.wire 4 13) = a (.wire 5 1) ∧ a (.wire 4 14) = a (.wire 5 2) ∧ a (.wire 4 15) = a (.wire 5 3) ∧ a (.virt 386) = a (.wire 5 4) ∧ a (.virt 13) = a (.wire 5 5) ∧ a (.virt 13) = a (.wire 5 6) ∧ a (.virt 13) = a (.wire 5 7) ∧ a (.virt 13) = a (.wire 5 8) ∧ a (.virt 13) = a (.wire 5 9) ∧ a (.virt 13) = a (.wire 5 10) ∧ a (.virt 13) = a (.wire 5 11) ∧ a (.wire 5 12) = a (.virt 327) ∧ a (.wire 5 13) = a (.virt 328) ∧ a (.wire 5 14) = a (.virt 329) ∧ a (.wire 5 15) = a (.virt 330) ∧ a (.wire 6 33) = a (.virt 13) ∧ a (.wire 6 34) = a (.virt 13) ∧ a (.wire 6 35) = a (.virt 13) ∧ a (.wire 6 36) = a (.virt 13) := by
  have hc : ∀ q ∈ leafCircuit.copies6, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies6, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies7 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 6 37) = a (.virt 13) ∧ a (.wire 6 38) = a (.virt 13) ∧ a (.wire 6 39) = a (.virt 13) ∧ a (.wire 6 40) = a (.virt 13) ∧ a (.wire 6 41) = a (.virt 13) ∧ a (.wire 6 42) = a (.virt 13) ∧ a (.wire 6 43) = a (.virt 13) ∧ a (.wire 6 44) = a (.virt 13) ∧ a (.wire 6 45) = a (.virt 13) ∧ a (.wire 6 46) = a (.virt 13) ∧ a (.wire 6 47) = a (.virt 13) ∧ a (.wire 6 48) = a (.virt 13) ∧ a (.wire 6 49) = a (.virt 13) ∧ a (.wire 6 50) = a (.virt 13) ∧ a (.wire 6 51) = a (.virt 13) ∧ a (.wire 6 52) = a (.virt 13) ∧ a (.wire 6 53) = a (.virt 13) ∧ a (.wire 6 54) = a (.virt 13) ∧ a (.wire 6 55) = a (.virt 13) ∧ a (.wire 6 56) = a (.virt 13) ∧ a (.wire 6 57) = a (.virt 13) ∧ a (.wire 6 58) = a (.virt 13) ∧ a (.wire 6 59) = a (.virt 13) ∧ a (.wire 6 0) = a (.virt 5) ∧ a (.wire 7 33) = a (.virt 13) ∧ a (.wire 7 34) = a (.virt 13) ∧ a (.wire 7 35) = a (.virt 13) ∧ a (.wire 7 36) = a (.virt 13) ∧ a (.wire 7 37) = a (.virt 13) ∧ a (.wire 7 38) = a (.virt 13) ∧ a (.wire 7 39) = a (.virt 13) ∧ a (.wire 7 40) = a (.virt 13) := by
  have hc : ∀ q ∈ leafCircuit.copies7, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies7, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies8 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 7 41) = a (.virt 13) ∧ a (.wire 7 42) = a (.virt 13) ∧ a (.wire 7 43) = a (.virt 13) ∧ a (.wire 7 44) = a (.virt 13) ∧ a (.wire 7 45) = a (.virt 13) ∧ a (.wire 7 46) = a (.virt 13) ∧ a (.wire 7 47) = a (.virt 13) ∧ a (.wire 7 48) = a (.virt 13) ∧ a (.wire 7 49) = a (.virt 13) ∧ a (.wire 7 50) = a (.virt 13) ∧ a (.wire 7 51) = a (.virt 13) ∧ a (.wire 7 52) = a (.virt 13) ∧ a (.wire 7 53) = a (.virt 13) ∧ a (.wire 7 54) = a (.virt 13) ∧ a (.wire 7 55) = a (.virt 13) ∧ a (.wire 7 56) = a (.virt 13) ∧ a (.wire 7 57) = a (.virt 13) ∧ a (.wire 7 58) = a (.virt 13) ∧ a (.wire 7 59) = a (.virt 13) ∧ a (.wire 7 0) = a (.virt 6) ∧ a (.wire 8 33) = a (.virt 13) ∧ a (.wire 8 34) = a (.virt 13) ∧ a (.wire 8 35) = a (.virt 13) ∧ a (.wire 8 36) = a (.virt 13) ∧ a (.wire 8 37) = a (.virt 13) ∧ a (.wire 8 38) = a (.virt 13) ∧ a (.wire 8 39) = a (.virt 13) ∧ a (.wire 8 40) = a (.virt 13) ∧ a (.wire 8 41) = a (.virt 13) ∧ a (.wire 8 42) = a (.virt 13) ∧ a (.wire 8 43) = a (.virt 13) ∧ a (.wire 8 44) = a (.virt 13) := by
  have hc : ∀ q ∈ leafCircuit.copies8, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies8, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies9 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 8 45) = a (.virt 13) ∧ a (.wire 8 46) = a (.virt 13) ∧ a (.wire 8 47) = a (.virt 13) ∧ a (.wire 8 48) = a (.virt 13) ∧ a (.wire 8 49) = a (.virt 13) ∧ a (.wire 8 50) = a (.virt 13) ∧ a (.wire 8 51) = a (.virt 13) ∧ a (.wire 8 52) = a (.virt 13) ∧ a (.wire 8 53) = a (.virt 13) ∧ a (.wire 8 54) = a (.virt 13) ∧ a (.wire 8 55) = a (.virt 13) ∧ a (.wire 8 56) = a (.virt 13) ∧ a (.wire 8 57) = a (.virt 13) ∧ a (.wire 8 58) = a (.virt 13) ∧ a (.wire 8 59) = a (.virt 13) ∧ a (.wire 8 0) = a (.virt 0) ∧ a (.wire 9 33) = a (.virt 13) ∧ a (.wire 9 34) = a (.virt 13) ∧ a (.wire 9 35) = a (.virt 13) ∧ a (.wire 9 36) = a (.virt 13) ∧ a (.wire 9 37) = a (.virt 13) ∧ a (.wire 9 38) = a (.virt 13) ∧ a (.wire 9 39) = a (.virt 13) ∧ a (.wire 9 40) = a (.virt 13) ∧ a (.wire 9 41) = a (.virt 13) ∧ a (.wire 9 42) = a (.virt 13) ∧ a (.wire 9 43) = a (.virt 13) ∧ a (.wire 9 44) = a (.virt 13) ∧ a (.wire 9 45) = a (.virt 13) ∧ a (.wire 9 46) = a (.virt 13) ∧ a (.wire 9 47) = a (.virt 13) ∧ a (.wire 9 48) = a (.virt 13) := by
  have hc : ∀ q ∈ leafCircuit.copies9, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies9, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies10 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 9 49) = a (.virt 13) ∧ a (.wire 9 50) = a (.virt 13) ∧ a (.wire 9 51) = a (.virt 13) ∧ a (.wire 9 52) = a (.virt 13) ∧ a (.wire 9 53) = a (.virt 13) ∧ a (.wire 9 54) = a (.virt 13) ∧ a (.wire 9 55) = a (.virt 13) ∧ a (.wire 9 56) = a (.virt 13) ∧ a (.wire 9 57) = a (.virt 13) ∧ a (.wire 9 58) = a (.virt 13) ∧ a (.wire 9 59) = a (.virt 13) ∧ a (.wire 9 0) = a (.virt 7) ∧ a (.virt 1) = a (.wire 10 0) ∧ a (.virt 2) = a (.wire 10 1) ∧ a (.virt 3) = a (.wire 10 2) ∧ a (.virt 4) = a (.wire 10 3) ∧ a (.virt 5) = a (.wire 10 4) ∧ a (.virt 6) = a (.wire 10 5) ∧ a (.virt 0) = a (.wire 10 6) ∧ a (.virt 7) = a (.wire 10 7) ∧ a (.virt 13) = a (.wire 10 8) ∧ a (.virt 13) = a (.wire 10 9) ∧ a (.virt 13) = a (.wire 10 10) ∧ a (.virt 13) = a (.wire 10 11) ∧ a (.wire 10 12) = a (.wire 11 0) ∧ a (.virt 386) = a (.wire 11 1) ∧ a (.virt 386) = a (.wire 11 2) ∧ a (.wire 11 3) = a (.wire 12 0) ∧ a (.wire 10 13) = a (.wire 12 1) ∧ a (.wire 10 14) = a (.wire 12 2) ∧ a (.wire 10 15) = a (.wire 12 3) ∧ a (.wire 10 16) = a (.wire 12 4) := by
  have hc : ∀ q ∈ leafCircuit.copies10, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies10, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies11 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 10 17) = a (.wire 12 5) ∧ a (.wire 10 18) = a (.wire 12 6) ∧ a (.wire 10 19) = a (.wire 12 7) ∧ a (.wire 10 20) = a (.wire 12 8) ∧ a (.wire 10 21) = a (.wire 12 9) ∧ a (.wire 10 22) = a (.wire 12 10) ∧ a (.wire 10 23) = a (.wire 12 11) ∧ a (.virt 12) = a (.wire 13 0) ∧ a (.virt 14) = a (.wire 13 1) ∧ a (.virt 12) = a (.wire 13 2) ∧ a (.wire 13 3) = a (.virt 14) ∧ a (.virt 14) = a (.wire 13 4) ∧ a (.virt 15) = a (.wire 13 5) ∧ a (.virt 14) = a (.wire 13 6) ∧ a (.wire 13 7) = a (.virt 15) ∧ a (.virt 15) = a (.wire 13 8) ∧ a (.virt 16) = a (.wire 13 9) ∧ a (.virt 15) = a (.wire 13 10) ∧ a (.wire 13 11) = a (.virt 16) ∧ a (.virt 16) = a (.wire 13 12) ∧ a (.virt 17) = a (.wire 13 13) ∧ a (.virt 16) = a (.wire 13 14) ∧ a (.wire 13 15) = a (.virt 17) ∧ a (.virt 17) = a (.wire 13 16) ∧ a (.virt 18) = a (.wire 13 17) ∧ a (.virt 17) = a (.wire 13 18) ∧ a (.wire 13 19) = a (.virt 18) ∧ a (.virt 18) = a (.wire 13 20) ∧ a (.virt 19) = a (.wire 13 21) ∧ a (.virt 18) = a (.wire 13 22) ∧ a (.wire 13 23) = a (.virt 19) ∧ a (.virt 19) = a (.wire 13 24) := by
  have hc : ∀ q ∈ leafCircuit.copies11, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies11, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies12 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 20) = a (.wire 13 25) ∧ a (.virt 19) = a (.wire 13 26) ∧ a (.wire 13 27) = a (.virt 20) ∧ a (.virt 20) = a (.wire 13 28) ∧ a (.virt 21) = a (.wire 13 29) ∧ a (.virt 20) = a (.wire 13 30) ∧ a (.wire 13 31) = a (.virt 21) ∧ a (.virt 21) = a (.wire 13 32) ∧ a (.virt 22) = a (.wire 13 33) ∧ a (.virt 21) = a (.wire 13 34) ∧ a (.wire 13 35) = a (.virt 22) ∧ a (.virt 22) = a (.wire 13 36) ∧ a (.virt 23) = a (.wire 13 37) ∧ a (.virt 22) = a (.wire 13 38) ∧ a (.wire 13 39) = a (.virt 23) ∧ a (.virt 23) = a (.wire 13 40) ∧ a (.virt 24) = a (.wire 13 41) ∧ a (.virt 23) = a (.wire 13 42) ∧ a (.wire 13 43) = a (.virt 24) ∧ a (.virt 24) = a (.wire 13 44) ∧ a (.virt 25) = a (.wire 13 45) ∧ a (.virt 24) = a (.wire 13 46) ∧ a (.wire 13 47) = a (.virt 25) ∧ a (.virt 25) = a (.wire 13 48) ∧ a (.virt 26) = a (.wire 13 49) ∧ a (.virt 25) = a (.wire 13 50) ∧ a (.wire 13 51) = a (.virt 26) ∧ a (.virt 26) = a (.wire 13 52) ∧ a (.virt 27) = a (.wire 13 53) ∧ a (.virt 26) = a (.wire 13 54) ∧ a (.wire 13 55) = a (.virt 27) ∧ a (.virt 27) = a (.wire 13 56) := by
  have hc : ∀ q ∈ leafCircuit.copies12, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies12, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies13 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 28) = a (.wire 13 57) ∧ a (.virt 27) = a (.wire 13 58) ∧ a (.wire 13 59) = a (.virt 28) ∧ a (.virt 285) = a (.wire 3 12) ∧ a (.virt 29) = a (.wire 3 13) ∧ a (.virt 29) = a (.wire 3 14) ∧ a (.virt 285) = a (.wire 3 16) ∧ a (.virt 33) = a (.wire 3 17) ∧ a (.wire 3 15) = a (.wire 3 18) ∧ a (.virt 285) = a (.wire 3 20) ∧ a (.virt 37) = a (.wire 3 21) ∧ a (.virt 37) = a (.wire 3 22) ∧ a (.virt 285) = a (.wire 3 24) ∧ a (.virt 41) = a (.wire 3 25) ∧ a (.wire 3 23) = a (.wire 3 26) ∧ a (.virt 286) = a (.wire 3 28) ∧ a (.wire 3 19) = a (.wire 3 29) ∧ a (.wire 3 19) = a (.wire 3 30) ∧ a (.virt 286) = a (.wire 3 32) ∧ a (.wire 3 27) = a (.wire 3 33) ∧ a (.wire 3 31) = a (.wire 3 34) ∧ a (.wire 3 35) = a (.wire 12 12) ∧ a (.virt 285) = a (.wire 3 36) ∧ a (.virt 30) = a (.wire 3 37) ∧ a (.virt 30) = a (.wire 3 38) ∧ a (.virt 285) = a (.wire 3 40) ∧ a (.virt 34) = a (.wire 3 41) ∧ a (.wire 3 39) = a (.wire 3 42) ∧ a (.virt 285) = a (.wire 3 44) ∧ a (.virt 38) = a (.wire 3 45) ∧ a (.virt 38) = a (.wire 3 46) ∧ a (.virt 285) = a (.wire 3 48) := by
  have hc : ∀ q ∈ leafCircuit.copies13, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies13, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies14 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 42) = a (.wire 3 49) ∧ a (.wire 3 47) = a (.wire 3 50) ∧ a (.virt 286) = a (.wire 3 52) ∧ a (.wire 3 43) = a (.wire 3 53) ∧ a (.wire 3 43) = a (.wire 3 54) ∧ a (.virt 286) = a (.wire 3 56) ∧ a (.wire 3 51) = a (.wire 3 57) ∧ a (.wire 3 55) = a (.wire 3 58) ∧ a (.wire 3 59) = a (.wire 12 13) ∧ a (.virt 285) = a (.wire 14 0) ∧ a (.virt 31) = a (.wire 14 1) ∧ a (.virt 31) = a (.wire 14 2) ∧ a (.virt 285) = a (.wire 14 4) ∧ a (.virt 35) = a (.wire 14 5) ∧ a (.wire 14 3) = a (.wire 14 6) ∧ a (.virt 285) = a (.wire 14 8) ∧ a (.virt 39) = a (.wire 14 9) ∧ a (.virt 39) = a (.wire 14 10) ∧ a (.virt 285) = a (.wire 14 12) ∧ a (.virt 43) = a (.wire 14 13) ∧ a (.wire 14 11) = a (.wire 14 14) ∧ a (.virt 286) = a (.wire 14 16) ∧ a (.wire 14 7) = a (.wire 14 17) ∧ a (.wire 14 7) = a (.wire 14 18) ∧ a (.virt 286) = a (.wire 14 20) ∧ a (.wire 14 15) = a (.wire 14 21) ∧ a (.wire 14 19) = a (.wire 14 22) ∧ a (.wire 14 23) = a (.wire 12 14) ∧ a (.virt 285) = a (.wire 14 24) ∧ a (.virt 32) = a (.wire 14 25) ∧ a (.virt 32) = a (.wire 14 26) ∧ a (.virt 285) = a (.wire 14 28) := by
  have hc : ∀ q ∈ leafCircuit.copies14, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies14, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies15 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 36) = a (.wire 14 29) ∧ a (.wire 14 27) = a (.wire 14 30) ∧ a (.virt 285) = a (.wire 14 32) ∧ a (.virt 40) = a (.wire 14 33) ∧ a (.virt 40) = a (.wire 14 34) ∧ a (.virt 285) = a (.wire 14 36) ∧ a (.virt 44) = a (.wire 14 37) ∧ a (.wire 14 35) = a (.wire 14 38) ∧ a (.virt 286) = a (.wire 14 40) ∧ a (.wire 14 31) = a (.wire 14 41) ∧ a (.wire 14 31) = a (.wire 14 42) ∧ a (.virt 286) = a (.wire 14 44) ∧ a (.wire 14 39) = a (.wire 14 45) ∧ a (.wire 14 43) = a (.wire 14 46) ∧ a (.wire 14 47) = a (.wire 12 15) ∧ a (.virt 29) = a (.wire 15 0) ∧ a (.virt 30) = a (.wire 15 1) ∧ a (.virt 31) = a (.wire 15 2) ∧ a (.virt 32) = a (.wire 15 3) ∧ a (.virt 33) = a (.wire 15 4) ∧ a (.virt 34) = a (.wire 15 5) ∧ a (.virt 35) = a (.wire 15 6) ∧ a (.virt 36) = a (.wire 15 7) ∧ a (.virt 13) = a (.wire 15 8) ∧ a (.virt 13) = a (.wire 15 9) ∧ a (.virt 13) = a (.wire 15 10) ∧ a (.virt 13) = a (.wire 15 11) ∧ a (.wire 15 12) = a (.wire 11 4) ∧ a (.virt 386) = a (.wire 11 5) ∧ a (.virt 37) = a (.wire 11 6) ∧ a (.wire 15 13) = a (.wire 11 8) ∧ a (.virt 386) = a (.wire 11 9) := by
  have hc : ∀ q ∈ leafCircuit.copies15, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies15, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies16 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 38) = a (.wire 11 10) ∧ a (.wire 15 14) = a (.wire 11 12) ∧ a (.virt 386) = a (.wire 11 13) ∧ a (.virt 39) = a (.wire 11 14) ∧ a (.wire 15 15) = a (.wire 11 16) ∧ a (.virt 386) = a (.wire 11 17) ∧ a (.virt 40) = a (.wire 11 18) ∧ a (.wire 15 16) = a (.wire 11 20) ∧ a (.virt 386) = a (.wire 11 21) ∧ a (.virt 41) = a (.wire 11 22) ∧ a (.wire 15 17) = a (.wire 11 24) ∧ a (.virt 386) = a (.wire 11 25) ∧ a (.virt 42) = a (.wire 11 26) ∧ a (.wire 15 18) = a (.wire 11 28) ∧ a (.virt 386) = a (.wire 11 29) ∧ a (.virt 43) = a (.wire 11 30) ∧ a (.wire 15 19) = a (.wire 11 32) ∧ a (.virt 386) = a (.wire 11 33) ∧ a (.virt 44) = a (.wire 11 34) ∧ a (.wire 11 7) = a (.wire 16 0) ∧ a (.wire 11 11) = a (.wire 16 1) ∧ a (.wire 11 15) = a (.wire 16 2) ∧ a (.wire 11 19) = a (.wire 16 3) ∧ a (.wire 11 23) = a (.wire 16 4) ∧ a (.wire 11 27) = a (.wire 16 5) ∧ a (.wire 11 31) = a (.wire 16 6) ∧ a (.wire 11 35) = a (.wire 16 7) ∧ a (.wire 15 20) = a (.wire 16 8) ∧ a (.wire 15 21) = a (.wire 16 9) ∧ a (.wire 15 22) = a (.wire 16 10) ∧ a (.wire 15 23) = a (.wire 16 11) ∧ a (.wire 16 12) = a (.wire 11 36) := by
  have hc : ∀ q ∈ leafCircuit.copies16, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies16, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies17 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 386) = a (.wire 11 37) ∧ a (.virt 386) = a (.wire 11 38) ∧ a (.wire 11 39) = a (.wire 17 0) ∧ a (.wire 16 13) = a (.wire 17 1) ∧ a (.wire 16 14) = a (.wire 17 2) ∧ a (.wire 16 15) = a (.wire 17 3) ∧ a (.wire 16 16) = a (.wire 17 4) ∧ a (.wire 16 17) = a (.wire 17 5) ∧ a (.wire 16 18) = a (.wire 17 6) ∧ a (.wire 16 19) = a (.wire 17 7) ∧ a (.wire 16 20) = a (.wire 17 8) ∧ a (.wire 16 21) = a (.wire 17 9) ∧ a (.wire 16 22) = a (.wire 17 10) ∧ a (.wire 16 23) = a (.wire 17 11) ∧ a (.virt 12) = a (.wire 14 48) ∧ a (.wire 12 12) = a (.wire 14 49) ∧ a (.wire 12 12) = a (.wire 14 50) ∧ a (.virt 12) = a (.wire 14 52) ∧ a (.wire 17 12) = a (.wire 14 53) ∧ a (.wire 14 51) = a (.wire 14 54) ∧ a (.virt 12) = a (.wire 14 56) ∧ a (.wire 12 13) = a (.wire 14 57) ∧ a (.wire 12 13) = a (.wire 14 58) ∧ a (.virt 12) = a (.wire 18 0) ∧ a (.wire 17 13) = a (.wire 18 1) ∧ a (.wire 14 59) = a (.wire 18 2) ∧ a (.virt 12) = a (.wire 18 4) ∧ a (.wire 12 14) = a (.wire 18 5) ∧ a (.wire 12 14) = a (.wire 18 6) ∧ a (.virt 12) = a (.wire 18 8) ∧ a (.wire 17 14) = a (.wire 18 9) ∧ a (.wire 18 7) = a (.wire 18 10) := by
  have hc : ∀ q ∈ leafCircuit.copies17, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies17, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies18 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 12) = a (.wire 18 12) ∧ a (.wire 12 15) = a (.wire 18 13) ∧ a (.wire 12 15) = a (.wire 18 14) ∧ a (.virt 12) = a (.wire 18 16) ∧ a (.wire 17 15) = a (.wire 18 17) ∧ a (.wire 18 15) = a (.wire 18 18) ∧ a (.virt 287) = a (.wire 18 20) ∧ a (.virt 45) = a (.wire 18 21) ∧ a (.virt 45) = a (.wire 18 22) ∧ a (.virt 287) = a (.wire 18 24) ∧ a (.virt 49) = a (.wire 18 25) ∧ a (.wire 18 23) = a (.wire 18 26) ∧ a (.virt 287) = a (.wire 18 28) ∧ a (.virt 53) = a (.wire 18 29) ∧ a (.virt 53) = a (.wire 18 30) ∧ a (.virt 287) = a (.wire 18 32) ∧ a (.virt 57) = a (.wire 18 33) ∧ a (.wire 18 31) = a (.wire 18 34) ∧ a (.virt 288) = a (.wire 18 36) ∧ a (.wire 18 27) = a (.wire 18 37) ∧ a (.wire 18 27) = a (.wire 18 38) ∧ a (.virt 288) = a (.wire 18 40) ∧ a (.wire 18 35) = a (.wire 18 41) ∧ a (.wire 18 39) = a (.wire 18 42) ∧ a (.wire 18 43) = a (.wire 14 55) ∧ a (.virt 287) = a (.wire 18 44) ∧ a (.virt 46) = a (.wire 18 45) ∧ a (.virt 46) = a (.wire 18 46) ∧ a (.virt 287) = a (.wire 18 48) ∧ a (.virt 50) = a (.wire 18 49) ∧ a (.wire 18 47) = a (.wire 18 50) ∧ a (.virt 287) = a (.wire 18 52) := by
  have hc : ∀ q ∈ leafCircuit.copies18, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies18, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies19 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 54) = a (.wire 18 53) ∧ a (.virt 54) = a (.wire 18 54) ∧ a (.virt 287) = a (.wire 18 56) ∧ a (.virt 58) = a (.wire 18 57) ∧ a (.wire 18 55) = a (.wire 18 58) ∧ a (.virt 288) = a (.wire 19 0) ∧ a (.wire 18 51) = a (.wire 19 1) ∧ a (.wire 18 51) = a (.wire 19 2) ∧ a (.virt 288) = a (.wire 19 4) ∧ a (.wire 18 59) = a (.wire 19 5) ∧ a (.wire 19 3) = a (.wire 19 6) ∧ a (.wire 19 7) = a (.wire 18 3) ∧ a (.virt 287) = a (.wire 19 8) ∧ a (.virt 47) = a (.wire 19 9) ∧ a (.virt 47) = a (.wire 19 10) ∧ a (.virt 287) = a (.wire 19 12) ∧ a (.virt 51) = a (.wire 19 13) ∧ a (.wire 19 11) = a (.wire 19 14) ∧ a (.virt 287) = a (.wire 19 16) ∧ a (.virt 55) = a (.wire 19 17) ∧ a (.virt 55) = a (.wire 19 18) ∧ a (.virt 287) = a (.wire 19 20) ∧ a (.virt 59) = a (.wire 19 21) ∧ a (.wire 19 19) = a (.wire 19 22) ∧ a (.virt 288) = a (.wire 19 24) ∧ a (.wire 19 15) = a (.wire 19 25) ∧ a (.wire 19 15) = a (.wire 19 26) ∧ a (.virt 288) = a (.wire 19 28) ∧ a (.wire 19 23) = a (.wire 19 29) ∧ a (.wire 19 27) = a (.wire 19 30) ∧ a (.wire 19 31) = a (.wire 18 11) ∧ a (.virt 287) = a (.wire 19 32) := by
  have hc : ∀ q ∈ leafCircuit.copies19, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies19, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies20 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 48) = a (.wire 19 33) ∧ a (.virt 48) = a (.wire 19 34) ∧ a (.virt 287) = a (.wire 19 36) ∧ a (.virt 52) = a (.wire 19 37) ∧ a (.wire 19 35) = a (.wire 19 38) ∧ a (.virt 287) = a (.wire 19 40) ∧ a (.virt 56) = a (.wire 19 41) ∧ a (.virt 56) = a (.wire 19 42) ∧ a (.virt 287) = a (.wire 19 44) ∧ a (.virt 60) = a (.wire 19 45) ∧ a (.wire 19 43) = a (.wire 19 46) ∧ a (.virt 288) = a (.wire 19 48) ∧ a (.wire 19 39) = a (.wire 19 49) ∧ a (.wire 19 39) = a (.wire 19 50) ∧ a (.virt 288) = a (.wire 19 52) ∧ a (.wire 19 47) = a (.wire 19 53) ∧ a (.wire 19 51) = a (.wire 19 54) ∧ a (.wire 19 55) = a (.wire 18 19) ∧ a (.virt 45) = a (.wire 20 0) ∧ a (.virt 46) = a (.wire 20 1) ∧ a (.virt 47) = a (.wire 20 2) ∧ a (.virt 48) = a (.wire 20 3) ∧ a (.virt 49) = a (.wire 20 4) ∧ a (.virt 50) = a (.wire 20 5) ∧ a (.virt 51) = a (.wire 20 6) ∧ a (.virt 52) = a (.wire 20 7) ∧ a (.virt 13) = a (.wire 20 8) ∧ a (.virt 13) = a (.wire 20 9) ∧ a (.virt 13) = a (.wire 20 10) ∧ a (.virt 13) = a (.wire 20 11) ∧ a (.wire 20 12) = a (.wire 11 40) ∧ a (.virt 386) = a (.wire 11 41) := by
  have hc : ∀ q ∈ leafCircuit.copies20, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies20, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies21 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 53) = a (.wire 11 42) ∧ a (.wire 20 13) = a (.wire 11 44) ∧ a (.virt 386) = a (.wire 11 45) ∧ a (.virt 54) = a (.wire 11 46) ∧ a (.wire 20 14) = a (.wire 11 48) ∧ a (.virt 386) = a (.wire 11 49) ∧ a (.virt 55) = a (.wire 11 50) ∧ a (.wire 20 15) = a (.wire 11 52) ∧ a (.virt 386) = a (.wire 11 53) ∧ a (.virt 56) = a (.wire 11 54) ∧ a (.wire 20 16) = a (.wire 11 56) ∧ a (.virt 386) = a (.wire 11 57) ∧ a (.virt 57) = a (.wire 11 58) ∧ a (.wire 20 17) = a (.wire 21 0) ∧ a (.virt 386) = a (.wire 21 1) ∧ a (.virt 58) = a (.wire 21 2) ∧ a (.wire 20 18) = a (.wire 21 4) ∧ a (.virt 386) = a (.wire 21 5) ∧ a (.virt 59) = a (.wire 21 6) ∧ a (.wire 20 19) = a (.wire 21 8) ∧ a (.virt 386) = a (.wire 21 9) ∧ a (.virt 60) = a (.wire 21 10) ∧ a (.wire 11 43) = a (.wire 22 0) ∧ a (.wire 11 47) = a (.wire 22 1) ∧ a (.wire 11 51) = a (.wire 22 2) ∧ a (.wire 11 55) = a (.wire 22 3) ∧ a (.wire 11 59) = a (.wire 22 4) ∧ a (.wire 21 3) = a (.wire 22 5) ∧ a (.wire 21 7) = a (.wire 22 6) ∧ a (.wire 21 11) = a (.wire 22 7) ∧ a (.wire 20 20) = a (.wire 22 8) ∧ a (.wire 20 21) = a (.wire 22 9) := by
  have hc : ∀ q ∈ leafCircuit.copies21, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies21, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies22 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 20 22) = a (.wire 22 10) ∧ a (.wire 20 23) = a (.wire 22 11) ∧ a (.wire 22 12) = a (.wire 21 12) ∧ a (.virt 386) = a (.wire 21 13) ∧ a (.virt 386) = a (.wire 21 14) ∧ a (.wire 21 15) = a (.wire 23 0) ∧ a (.wire 22 13) = a (.wire 23 1) ∧ a (.wire 22 14) = a (.wire 23 2) ∧ a (.wire 22 15) = a (.wire 23 3) ∧ a (.wire 22 16) = a (.wire 23 4) ∧ a (.wire 22 17) = a (.wire 23 5) ∧ a (.wire 22 18) = a (.wire 23 6) ∧ a (.wire 22 19) = a (.wire 23 7) ∧ a (.wire 22 20) = a (.wire 23 8) ∧ a (.wire 22 21) = a (.wire 23 9) ∧ a (.wire 22 22) = a (.wire 23 10) ∧ a (.wire 22 23) = a (.wire 23 11) ∧ a (.virt 14) = a (.wire 19 56) ∧ a (.wire 14 55) = a (.wire 19 57) ∧ a (.wire 14 55) = a (.wire 19 58) ∧ a (.virt 14) = a (.wire 24 0) ∧ a (.wire 23 12) = a (.wire 24 1) ∧ a (.wire 19 59) = a (.wire 24 2) ∧ a (.virt 14) = a (.wire 24 4) ∧ a (.wire 18 3) = a (.wire 24 5) ∧ a (.wire 18 3) = a (.wire 24 6) ∧ a (.virt 14) = a (.wire 24 8) ∧ a (.wire 23 13) = a (.wire 24 9) ∧ a (.wire 24 7) = a (.wire 24 10) ∧ a (.virt 14) = a (.wire 24 12) ∧ a (.wire 18 11) = a (.wire 24 13) ∧ a (.wire 18 11) = a (.wire 24 14) := by
  have hc : ∀ q ∈ leafCircuit.copies22, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies22, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies23 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 14) = a (.wire 24 16) ∧ a (.wire 23 14) = a (.wire 24 17) ∧ a (.wire 24 15) = a (.wire 24 18) ∧ a (.virt 14) = a (.wire 24 20) ∧ a (.wire 18 19) = a (.wire 24 21) ∧ a (.wire 18 19) = a (.wire 24 22) ∧ a (.virt 14) = a (.wire 24 24) ∧ a (.wire 23 15) = a (.wire 24 25) ∧ a (.wire 24 23) = a (.wire 24 26) ∧ a (.virt 289) = a (.wire 24 28) ∧ a (.virt 61) = a (.wire 24 29) ∧ a (.virt 61) = a (.wire 24 30) ∧ a (.virt 289) = a (.wire 24 32) ∧ a (.virt 65) = a (.wire 24 33) ∧ a (.wire 24 31) = a (.wire 24 34) ∧ a (.virt 289) = a (.wire 24 36) ∧ a (.virt 69) = a (.wire 24 37) ∧ a (.virt 69) = a (.wire 24 38) ∧ a (.virt 289) = a (.wire 24 40) ∧ a (.virt 73) = a (.wire 24 41) ∧ a (.wire 24 39) = a (.wire 24 42) ∧ a (.virt 290) = a (.wire 24 44) ∧ a (.wire 24 35) = a (.wire 24 45) ∧ a (.wire 24 35) = a (.wire 24 46) ∧ a (.virt 290) = a (.wire 24 48) ∧ a (.wire 24 43) = a (.wire 24 49) ∧ a (.wire 24 47) = a (.wire 24 50) ∧ a (.wire 24 51) = a (.wire 24 3) ∧ a (.virt 289) = a (.wire 24 52) ∧ a (.virt 62) = a (.wire 24 53) ∧ a (.virt 62) = a (.wire 24 54) ∧ a (.virt 289) = a (.wire 24 56) := by
  have hc : ∀ q ∈ leafCircuit.copies23, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies23, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies24 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 66) = a (.wire 24 57) ∧ a (.wire 24 55) = a (.wire 24 58) ∧ a (.virt 289) = a (.wire 25 0) ∧ a (.virt 70) = a (.wire 25 1) ∧ a (.virt 70) = a (.wire 25 2) ∧ a (.virt 289) = a (.wire 25 4) ∧ a (.virt 74) = a (.wire 25 5) ∧ a (.wire 25 3) = a (.wire 25 6) ∧ a (.virt 290) = a (.wire 25 8) ∧ a (.wire 24 59) = a (.wire 25 9) ∧ a (.wire 24 59) = a (.wire 25 10) ∧ a (.virt 290) = a (.wire 25 12) ∧ a (.wire 25 7) = a (.wire 25 13) ∧ a (.wire 25 11) = a (.wire 25 14) ∧ a (.wire 25 15) = a (.wire 24 11) ∧ a (.virt 289) = a (.wire 25 16) ∧ a (.virt 63) = a (.wire 25 17) ∧ a (.virt 63) = a (.wire 25 18) ∧ a (.virt 289) = a (.wire 25 20) ∧ a (.virt 67) = a (.wire 25 21) ∧ a (.wire 25 19) = a (.wire 25 22) ∧ a (.virt 289) = a (.wire 25 24) ∧ a (.virt 71) = a (.wire 25 25) ∧ a (.virt 71) = a (.wire 25 26) ∧ a (.virt 289) = a (.wire 25 28) ∧ a (.virt 75) = a (.wire 25 29) ∧ a (.wire 25 27) = a (.wire 25 30) ∧ a (.virt 290) = a (.wire 25 32) ∧ a (.wire 25 23) = a (.wire 25 33) ∧ a (.wire 25 23) = a (.wire 25 34) ∧ a (.virt 290) = a (.wire 25 36) ∧ a (.wire 25 31) = a (.wire 25 37) := by
  have hc : ∀ q ∈ leafCircuit.copies24, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies24, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies25 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 25 35) = a (.wire 25 38) ∧ a (.wire 25 39) = a (.wire 24 19) ∧ a (.virt 289) = a (.wire 25 40) ∧ a (.virt 64) = a (.wire 25 41) ∧ a (.virt 64) = a (.wire 25 42) ∧ a (.virt 289) = a (.wire 25 44) ∧ a (.virt 68) = a (.wire 25 45) ∧ a (.wire 25 43) = a (.wire 25 46) ∧ a (.virt 289) = a (.wire 25 48) ∧ a (.virt 72) = a (.wire 25 49) ∧ a (.virt 72) = a (.wire 25 50) ∧ a (.virt 289) = a (.wire 25 52) ∧ a (.virt 76) = a (.wire 25 53) ∧ a (.wire 25 51) = a (.wire 25 54) ∧ a (.virt 290) = a (.wire 25 56) ∧ a (.wire 25 47) = a (.wire 25 57) ∧ a (.wire 25 47) = a (.wire 25 58) ∧ a (.virt 290) = a (.wire 26 0) ∧ a (.wire 25 55) = a (.wire 26 1) ∧ a (.wire 25 59) = a (.wire 26 2) ∧ a (.wire 26 3) = a (.wire 24 27) ∧ a (.virt 61) = a (.wire 27 0) ∧ a (.virt 62) = a (.wire 27 1) ∧ a (.virt 63) = a (.wire 27 2) ∧ a (.virt 64) = a (.wire 27 3) ∧ a (.virt 65) = a (.wire 27 4) ∧ a (.virt 66) = a (.wire 27 5) ∧ a (.virt 67) = a (.wire 27 6) ∧ a (.virt 68) = a (.wire 27 7) ∧ a (.virt 13) = a (.wire 27 8) ∧ a (.virt 13) = a (.wire 27 9) ∧ a (.virt 13) = a (.wire 27 10) := by
  have hc : ∀ q ∈ leafCircuit.copies25, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies25, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies26 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 13) = a (.wire 27 11) ∧ a (.wire 27 12) = a (.wire 21 16) ∧ a (.virt 386) = a (.wire 21 17) ∧ a (.virt 69) = a (.wire 21 18) ∧ a (.wire 27 13) = a (.wire 21 20) ∧ a (.virt 386) = a (.wire 21 21) ∧ a (.virt 70) = a (.wire 21 22) ∧ a (.wire 27 14) = a (.wire 21 24) ∧ a (.virt 386) = a (.wire 21 25) ∧ a (.virt 71) = a (.wire 21 26) ∧ a (.wire 27 15) = a (.wire 21 28) ∧ a (.virt 386) = a (.wire 21 29) ∧ a (.virt 72) = a (.wire 21 30) ∧ a (.wire 27 16) = a (.wire 21 32) ∧ a (.virt 386) = a (.wire 21 33) ∧ a (.virt 73) = a (.wire 21 34) ∧ a (.wire 27 17) = a (.wire 21 36) ∧ a (.virt 386) = a (.wire 21 37) ∧ a (.virt 74) = a (.wire 21 38) ∧ a (.wire 27 18) = a (.wire 21 40) ∧ a (.virt 386) = a (.wire 21 41) ∧ a (.virt 75) = a (.wire 21 42) ∧ a (.wire 27 19) = a (.wire 21 44) ∧ a (.virt 386) = a (.wire 21 45) ∧ a (.virt 76) = a (.wire 21 46) ∧ a (.wire 21 19) = a (.wire 28 0) ∧ a (.wire 21 23) = a (.wire 28 1) ∧ a (.wire 21 27) = a (.wire 28 2) ∧ a (.wire 21 31) = a (.wire 28 3) ∧ a (.wire 21 35) = a (.wire 28 4) ∧ a (.wire 21 39) = a (.wire 28 5) ∧ a (.wire 21 43) = a (.wire 28 6) := by
  have hc : ∀ q ∈ leafCircuit.copies26, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies26, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies27 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 21 47) = a (.wire 28 7) ∧ a (.wire 27 20) = a (.wire 28 8) ∧ a (.wire 27 21) = a (.wire 28 9) ∧ a (.wire 27 22) = a (.wire 28 10) ∧ a (.wire 27 23) = a (.wire 28 11) ∧ a (.wire 28 12) = a (.wire 21 48) ∧ a (.virt 386) = a (.wire 21 49) ∧ a (.virt 386) = a (.wire 21 50) ∧ a (.wire 21 51) = a (.wire 29 0) ∧ a (.wire 28 13) = a (.wire 29 1) ∧ a (.wire 28 14) = a (.wire 29 2) ∧ a (.wire 28 15) = a (.wire 29 3) ∧ a (.wire 28 16) = a (.wire 29 4) ∧ a (.wire 28 17) = a (.wire 29 5) ∧ a (.wire 28 18) = a (.wire 29 6) ∧ a (.wire 28 19) = a (.wire 29 7) ∧ a (.wire 28 20) = a (.wire 29 8) ∧ a (.wire 28 21) = a (.wire 29 9) ∧ a (.wire 28 22) = a (.wire 29 10) ∧ a (.wire 28 23) = a (.wire 29 11) ∧ a (.virt 15) = a (.wire 26 4) ∧ a (.wire 24 3) = a (.wire 26 5) ∧ a (.wire 24 3) = a (.wire 26 6) ∧ a (.virt 15) = a (.wire 26 8) ∧ a (.wire 29 12) = a (.wire 26 9) ∧ a (.wire 26 7) = a (.wire 26 10) ∧ a (.virt 15) = a (.wire 26 12) ∧ a (.wire 24 11) = a (.wire 26 13) ∧ a (.wire 24 11) = a (.wire 26 14) ∧ a (.virt 15) = a (.wire 26 16) ∧ a (.wire 29 13) = a (.wire 26 17) ∧ a (.wire 26 15) = a (.wire 26 18) := by
  have hc : ∀ q ∈ leafCircuit.copies27, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies27, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies28 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 15) = a (.wire 26 20) ∧ a (.wire 24 19) = a (.wire 26 21) ∧ a (.wire 24 19) = a (.wire 26 22) ∧ a (.virt 15) = a (.wire 26 24) ∧ a (.wire 29 14) = a (.wire 26 25) ∧ a (.wire 26 23) = a (.wire 26 26) ∧ a (.virt 15) = a (.wire 26 28) ∧ a (.wire 24 27) = a (.wire 26 29) ∧ a (.wire 24 27) = a (.wire 26 30) ∧ a (.virt 15) = a (.wire 26 32) ∧ a (.wire 29 15) = a (.wire 26 33) ∧ a (.wire 26 31) = a (.wire 26 34) ∧ a (.virt 291) = a (.wire 26 36) ∧ a (.virt 77) = a (.wire 26 37) ∧ a (.virt 77) = a (.wire 26 38) ∧ a (.virt 291) = a (.wire 26 40) ∧ a (.virt 81) = a (.wire 26 41) ∧ a (.wire 26 39) = a (.wire 26 42) ∧ a (.virt 291) = a (.wire 26 44) ∧ a (.virt 85) = a (.wire 26 45) ∧ a (.virt 85) = a (.wire 26 46) ∧ a (.virt 291) = a (.wire 26 48) ∧ a (.virt 89) = a (.wire 26 49) ∧ a (.wire 26 47) = a (.wire 26 50) ∧ a (.virt 292) = a (.wire 26 52) ∧ a (.wire 26 43) = a (.wire 26 53) ∧ a (.wire 26 43) = a (.wire 26 54) ∧ a (.virt 292) = a (.wire 26 56) ∧ a (.wire 26 51) = a (.wire 26 57) ∧ a (.wire 26 55) = a (.wire 26 58) ∧ a (.wire 26 59) = a (.wire 26 11) ∧ a (.virt 291) = a (.wire 30 0) := by
  have hc : ∀ q ∈ leafCircuit.copies28, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies28, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies29 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 78) = a (.wire 30 1) ∧ a (.virt 78) = a (.wire 30 2) ∧ a (.virt 291) = a (.wire 30 4) ∧ a (.virt 82) = a (.wire 30 5) ∧ a (.wire 30 3) = a (.wire 30 6) ∧ a (.virt 291) = a (.wire 30 8) ∧ a (.virt 86) = a (.wire 30 9) ∧ a (.virt 86) = a (.wire 30 10) ∧ a (.virt 291) = a (.wire 30 12) ∧ a (.virt 90) = a (.wire 30 13) ∧ a (.wire 30 11) = a (.wire 30 14) ∧ a (.virt 292) = a (.wire 30 16) ∧ a (.wire 30 7) = a (.wire 30 17) ∧ a (.wire 30 7) = a (.wire 30 18) ∧ a (.virt 292) = a (.wire 30 20) ∧ a (.wire 30 15) = a (.wire 30 21) ∧ a (.wire 30 19) = a (.wire 30 22) ∧ a (.wire 30 23) = a (.wire 26 19) ∧ a (.virt 291) = a (.wire 30 24) ∧ a (.virt 79) = a (.wire 30 25) ∧ a (.virt 79) = a (.wire 30 26) ∧ a (.virt 291) = a (.wire 30 28) ∧ a (.virt 83) = a (.wire 30 29) ∧ a (.wire 30 27) = a (.wire 30 30) ∧ a (.virt 291) = a (.wire 30 32) ∧ a (.virt 87) = a (.wire 30 33) ∧ a (.virt 87) = a (.wire 30 34) ∧ a (.virt 291) = a (.wire 30 36) ∧ a (.virt 91) = a (.wire 30 37) ∧ a (.wire 30 35) = a (.wire 30 38) ∧ a (.virt 292) = a (.wire 30 40) ∧ a (.wire 30 31) = a (.wire 30 41) := by
  have hc : ∀ q ∈ leafCircuit.copies29, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies29, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies30 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 30 31) = a (.wire 30 42) ∧ a (.virt 292) = a (.wire 30 44) ∧ a (.wire 30 39) = a (.wire 30 45) ∧ a (.wire 30 43) = a (.wire 30 46) ∧ a (.wire 30 47) = a (.wire 26 27) ∧ a (.virt 291) = a (.wire 30 48) ∧ a (.virt 80) = a (.wire 30 49) ∧ a (.virt 80) = a (.wire 30 50) ∧ a (.virt 291) = a (.wire 30 52) ∧ a (.virt 84) = a (.wire 30 53) ∧ a (.wire 30 51) = a (.wire 30 54) ∧ a (.virt 291) = a (.wire 30 56) ∧ a (.virt 88) = a (.wire 30 57) ∧ a (.virt 88) = a (.wire 30 58) ∧ a (.virt 291) = a (.wire 31 0) ∧ a (.virt 92) = a (.wire 31 1) ∧ a (.wire 30 59) = a (.wire 31 2) ∧ a (.virt 292) = a (.wire 31 4) ∧ a (.wire 30 55) = a (.wire 31 5) ∧ a (.wire 30 55) = a (.wire 31 6) ∧ a (.virt 292) = a (.wire 31 8) ∧ a (.wire 31 3) = a (.wire 31 9) ∧ a (.wire 31 7) = a (.wire 31 10) ∧ a (.wire 31 11) = a (.wire 26 35) ∧ a (.virt 77) = a (.wire 32 0) ∧ a (.virt 78) = a (.wire 32 1) ∧ a (.virt 79) = a (.wire 32 2) ∧ a (.virt 80) = a (.wire 32 3) ∧ a (.virt 81) = a (.wire 32 4) ∧ a (.virt 82) = a (.wire 32 5) ∧ a (.virt 83) = a (.wire 32 6) ∧ a (.virt 84) = a (.wire 32 7) := by
  have hc : ∀ q ∈ leafCircuit.copies30, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies30, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies31 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 13) = a (.wire 32 8) ∧ a (.virt 13) = a (.wire 32 9) ∧ a (.virt 13) = a (.wire 32 10) ∧ a (.virt 13) = a (.wire 32 11) ∧ a (.wire 32 12) = a (.wire 21 52) ∧ a (.virt 386) = a (.wire 21 53) ∧ a (.virt 85) = a (.wire 21 54) ∧ a (.wire 32 13) = a (.wire 21 56) ∧ a (.virt 386) = a (.wire 21 57) ∧ a (.virt 86) = a (.wire 21 58) ∧ a (.wire 32 14) = a (.wire 33 0) ∧ a (.virt 386) = a (.wire 33 1) ∧ a (.virt 87) = a (.wire 33 2) ∧ a (.wire 32 15) = a (.wire 33 4) ∧ a (.virt 386) = a (.wire 33 5) ∧ a (.virt 88) = a (.wire 33 6) ∧ a (.wire 32 16) = a (.wire 33 8) ∧ a (.virt 386) = a (.wire 33 9) ∧ a (.virt 89) = a (.wire 33 10) ∧ a (.wire 32 17) = a (.wire 33 12) ∧ a (.virt 386) = a (.wire 33 13) ∧ a (.virt 90) = a (.wire 33 14) ∧ a (.wire 32 18) = a (.wire 33 16) ∧ a (.virt 386) = a (.wire 33 17) ∧ a (.virt 91) = a (.wire 33 18) ∧ a (.wire 32 19) = a (.wire 33 20) ∧ a (.virt 386) = a (.wire 33 21) ∧ a (.virt 92) = a (.wire 33 22) ∧ a (.wire 21 55) = a (.wire 34 0) ∧ a (.wire 21 59) = a (.wire 34 1) ∧ a (.wire 33 3) = a (.wire 34 2) ∧ a (.wire 33 7) = a (.wire 34 3) := by
  have hc : ∀ q ∈ leafCircuit.copies31, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies31, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies32 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 33 11) = a (.wire 34 4) ∧ a (.wire 33 15) = a (.wire 34 5) ∧ a (.wire 33 19) = a (.wire 34 6) ∧ a (.wire 33 23) = a (.wire 34 7) ∧ a (.wire 32 20) = a (.wire 34 8) ∧ a (.wire 32 21) = a (.wire 34 9) ∧ a (.wire 32 22) = a (.wire 34 10) ∧ a (.wire 32 23) = a (.wire 34 11) ∧ a (.wire 34 12) = a (.wire 33 24) ∧ a (.virt 386) = a (.wire 33 25) ∧ a (.virt 386) = a (.wire 33 26) ∧ a (.wire 33 27) = a (.wire 35 0) ∧ a (.wire 34 13) = a (.wire 35 1) ∧ a (.wire 34 14) = a (.wire 35 2) ∧ a (.wire 34 15) = a (.wire 35 3) ∧ a (.wire 34 16) = a (.wire 35 4) ∧ a (.wire 34 17) = a (.wire 35 5) ∧ a (.wire 34 18) = a (.wire 35 6) ∧ a (.wire 34 19) = a (.wire 35 7) ∧ a (.wire 34 20) = a (.wire 35 8) ∧ a (.wire 34 21) = a (.wire 35 9) ∧ a (.wire 34 22) = a (.wire 35 10) ∧ a (.wire 34 23) = a (.wire 35 11) ∧ a (.virt 16) = a (.wire 31 12) ∧ a (.wire 26 11) = a (.wire 31 13) ∧ a (.wire 26 11) = a (.wire 31 14) ∧ a (.virt 16) = a (.wire 31 16) ∧ a (.wire 35 12) = a (.wire 31 17) ∧ a (.wire 31 15) = a (.wire 31 18) ∧ a (.virt 16) = a (.wire 31 20) ∧ a (.wire 26 19) = a (.wire 31 21) ∧ a (.wire 26 19) = a (.wire 31 22) := by
  have hc : ∀ q ∈ leafCircuit.copies32, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies32, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies33 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 16) = a (.wire 31 24) ∧ a (.wire 35 13) = a (.wire 31 25) ∧ a (.wire 31 23) = a (.wire 31 26) ∧ a (.virt 16) = a (.wire 31 28) ∧ a (.wire 26 27) = a (.wire 31 29) ∧ a (.wire 26 27) = a (.wire 31 30) ∧ a (.virt 16) = a (.wire 31 32) ∧ a (.wire 35 14) = a (.wire 31 33) ∧ a (.wire 31 31) = a (.wire 31 34) ∧ a (.virt 16) = a (.wire 31 36) ∧ a (.wire 26 35) = a (.wire 31 37) ∧ a (.wire 26 35) = a (.wire 31 38) ∧ a (.virt 16) = a (.wire 31 40) ∧ a (.wire 35 15) = a (.wire 31 41) ∧ a (.wire 31 39) = a (.wire 31 42) ∧ a (.virt 293) = a (.wire 31 44) ∧ a (.virt 93) = a (.wire 31 45) ∧ a (.virt 93) = a (.wire 31 46) ∧ a (.virt 293) = a (.wire 31 48) ∧ a (.virt 97) = a (.wire 31 49) ∧ a (.wire 31 47) = a (.wire 31 50) ∧ a (.virt 293) = a (.wire 31 52) ∧ a (.virt 101) = a (.wire 31 53) ∧ a (.virt 101) = a (.wire 31 54) ∧ a (.virt 293) = a (.wire 31 56) ∧ a (.virt 105) = a (.wire 31 57) ∧ a (.wire 31 55) = a (.wire 31 58) ∧ a (.virt 294) = a (.wire 36 0) ∧ a (.wire 31 51) = a (.wire 36 1) ∧ a (.wire 31 51) = a (.wire 36 2) ∧ a (.virt 294) = a (.wire 36 4) ∧ a (.wire 31 59) = a (.wire 36 5) := by
  have hc : ∀ q ∈ leafCircuit.copies33, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies33, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies34 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 36 3) = a (.wire 36 6) ∧ a (.wire 36 7) = a (.wire 31 19) ∧ a (.virt 293) = a (.wire 36 8) ∧ a (.virt 94) = a (.wire 36 9) ∧ a (.virt 94) = a (.wire 36 10) ∧ a (.virt 293) = a (.wire 36 12) ∧ a (.virt 98) = a (.wire 36 13) ∧ a (.wire 36 11) = a (.wire 36 14) ∧ a (.virt 293) = a (.wire 36 16) ∧ a (.virt 102) = a (.wire 36 17) ∧ a (.virt 102) = a (.wire 36 18) ∧ a (.virt 293) = a (.wire 36 20) ∧ a (.virt 106) = a (.wire 36 21) ∧ a (.wire 36 19) = a (.wire 36 22) ∧ a (.virt 294) = a (.wire 36 24) ∧ a (.wire 36 15) = a (.wire 36 25) ∧ a (.wire 36 15) = a (.wire 36 26) ∧ a (.virt 294) = a (.wire 36 28) ∧ a (.wire 36 23) = a (.wire 36 29) ∧ a (.wire 36 27) = a (.wire 36 30) ∧ a (.wire 36 31) = a (.wire 31 27) ∧ a (.virt 293) = a (.wire 36 32) ∧ a (.virt 95) = a (.wire 36 33) ∧ a (.virt 95) = a (.wire 36 34) ∧ a (.virt 293) = a (.wire 36 36) ∧ a (.virt 99) = a (.wire 36 37) ∧ a (.wire 36 35) = a (.wire 36 38) ∧ a (.virt 293) = a (.wire 36 40) ∧ a (.virt 103) = a (.wire 36 41) ∧ a (.virt 103) = a (.wire 36 42) ∧ a (.virt 293) = a (.wire 36 44) ∧ a (.virt 107) = a (.wire 36 45) := by
  have hc : ∀ q ∈ leafCircuit.copies34, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies34, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies35 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 36 43) = a (.wire 36 46) ∧ a (.virt 294) = a (.wire 36 48) ∧ a (.wire 36 39) = a (.wire 36 49) ∧ a (.wire 36 39) = a (.wire 36 50) ∧ a (.virt 294) = a (.wire 36 52) ∧ a (.wire 36 47) = a (.wire 36 53) ∧ a (.wire 36 51) = a (.wire 36 54) ∧ a (.wire 36 55) = a (.wire 31 35) ∧ a (.virt 293) = a (.wire 36 56) ∧ a (.virt 96) = a (.wire 36 57) ∧ a (.virt 96) = a (.wire 36 58) ∧ a (.virt 293) = a (.wire 37 0) ∧ a (.virt 100) = a (.wire 37 1) ∧ a (.wire 36 59) = a (.wire 37 2) ∧ a (.virt 293) = a (.wire 37 4) ∧ a (.virt 104) = a (.wire 37 5) ∧ a (.virt 104) = a (.wire 37 6) ∧ a (.virt 293) = a (.wire 37 8) ∧ a (.virt 108) = a (.wire 37 9) ∧ a (.wire 37 7) = a (.wire 37 10) ∧ a (.virt 294) = a (.wire 37 12) ∧ a (.wire 37 3) = a (.wire 37 13) ∧ a (.wire 37 3) = a (.wire 37 14) ∧ a (.virt 294) = a (.wire 37 16) ∧ a (.wire 37 11) = a (.wire 37 17) ∧ a (.wire 37 15) = a (.wire 37 18) ∧ a (.wire 37 19) = a (.wire 31 43) ∧ a (.virt 93) = a (.wire 38 0) ∧ a (.virt 94) = a (.wire 38 1) ∧ a (.virt 95) = a (.wire 38 2) ∧ a (.virt 96) = a (.wire 38 3) ∧ a (.virt 97) = a (.wire 38 4) := by
  have hc : ∀ q ∈ leafCircuit.copies35, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies35, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies36 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 98) = a (.wire 38 5) ∧ a (.virt 99) = a (.wire 38 6) ∧ a (.virt 100) = a (.wire 38 7) ∧ a (.virt 13) = a (.wire 38 8) ∧ a (.virt 13) = a (.wire 38 9) ∧ a (.virt 13) = a (.wire 38 10) ∧ a (.virt 13) = a (.wire 38 11) ∧ a (.wire 38 12) = a (.wire 33 28) ∧ a (.virt 386) = a (.wire 33 29) ∧ a (.virt 101) = a (.wire 33 30) ∧ a (.wire 38 13) = a (.wire 33 32) ∧ a (.virt 386) = a (.wire 33 33) ∧ a (.virt 102) = a (.wire 33 34) ∧ a (.wire 38 14) = a (.wire 33 36) ∧ a (.virt 386) = a (.wire 33 37) ∧ a (.virt 103) = a (.wire 33 38) ∧ a (.wire 38 15) = a (.wire 33 40) ∧ a (.virt 386) = a (.wire 33 41) ∧ a (.virt 104) = a (.wire 33 42) ∧ a (.wire 38 16) = a (.wire 33 44) ∧ a (.virt 386) = a (.wire 33 45) ∧ a (.virt 105) = a (.wire 33 46) ∧ a (.wire 38 17) = a (.wire 33 48) ∧ a (.virt 386) = a (.wire 33 49) ∧ a (.virt 106) = a (.wire 33 50) ∧ a (.wire 38 18) = a (.wire 33 52) ∧ a (.virt 386) = a (.wire 33 53) ∧ a (.virt 107) = a (.wire 33 54) ∧ a (.wire 38 19) = a (.wire 33 56) ∧ a (.virt 386) = a (.wire 33 57) ∧ a (.virt 108) = a (.wire 33 58) ∧ a (.wire 33 31) = a (.wire 39 0) := by
  have hc : ∀ q ∈ leafCircuit.copies36, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies36, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies37 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 33 35) = a (.wire 39 1) ∧ a (.wire 33 39) = a (.wire 39 2) ∧ a (.wire 33 43) = a (.wire 39 3) ∧ a (.wire 33 47) = a (.wire 39 4) ∧ a (.wire 33 51) = a (.wire 39 5) ∧ a (.wire 33 55) = a (.wire 39 6) ∧ a (.wire 33 59) = a (.wire 39 7) ∧ a (.wire 38 20) = a (.wire 39 8) ∧ a (.wire 38 21) = a (.wire 39 9) ∧ a (.wire 38 22) = a (.wire 39 10) ∧ a (.wire 38 23) = a (.wire 39 11) ∧ a (.wire 39 12) = a (.wire 40 0) ∧ a (.virt 386) = a (.wire 40 1) ∧ a (.virt 386) = a (.wire 40 2) ∧ a (.wire 40 3) = a (.wire 41 0) ∧ a (.wire 39 13) = a (.wire 41 1) ∧ a (.wire 39 14) = a (.wire 41 2) ∧ a (.wire 39 15) = a (.wire 41 3) ∧ a (.wire 39 16) = a (.wire 41 4) ∧ a (.wire 39 17) = a (.wire 41 5) ∧ a (.wire 39 18) = a (.wire 41 6) ∧ a (.wire 39 19) = a (.wire 41 7) ∧ a (.wire 39 20) = a (.wire 41 8) ∧ a (.wire 39 21) = a (.wire 41 9) ∧ a (.wire 39 22) = a (.wire 41 10) ∧ a (.wire 39 23) = a (.wire 41 11) ∧ a (.virt 17) = a (.wire 37 20) ∧ a (.wire 31 19) = a (.wire 37 21) ∧ a (.wire 31 19) = a (.wire 37 22) ∧ a (.virt 17) = a (.wire 37 24) ∧ a (.wire 41 12) = a (.wire 37 25) ∧ a (.wire 37 23) = a (.wire 37 26) := by
  have hc : ∀ q ∈ leafCircuit.copies37, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies37, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies38 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 17) = a (.wire 37 28) ∧ a (.wire 31 27) = a (.wire 37 29) ∧ a (.wire 31 27) = a (.wire 37 30) ∧ a (.virt 17) = a (.wire 37 32) ∧ a (.wire 41 13) = a (.wire 37 33) ∧ a (.wire 37 31) = a (.wire 37 34) ∧ a (.virt 17) = a (.wire 37 36) ∧ a (.wire 31 35) = a (.wire 37 37) ∧ a (.wire 31 35) = a (.wire 37 38) ∧ a (.virt 17) = a (.wire 37 40) ∧ a (.wire 41 14) = a (.wire 37 41) ∧ a (.wire 37 39) = a (.wire 37 42) ∧ a (.virt 17) = a (.wire 37 44) ∧ a (.wire 31 43) = a (.wire 37 45) ∧ a (.wire 31 43) = a (.wire 37 46) ∧ a (.virt 17) = a (.wire 37 48) ∧ a (.wire 41 15) = a (.wire 37 49) ∧ a (.wire 37 47) = a (.wire 37 50) ∧ a (.virt 295) = a (.wire 37 52) ∧ a (.virt 109) = a (.wire 37 53) ∧ a (.virt 109) = a (.wire 37 54) ∧ a (.virt 295) = a (.wire 37 56) ∧ a (.virt 113) = a (.wire 37 57) ∧ a (.wire 37 55) = a (.wire 37 58) ∧ a (.virt 295) = a (.wire 42 0) ∧ a (.virt 117) = a (.wire 42 1) ∧ a (.virt 117) = a (.wire 42 2) ∧ a (.virt 295) = a (.wire 42 4) ∧ a (.virt 121) = a (.wire 42 5) ∧ a (.wire 42 3) = a (.wire 42 6) ∧ a (.virt 296) = a (.wire 42 8) ∧ a (.wire 37 59) = a (.wire 42 9) := by
  have hc : ∀ q ∈ leafCircuit.copies38, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies38, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies39 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 37 59) = a (.wire 42 10) ∧ a (.virt 296) = a (.wire 42 12) ∧ a (.wire 42 7) = a (.wire 42 13) ∧ a (.wire 42 11) = a (.wire 42 14) ∧ a (.wire 42 15) = a (.wire 37 27) ∧ a (.virt 295) = a (.wire 42 16) ∧ a (.virt 110) = a (.wire 42 17) ∧ a (.virt 110) = a (.wire 42 18) ∧ a (.virt 295) = a (.wire 42 20) ∧ a (.virt 114) = a (.wire 42 21) ∧ a (.wire 42 19) = a (.wire 42 22) ∧ a (.virt 295) = a (.wire 42 24) ∧ a (.virt 118) = a (.wire 42 25) ∧ a (.virt 118) = a (.wire 42 26) ∧ a (.virt 295) = a (.wire 42 28) ∧ a (.virt 122) = a (.wire 42 29) ∧ a (.wire 42 27) = a (.wire 42 30) ∧ a (.virt 296) = a (.wire 42 32) ∧ a (.wire 42 23) = a (.wire 42 33) ∧ a (.wire 42 23) = a (.wire 42 34) ∧ a (.virt 296) = a (.wire 42 36) ∧ a (.wire 42 31) = a (.wire 42 37) ∧ a (.wire 42 35) = a (.wire 42 38) ∧ a (.wire 42 39) = a (.wire 37 35) ∧ a (.virt 295) = a (.wire 42 40) ∧ a (.virt 111) = a (.wire 42 41) ∧ a (.virt 111) = a (.wire 42 42) ∧ a (.virt 295) = a (.wire 42 44) ∧ a (.virt 115) = a (.wire 42 45) ∧ a (.wire 42 43) = a (.wire 42 46) ∧ a (.virt 295) = a (.wire 42 48) ∧ a (.virt 119) = a (.wire 42 49) := by
  have hc : ∀ q ∈ leafCircuit.copies39, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies39, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies40 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 119) = a (.wire 42 50) ∧ a (.virt 295) = a (.wire 42 52) ∧ a (.virt 123) = a (.wire 42 53) ∧ a (.wire 42 51) = a (.wire 42 54) ∧ a (.virt 296) = a (.wire 42 56) ∧ a (.wire 42 47) = a (.wire 42 57) ∧ a (.wire 42 47) = a (.wire 42 58) ∧ a (.virt 296) = a (.wire 43 0) ∧ a (.wire 42 55) = a (.wire 43 1) ∧ a (.wire 42 59) = a (.wire 43 2) ∧ a (.wire 43 3) = a (.wire 37 43) ∧ a (.virt 295) = a (.wire 43 4) ∧ a (.virt 112) = a (.wire 43 5) ∧ a (.virt 112) = a (.wire 43 6) ∧ a (.virt 295) = a (.wire 43 8) ∧ a (.virt 116) = a (.wire 43 9) ∧ a (.wire 43 7) = a (.wire 43 10) ∧ a (.virt 295) = a (.wire 43 12) ∧ a (.virt 120) = a (.wire 43 13) ∧ a (.virt 120) = a (.wire 43 14) ∧ a (.virt 295) = a (.wire 43 16) ∧ a (.virt 124) = a (.wire 43 17) ∧ a (.wire 43 15) = a (.wire 43 18) ∧ a (.virt 296) = a (.wire 43 20) ∧ a (.wire 43 11) = a (.wire 43 21) ∧ a (.wire 43 11) = a (.wire 43 22) ∧ a (.virt 296) = a (.wire 43 24) ∧ a (.wire 43 19) = a (.wire 43 25) ∧ a (.wire 43 23) = a (.wire 43 26) ∧ a (.wire 43 27) = a (.wire 37 51) ∧ a (.virt 109) = a (.wire 44 0) ∧ a (.virt 110) = a (.wire 44 1) := by
  have hc : ∀ q ∈ leafCircuit.copies40, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies40, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies41 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 111) = a (.wire 44 2) ∧ a (.virt 112) = a (.wire 44 3) ∧ a (.virt 113) = a (.wire 44 4) ∧ a (.virt 114) = a (.wire 44 5) ∧ a (.virt 115) = a (.wire 44 6) ∧ a (.virt 116) = a (.wire 44 7) ∧ a (.virt 13) = a (.wire 44 8) ∧ a (.virt 13) = a (.wire 44 9) ∧ a (.virt 13) = a (.wire 44 10) ∧ a (.virt 13) = a (.wire 44 11) ∧ a (.wire 44 12) = a (.wire 40 4) ∧ a (.virt 386) = a (.wire 40 5) ∧ a (.virt 117) = a (.wire 40 6) ∧ a (.wire 44 13) = a (.wire 40 8) ∧ a (.virt 386) = a (.wire 40 9) ∧ a (.virt 118) = a (.wire 40 10) ∧ a (.wire 44 14) = a (.wire 40 12) ∧ a (.virt 386) = a (.wire 40 13) ∧ a (.virt 119) = a (.wire 40 14) ∧ a (.wire 44 15) = a (.wire 40 16) ∧ a (.virt 386) = a (.wire 40 17) ∧ a (.virt 120) = a (.wire 40 18) ∧ a (.wire 44 16) = a (.wire 40 20) ∧ a (.virt 386) = a (.wire 40 21) ∧ a (.virt 121) = a (.wire 40 22) ∧ a (.wire 44 17) = a (.wire 40 24) ∧ a (.virt 386) = a (.wire 40 25) ∧ a (.virt 122) = a (.wire 40 26) ∧ a (.wire 44 18) = a (.wire 40 28) ∧ a (.virt 386) = a (.wire 40 29) ∧ a (.virt 123) = a (.wire 40 30) ∧ a (.wire 44 19) = a (.wire 40 32) := by
  have hc : ∀ q ∈ leafCircuit.copies41, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies41, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies42 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 386) = a (.wire 40 33) ∧ a (.virt 124) = a (.wire 40 34) ∧ a (.wire 40 7) = a (.wire 45 0) ∧ a (.wire 40 11) = a (.wire 45 1) ∧ a (.wire 40 15) = a (.wire 45 2) ∧ a (.wire 40 19) = a (.wire 45 3) ∧ a (.wire 40 23) = a (.wire 45 4) ∧ a (.wire 40 27) = a (.wire 45 5) ∧ a (.wire 40 31) = a (.wire 45 6) ∧ a (.wire 40 35) = a (.wire 45 7) ∧ a (.wire 44 20) = a (.wire 45 8) ∧ a (.wire 44 21) = a (.wire 45 9) ∧ a (.wire 44 22) = a (.wire 45 10) ∧ a (.wire 44 23) = a (.wire 45 11) ∧ a (.wire 45 12) = a (.wire 40 36) ∧ a (.virt 386) = a (.wire 40 37) ∧ a (.virt 386) = a (.wire 40 38) ∧ a (.wire 40 39) = a (.wire 46 0) ∧ a (.wire 45 13) = a (.wire 46 1) ∧ a (.wire 45 14) = a (.wire 46 2) ∧ a (.wire 45 15) = a (.wire 46 3) ∧ a (.wire 45 16) = a (.wire 46 4) ∧ a (.wire 45 17) = a (.wire 46 5) ∧ a (.wire 45 18) = a (.wire 46 6) ∧ a (.wire 45 19) = a (.wire 46 7) ∧ a (.wire 45 20) = a (.wire 46 8) ∧ a (.wire 45 21) = a (.wire 46 9) ∧ a (.wire 45 22) = a (.wire 46 10) ∧ a (.wire 45 23) = a (.wire 46 11) ∧ a (.virt 18) = a (.wire 43 28) ∧ a (.wire 37 27) = a (.wire 43 29) ∧ a (.wire 37 27) = a (.wire 43 30) := by
  have hc : ∀ q ∈ leafCircuit.copies42, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies42, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies43 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 18) = a (.wire 43 32) ∧ a (.wire 46 12) = a (.wire 43 33) ∧ a (.wire 43 31) = a (.wire 43 34) ∧ a (.virt 18) = a (.wire 43 36) ∧ a (.wire 37 35) = a (.wire 43 37) ∧ a (.wire 37 35) = a (.wire 43 38) ∧ a (.virt 18) = a (.wire 43 40) ∧ a (.wire 46 13) = a (.wire 43 41) ∧ a (.wire 43 39) = a (.wire 43 42) ∧ a (.virt 18) = a (.wire 43 44) ∧ a (.wire 37 43) = a (.wire 43 45) ∧ a (.wire 37 43) = a (.wire 43 46) ∧ a (.virt 18) = a (.wire 43 48) ∧ a (.wire 46 14) = a (.wire 43 49) ∧ a (.wire 43 47) = a (.wire 43 50) ∧ a (.virt 18) = a (.wire 43 52) ∧ a (.wire 37 51) = a (.wire 43 53) ∧ a (.wire 37 51) = a (.wire 43 54) ∧ a (.virt 18) = a (.wire 43 56) ∧ a (.wire 46 15) = a (.wire 43 57) ∧ a (.wire 43 55) = a (.wire 43 58) ∧ a (.virt 297) = a (.wire 47 0) ∧ a (.virt 125) = a (.wire 47 1) ∧ a (.virt 125) = a (.wire 47 2) ∧ a (.virt 297) = a (.wire 47 4) ∧ a (.virt 129) = a (.wire 47 5) ∧ a (.wire 47 3) = a (.wire 47 6) ∧ a (.virt 297) = a (.wire 47 8) ∧ a (.virt 133) = a (.wire 47 9) ∧ a (.virt 133) = a (.wire 47 10) ∧ a (.virt 297) = a (.wire 47 12) ∧ a (.virt 137) = a (.wire 47 13) := by
  have hc : ∀ q ∈ leafCircuit.copies43, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies43, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies44 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 47 11) = a (.wire 47 14) ∧ a (.virt 298) = a (.wire 47 16) ∧ a (.wire 47 7) = a (.wire 47 17) ∧ a (.wire 47 7) = a (.wire 47 18) ∧ a (.virt 298) = a (.wire 47 20) ∧ a (.wire 47 15) = a (.wire 47 21) ∧ a (.wire 47 19) = a (.wire 47 22) ∧ a (.wire 47 23) = a (.wire 43 35) ∧ a (.virt 297) = a (.wire 47 24) ∧ a (.virt 126) = a (.wire 47 25) ∧ a (.virt 126) = a (.wire 47 26) ∧ a (.virt 297) = a (.wire 47 28) ∧ a (.virt 130) = a (.wire 47 29) ∧ a (.wire 47 27) = a (.wire 47 30) ∧ a (.virt 297) = a (.wire 47 32) ∧ a (.virt 134) = a (.wire 47 33) ∧ a (.virt 134) = a (.wire 47 34) ∧ a (.virt 297) = a (.wire 47 36) ∧ a (.virt 138) = a (.wire 47 37) ∧ a (.wire 47 35) = a (.wire 47 38) ∧ a (.virt 298) = a (.wire 47 40) ∧ a (.wire 47 31) = a (.wire 47 41) ∧ a (.wire 47 31) = a (.wire 47 42) ∧ a (.virt 298) = a (.wire 47 44) ∧ a (.wire 47 39) = a (.wire 47 45) ∧ a (.wire 47 43) = a (.wire 47 46) ∧ a (.wire 47 47) = a (.wire 43 43) ∧ a (.virt 297) = a (.wire 47 48) ∧ a (.virt 127) = a (.wire 47 49) ∧ a (.virt 127) = a (.wire 47 50) ∧ a (.virt 297) = a (.wire 47 52) ∧ a (.virt 131) = a (.wire 47 53) := by
  have hc : ∀ q ∈ leafCircuit.copies44, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies44, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies45 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 47 51) = a (.wire 47 54) ∧ a (.virt 297) = a (.wire 47 56) ∧ a (.virt 135) = a (.wire 47 57) ∧ a (.virt 135) = a (.wire 47 58) ∧ a (.virt 297) = a (.wire 48 0) ∧ a (.virt 139) = a (.wire 48 1) ∧ a (.wire 47 59) = a (.wire 48 2) ∧ a (.virt 298) = a (.wire 48 4) ∧ a (.wire 47 55) = a (.wire 48 5) ∧ a (.wire 47 55) = a (.wire 48 6) ∧ a (.virt 298) = a (.wire 48 8) ∧ a (.wire 48 3) = a (.wire 48 9) ∧ a (.wire 48 7) = a (.wire 48 10) ∧ a (.wire 48 11) = a (.wire 43 51) ∧ a (.virt 297) = a (.wire 48 12) ∧ a (.virt 128) = a (.wire 48 13) ∧ a (.virt 128) = a (.wire 48 14) ∧ a (.virt 297) = a (.wire 48 16) ∧ a (.virt 132) = a (.wire 48 17) ∧ a (.wire 48 15) = a (.wire 48 18) ∧ a (.virt 297) = a (.wire 48 20) ∧ a (.virt 136) = a (.wire 48 21) ∧ a (.virt 136) = a (.wire 48 22) ∧ a (.virt 297) = a (.wire 48 24) ∧ a (.virt 140) = a (.wire 48 25) ∧ a (.wire 48 23) = a (.wire 48 26) ∧ a (.virt 298) = a (.wire 48 28) ∧ a (.wire 48 19) = a (.wire 48 29) ∧ a (.wire 48 19) = a (.wire 48 30) ∧ a (.virt 298) = a (.wire 48 32) ∧ a (.wire 48 27) = a (.wire 48 33) ∧ a (.wire 48 31) = a (.wire 48 34) := by
  have hc : ∀ q ∈ leafCircuit.copies45, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies45, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies46 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 48 35) = a (.wire 43 59) ∧ a (.virt 125) = a (.wire 49 0) ∧ a (.virt 126) = a (.wire 49 1) ∧ a (.virt 127) = a (.wire 49 2) ∧ a (.virt 128) = a (.wire 49 3) ∧ a (.virt 129) = a (.wire 49 4) ∧ a (.virt 130) = a (.wire 49 5) ∧ a (.virt 131) = a (.wire 49 6) ∧ a (.virt 132) = a (.wire 49 7) ∧ a (.virt 13) = a (.wire 49 8) ∧ a (.virt 13) = a (.wire 49 9) ∧ a (.virt 13) = a (.wire 49 10) ∧ a (.virt 13) = a (.wire 49 11) ∧ a (.wire 49 12) = a (.wire 40 40) ∧ a (.virt 386) = a (.wire 40 41) ∧ a (.virt 133) = a (.wire 40 42) ∧ a (.wire 49 13) = a (.wire 40 44) ∧ a (.virt 386) = a (.wire 40 45) ∧ a (.virt 134) = a (.wire 40 46) ∧ a (.wire 49 14) = a (.wire 40 48) ∧ a (.virt 386) = a (.wire 40 49) ∧ a (.virt 135) = a (.wire 40 50) ∧ a (.wire 49 15) = a (.wire 40 52) ∧ a (.virt 386) = a (.wire 40 53) ∧ a (.virt 136) = a (.wire 40 54) ∧ a (.wire 49 16) = a (.wire 40 56) ∧ a (.virt 386) = a (.wire 40 57) ∧ a (.virt 137) = a (.wire 40 58) ∧ a (.wire 49 17) = a (.wire 50 0) ∧ a (.virt 386) = a (.wire 50 1) ∧ a (.virt 138) = a (.wire 50 2) ∧ a (.wire 49 18) = a (.wire 50 4) := by
  have hc : ∀ q ∈ leafCircuit.copies46, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies46, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies47 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 386) = a (.wire 50 5) ∧ a (.virt 139) = a (.wire 50 6) ∧ a (.wire 49 19) = a (.wire 50 8) ∧ a (.virt 386) = a (.wire 50 9) ∧ a (.virt 140) = a (.wire 50 10) ∧ a (.wire 40 43) = a (.wire 51 0) ∧ a (.wire 40 47) = a (.wire 51 1) ∧ a (.wire 40 51) = a (.wire 51 2) ∧ a (.wire 40 55) = a (.wire 51 3) ∧ a (.wire 40 59) = a (.wire 51 4) ∧ a (.wire 50 3) = a (.wire 51 5) ∧ a (.wire 50 7) = a (.wire 51 6) ∧ a (.wire 50 11) = a (.wire 51 7) ∧ a (.wire 49 20) = a (.wire 51 8) ∧ a (.wire 49 21) = a (.wire 51 9) ∧ a (.wire 49 22) = a (.wire 51 10) ∧ a (.wire 49 23) = a (.wire 51 11) ∧ a (.wire 51 12) = a (.wire 50 12) ∧ a (.virt 386) = a (.wire 50 13) ∧ a (.virt 386) = a (.wire 50 14) ∧ a (.wire 50 15) = a (.wire 52 0) ∧ a (.wire 51 13) = a (.wire 52 1) ∧ a (.wire 51 14) = a (.wire 52 2) ∧ a (.wire 51 15) = a (.wire 52 3) ∧ a (.wire 51 16) = a (.wire 52 4) ∧ a (.wire 51 17) = a (.wire 52 5) ∧ a (.wire 51 18) = a (.wire 52 6) ∧ a (.wire 51 19) = a (.wire 52 7) ∧ a (.wire 51 20) = a (.wire 52 8) ∧ a (.wire 51 21) = a (.wire 52 9) ∧ a (.wire 51 22) = a (.wire 52 10) ∧ a (.wire 51 23) = a (.wire 52 11) := by
  have hc : ∀ q ∈ leafCircuit.copies47, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies47, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies48 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 19) = a (.wire 48 36) ∧ a (.wire 43 35) = a (.wire 48 37) ∧ a (.wire 43 35) = a (.wire 48 38) ∧ a (.virt 19) = a (.wire 48 40) ∧ a (.wire 52 12) = a (.wire 48 41) ∧ a (.wire 48 39) = a (.wire 48 42) ∧ a (.virt 19) = a (.wire 48 44) ∧ a (.wire 43 43) = a (.wire 48 45) ∧ a (.wire 43 43) = a (.wire 48 46) ∧ a (.virt 19) = a (.wire 48 48) ∧ a (.wire 52 13) = a (.wire 48 49) ∧ a (.wire 48 47) = a (.wire 48 50) ∧ a (.virt 19) = a (.wire 48 52) ∧ a (.wire 43 51) = a (.wire 48 53) ∧ a (.wire 43 51) = a (.wire 48 54) ∧ a (.virt 19) = a (.wire 48 56) ∧ a (.wire 52 14) = a (.wire 48 57) ∧ a (.wire 48 55) = a (.wire 48 58) ∧ a (.virt 19) = a (.wire 53 0) ∧ a (.wire 43 59) = a (.wire 53 1) ∧ a (.wire 43 59) = a (.wire 53 2) ∧ a (.virt 19) = a (.wire 53 4) ∧ a (.wire 52 15) = a (.wire 53 5) ∧ a (.wire 53 3) = a (.wire 53 6) ∧ a (.virt 299) = a (.wire 53 8) ∧ a (.virt 141) = a (.wire 53 9) ∧ a (.virt 141) = a (.wire 53 10) ∧ a (.virt 299) = a (.wire 53 12) ∧ a (.virt 145) = a (.wire 53 13) ∧ a (.wire 53 11) = a (.wire 53 14) ∧ a (.virt 299) = a (.wire 53 16) ∧ a (.virt 149) = a (.wire 53 17) := by
  have hc : ∀ q ∈ leafCircuit.copies48, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies48, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies49 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 149) = a (.wire 53 18) ∧ a (.virt 299) = a (.wire 53 20) ∧ a (.virt 153) = a (.wire 53 21) ∧ a (.wire 53 19) = a (.wire 53 22) ∧ a (.virt 300) = a (.wire 53 24) ∧ a (.wire 53 15) = a (.wire 53 25) ∧ a (.wire 53 15) = a (.wire 53 26) ∧ a (.virt 300) = a (.wire 53 28) ∧ a (.wire 53 23) = a (.wire 53 29) ∧ a (.wire 53 27) = a (.wire 53 30) ∧ a (.wire 53 31) = a (.wire 48 43) ∧ a (.virt 299) = a (.wire 53 32) ∧ a (.virt 142) = a (.wire 53 33) ∧ a (.virt 142) = a (.wire 53 34) ∧ a (.virt 299) = a (.wire 53 36) ∧ a (.virt 146) = a (.wire 53 37) ∧ a (.wire 53 35) = a (.wire 53 38) ∧ a (.virt 299) = a (.wire 53 40) ∧ a (.virt 150) = a (.wire 53 41) ∧ a (.virt 150) = a (.wire 53 42) ∧ a (.virt 299) = a (.wire 53 44) ∧ a (.virt 154) = a (.wire 53 45) ∧ a (.wire 53 43) = a (.wire 53 46) ∧ a (.virt 300) = a (.wire 53 48) ∧ a (.wire 53 39) = a (.wire 53 49) ∧ a (.wire 53 39) = a (.wire 53 50) ∧ a (.virt 300) = a (.wire 53 52) ∧ a (.wire 53 47) = a (.wire 53 53) ∧ a (.wire 53 51) = a (.wire 53 54) ∧ a (.wire 53 55) = a (.wire 48 51) ∧ a (.virt 299) = a (.wire 53 56) ∧ a (.virt 143) = a (.wire 53 57) := by
  have hc : ∀ q ∈ leafCircuit.copies49, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies49, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies50 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 143) = a (.wire 53 58) ∧ a (.virt 299) = a (.wire 54 0) ∧ a (.virt 147) = a (.wire 54 1) ∧ a (.wire 53 59) = a (.wire 54 2) ∧ a (.virt 299) = a (.wire 54 4) ∧ a (.virt 151) = a (.wire 54 5) ∧ a (.virt 151) = a (.wire 54 6) ∧ a (.virt 299) = a (.wire 54 8) ∧ a (.virt 155) = a (.wire 54 9) ∧ a (.wire 54 7) = a (.wire 54 10) ∧ a (.virt 300) = a (.wire 54 12) ∧ a (.wire 54 3) = a (.wire 54 13) ∧ a (.wire 54 3) = a (.wire 54 14) ∧ a (.virt 300) = a (.wire 54 16) ∧ a (.wire 54 11) = a (.wire 54 17) ∧ a (.wire 54 15) = a (.wire 54 18) ∧ a (.wire 54 19) = a (.wire 48 59) ∧ a (.virt 299) = a (.wire 54 20) ∧ a (.virt 144) = a (.wire 54 21) ∧ a (.virt 144) = a (.wire 54 22) ∧ a (.virt 299) = a (.wire 54 24) ∧ a (.virt 148) = a (.wire 54 25) ∧ a (.wire 54 23) = a (.wire 54 26) ∧ a (.virt 299) = a (.wire 54 28) ∧ a (.virt 152) = a (.wire 54 29) ∧ a (.virt 152) = a (.wire 54 30) ∧ a (.virt 299) = a (.wire 54 32) ∧ a (.virt 156) = a (.wire 54 33) ∧ a (.wire 54 31) = a (.wire 54 34) ∧ a (.virt 300) = a (.wire 54 36) ∧ a (.wire 54 27) = a (.wire 54 37) ∧ a (.wire 54 27) = a (.wire 54 38) := by
  have hc : ∀ q ∈ leafCircuit.copies50, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies50, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies51 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 300) = a (.wire 54 40) ∧ a (.wire 54 35) = a (.wire 54 41) ∧ a (.wire 54 39) = a (.wire 54 42) ∧ a (.wire 54 43) = a (.wire 53 7) ∧ a (.virt 141) = a (.wire 55 0) ∧ a (.virt 142) = a (.wire 55 1) ∧ a (.virt 143) = a (.wire 55 2) ∧ a (.virt 144) = a (.wire 55 3) ∧ a (.virt 145) = a (.wire 55 4) ∧ a (.virt 146) = a (.wire 55 5) ∧ a (.virt 147) = a (.wire 55 6) ∧ a (.virt 148) = a (.wire 55 7) ∧ a (.virt 13) = a (.wire 55 8) ∧ a (.virt 13) = a (.wire 55 9) ∧ a (.virt 13) = a (.wire 55 10) ∧ a (.virt 13) = a (.wire 55 11) ∧ a (.wire 55 12) = a (.wire 50 16) ∧ a (.virt 386) = a (.wire 50 17) ∧ a (.virt 149) = a (.wire 50 18) ∧ a (.wire 55 13) = a (.wire 50 20) ∧ a (.virt 386) = a (.wire 50 21) ∧ a (.virt 150) = a (.wire 50 22) ∧ a (.wire 55 14) = a (.wire 50 24) ∧ a (.virt 386) = a (.wire 50 25) ∧ a (.virt 151) = a (.wire 50 26) ∧ a (.wire 55 15) = a (.wire 50 28) ∧ a (.virt 386) = a (.wire 50 29) ∧ a (.virt 152) = a (.wire 50 30) ∧ a (.wire 55 16) = a (.wire 50 32) ∧ a (.virt 386) = a (.wire 50 33) ∧ a (.virt 153) = a (.wire 50 34) ∧ a (.wire 55 17) = a (.wire 50 36) := by
  have hc : ∀ q ∈ leafCircuit.copies51, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies51, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies52 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 386) = a (.wire 50 37) ∧ a (.virt 154) = a (.wire 50 38) ∧ a (.wire 55 18) = a (.wire 50 40) ∧ a (.virt 386) = a (.wire 50 41) ∧ a (.virt 155) = a (.wire 50 42) ∧ a (.wire 55 19) = a (.wire 50 44) ∧ a (.virt 386) = a (.wire 50 45) ∧ a (.virt 156) = a (.wire 50 46) ∧ a (.wire 50 19) = a (.wire 56 0) ∧ a (.wire 50 23) = a (.wire 56 1) ∧ a (.wire 50 27) = a (.wire 56 2) ∧ a (.wire 50 31) = a (.wire 56 3) ∧ a (.wire 50 35) = a (.wire 56 4) ∧ a (.wire 50 39) = a (.wire 56 5) ∧ a (.wire 50 43) = a (.wire 56 6) ∧ a (.wire 50 47) = a (.wire 56 7) ∧ a (.wire 55 20) = a (.wire 56 8) ∧ a (.wire 55 21) = a (.wire 56 9) ∧ a (.wire 55 22) = a (.wire 56 10) ∧ a (.wire 55 23) = a (.wire 56 11) ∧ a (.wire 56 12) = a (.wire 50 48) ∧ a (.virt 386) = a (.wire 50 49) ∧ a (.virt 386) = a (.wire 50 50) ∧ a (.wire 50 51) = a (.wire 57 0) ∧ a (.wire 56 13) = a (.wire 57 1) ∧ a (.wire 56 14) = a (.wire 57 2) ∧ a (.wire 56 15) = a (.wire 57 3) ∧ a (.wire 56 16) = a (.wire 57 4) ∧ a (.wire 56 17) = a (.wire 57 5) ∧ a (.wire 56 18) = a (.wire 57 6) ∧ a (.wire 56 19) = a (.wire 57 7) ∧ a (.wire 56 20) = a (.wire 57 8) := by
  have hc : ∀ q ∈ leafCircuit.copies52, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies52, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies53 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 56 21) = a (.wire 57 9) ∧ a (.wire 56 22) = a (.wire 57 10) ∧ a (.wire 56 23) = a (.wire 57 11) ∧ a (.virt 20) = a (.wire 54 44) ∧ a (.wire 48 43) = a (.wire 54 45) ∧ a (.wire 48 43) = a (.wire 54 46) ∧ a (.virt 20) = a (.wire 54 48) ∧ a (.wire 57 12) = a (.wire 54 49) ∧ a (.wire 54 47) = a (.wire 54 50) ∧ a (.virt 20) = a (.wire 54 52) ∧ a (.wire 48 51) = a (.wire 54 53) ∧ a (.wire 48 51) = a (.wire 54 54) ∧ a (.virt 20) = a (.wire 54 56) ∧ a (.wire 57 13) = a (.wire 54 57) ∧ a (.wire 54 55) = a (.wire 54 58) ∧ a (.virt 20) = a (.wire 58 0) ∧ a (.wire 48 59) = a (.wire 58 1) ∧ a (.wire 48 59) = a (.wire 58 2) ∧ a (.virt 20) = a (.wire 58 4) ∧ a (.wire 57 14) = a (.wire 58 5) ∧ a (.wire 58 3) = a (.wire 58 6) ∧ a (.virt 20) = a (.wire 58 8) ∧ a (.wire 53 7) = a (.wire 58 9) ∧ a (.wire 53 7) = a (.wire 58 10) ∧ a (.virt 20) = a (.wire 58 12) ∧ a (.wire 57 15) = a (.wire 58 13) ∧ a (.wire 58 11) = a (.wire 58 14) ∧ a (.virt 301) = a (.wire 58 16) ∧ a (.virt 157) = a (.wire 58 17) ∧ a (.virt 157) = a (.wire 58 18) ∧ a (.virt 301) = a (.wire 58 20) ∧ a (.virt 161) = a (.wire 58 21) := by
  have hc : ∀ q ∈ leafCircuit.copies53, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies53, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies54 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 58 19) = a (.wire 58 22) ∧ a (.virt 301) = a (.wire 58 24) ∧ a (.virt 165) = a (.wire 58 25) ∧ a (.virt 165) = a (.wire 58 26) ∧ a (.virt 301) = a (.wire 58 28) ∧ a (.virt 169) = a (.wire 58 29) ∧ a (.wire 58 27) = a (.wire 58 30) ∧ a (.virt 302) = a (.wire 58 32) ∧ a (.wire 58 23) = a (.wire 58 33) ∧ a (.wire 58 23) = a (.wire 58 34) ∧ a (.virt 302) = a (.wire 58 36) ∧ a (.wire 58 31) = a (.wire 58 37) ∧ a (.wire 58 35) = a (.wire 58 38) ∧ a (.wire 58 39) = a (.wire 54 51) ∧ a (.virt 301) = a (.wire 58 40) ∧ a (.virt 158) = a (.wire 58 41) ∧ a (.virt 158) = a (.wire 58 42) ∧ a (.virt 301) = a (.wire 58 44) ∧ a (.virt 162) = a (.wire 58 45) ∧ a (.wire 58 43) = a (.wire 58 46) ∧ a (.virt 301) = a (.wire 58 48) ∧ a (.virt 166) = a (.wire 58 49) ∧ a (.virt 166) = a (.wire 58 50) ∧ a (.virt 301) = a (.wire 58 52) ∧ a (.virt 170) = a (.wire 58 53) ∧ a (.wire 58 51) = a (.wire 58 54) ∧ a (.virt 302) = a (.wire 58 56) ∧ a (.wire 58 47) = a (.wire 58 57) ∧ a (.wire 58 47) = a (.wire 58 58) ∧ a (.virt 302) = a (.wire 59 0) ∧ a (.wire 58 55) = a (.wire 59 1) ∧ a (.wire 58 59) = a (.wire 59 2) := by
  have hc : ∀ q ∈ leafCircuit.copies54, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies54, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies55 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 59 3) = a (.wire 54 59) ∧ a (.virt 301) = a (.wire 59 4) ∧ a (.virt 159) = a (.wire 59 5) ∧ a (.virt 159) = a (.wire 59 6) ∧ a (.virt 301) = a (.wire 59 8) ∧ a (.virt 163) = a (.wire 59 9) ∧ a (.wire 59 7) = a (.wire 59 10) ∧ a (.virt 301) = a (.wire 59 12) ∧ a (.virt 167) = a (.wire 59 13) ∧ a (.virt 167) = a (.wire 59 14) ∧ a (.virt 301) = a (.wire 59 16) ∧ a (.virt 171) = a (.wire 59 17) ∧ a (.wire 59 15) = a (.wire 59 18) ∧ a (.virt 302) = a (.wire 59 20) ∧ a (.wire 59 11) = a (.wire 59 21) ∧ a (.wire 59 11) = a (.wire 59 22) ∧ a (.virt 302) = a (.wire 59 24) ∧ a (.wire 59 19) = a (.wire 59 25) ∧ a (.wire 59 23) = a (.wire 59 26) ∧ a (.wire 59 27) = a (.wire 58 7) ∧ a (.virt 301) = a (.wire 59 28) ∧ a (.virt 160) = a (.wire 59 29) ∧ a (.virt 160) = a (.wire 59 30) ∧ a (.virt 301) = a (.wire 59 32) ∧ a (.virt 164) = a (.wire 59 33) ∧ a (.wire 59 31) = a (.wire 59 34) ∧ a (.virt 301) = a (.wire 59 36) ∧ a (.virt 168) = a (.wire 59 37) ∧ a (.virt 168) = a (.wire 59 38) ∧ a (.virt 301) = a (.wire 59 40) ∧ a (.virt 172) = a (.wire 59 41) ∧ a (.wire 59 39) = a (.wire 59 42) := by
  have hc : ∀ q ∈ leafCircuit.copies55, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies55, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies56 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 302) = a (.wire 59 44) ∧ a (.wire 59 35) = a (.wire 59 45) ∧ a (.wire 59 35) = a (.wire 59 46) ∧ a (.virt 302) = a (.wire 59 48) ∧ a (.wire 59 43) = a (.wire 59 49) ∧ a (.wire 59 47) = a (.wire 59 50) ∧ a (.wire 59 51) = a (.wire 58 15) ∧ a (.virt 157) = a (.wire 60 0) ∧ a (.virt 158) = a (.wire 60 1) ∧ a (.virt 159) = a (.wire 60 2) ∧ a (.virt 160) = a (.wire 60 3) ∧ a (.virt 161) = a (.wire 60 4) ∧ a (.virt 162) = a (.wire 60 5) ∧ a (.virt 163) = a (.wire 60 6) ∧ a (.virt 164) = a (.wire 60 7) ∧ a (.virt 13) = a (.wire 60 8) ∧ a (.virt 13) = a (.wire 60 9) ∧ a (.virt 13) = a (.wire 60 10) ∧ a (.virt 13) = a (.wire 60 11) ∧ a (.wire 60 12) = a (.wire 50 52) ∧ a (.virt 386) = a (.wire 50 53) ∧ a (.virt 165) = a (.wire 50 54) ∧ a (.wire 60 13) = a (.wire 50 56) ∧ a (.virt 386) = a (.wire 50 57) ∧ a (.virt 166) = a (.wire 50 58) ∧ a (.wire 60 14) = a (.wire 61 0) ∧ a (.virt 386) = a (.wire 61 1) ∧ a (.virt 167) = a (.wire 61 2) ∧ a (.wire 60 15) = a (.wire 61 4) ∧ a (.virt 386) = a (.wire 61 5) ∧ a (.virt 168) = a (.wire 61 6) ∧ a (.wire 60 16) = a (.wire 61 8) := by
  have hc : ∀ q ∈ leafCircuit.copies56, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies56, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies57 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 386) = a (.wire 61 9) ∧ a (.virt 169) = a (.wire 61 10) ∧ a (.wire 60 17) = a (.wire 61 12) ∧ a (.virt 386) = a (.wire 61 13) ∧ a (.virt 170) = a (.wire 61 14) ∧ a (.wire 60 18) = a (.wire 61 16) ∧ a (.virt 386) = a (.wire 61 17) ∧ a (.virt 171) = a (.wire 61 18) ∧ a (.wire 60 19) = a (.wire 61 20) ∧ a (.virt 386) = a (.wire 61 21) ∧ a (.virt 172) = a (.wire 61 22) ∧ a (.wire 50 55) = a (.wire 62 0) ∧ a (.wire 50 59) = a (.wire 62 1) ∧ a (.wire 61 3) = a (.wire 62 2) ∧ a (.wire 61 7) = a (.wire 62 3) ∧ a (.wire 61 11) = a (.wire 62 4) ∧ a (.wire 61 15) = a (.wire 62 5) ∧ a (.wire 61 19) = a (.wire 62 6) ∧ a (.wire 61 23) = a (.wire 62 7) ∧ a (.wire 60 20) = a (.wire 62 8) ∧ a (.wire 60 21) = a (.wire 62 9) ∧ a (.wire 60 22) = a (.wire 62 10) ∧ a (.wire 60 23) = a (.wire 62 11) ∧ a (.wire 62 12) = a (.wire 61 24) ∧ a (.virt 386) = a (.wire 61 25) ∧ a (.virt 386) = a (.wire 61 26) ∧ a (.wire 61 27) = a (.wire 63 0) ∧ a (.wire 62 13) = a (.wire 63 1) ∧ a (.wire 62 14) = a (.wire 63 2) ∧ a (.wire 62 15) = a (.wire 63 3) ∧ a (.wire 62 16) = a (.wire 63 4) ∧ a (.wire 62 17) = a (.wire 63 5) := by
  have hc : ∀ q ∈ leafCircuit.copies57, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies57, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies58 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 62 18) = a (.wire 63 6) ∧ a (.wire 62 19) = a (.wire 63 7) ∧ a (.wire 62 20) = a (.wire 63 8) ∧ a (.wire 62 21) = a (.wire 63 9) ∧ a (.wire 62 22) = a (.wire 63 10) ∧ a (.wire 62 23) = a (.wire 63 11) ∧ a (.virt 21) = a (.wire 59 52) ∧ a (.wire 54 51) = a (.wire 59 53) ∧ a (.wire 54 51) = a (.wire 59 54) ∧ a (.virt 21) = a (.wire 59 56) ∧ a (.wire 63 12) = a (.wire 59 57) ∧ a (.wire 59 55) = a (.wire 59 58) ∧ a (.virt 21) = a (.wire 64 0) ∧ a (.wire 54 59) = a (.wire 64 1) ∧ a (.wire 54 59) = a (.wire 64 2) ∧ a (.virt 21) = a (.wire 64 4) ∧ a (.wire 63 13) = a (.wire 64 5) ∧ a (.wire 64 3) = a (.wire 64 6) ∧ a (.virt 21) = a (.wire 64 8) ∧ a (.wire 58 7) = a (.wire 64 9) ∧ a (.wire 58 7) = a (.wire 64 10) ∧ a (.virt 21) = a (.wire 64 12) ∧ a (.wire 63 14) = a (.wire 64 13) ∧ a (.wire 64 11) = a (.wire 64 14) ∧ a (.virt 21) = a (.wire 64 16) ∧ a (.wire 58 15) = a (.wire 64 17) ∧ a (.wire 58 15) = a (.wire 64 18) ∧ a (.virt 21) = a (.wire 64 20) ∧ a (.wire 63 15) = a (.wire 64 21) ∧ a (.wire 64 19) = a (.wire 64 22) ∧ a (.virt 303) = a (.wire 64 24) ∧ a (.virt 173) = a (.wire 64 25) := by
  have hc : ∀ q ∈ leafCircuit.copies58, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies58, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies59 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 173) = a (.wire 64 26) ∧ a (.virt 303) = a (.wire 64 28) ∧ a (.virt 177) = a (.wire 64 29) ∧ a (.wire 64 27) = a (.wire 64 30) ∧ a (.virt 303) = a (.wire 64 32) ∧ a (.virt 181) = a (.wire 64 33) ∧ a (.virt 181) = a (.wire 64 34) ∧ a (.virt 303) = a (.wire 64 36) ∧ a (.virt 185) = a (.wire 64 37) ∧ a (.wire 64 35) = a (.wire 64 38) ∧ a (.virt 304) = a (.wire 64 40) ∧ a (.wire 64 31) = a (.wire 64 41) ∧ a (.wire 64 31) = a (.wire 64 42) ∧ a (.virt 304) = a (.wire 64 44) ∧ a (.wire 64 39) = a (.wire 64 45) ∧ a (.wire 64 43) = a (.wire 64 46) ∧ a (.wire 64 47) = a (.wire 59 59) ∧ a (.virt 303) = a (.wire 64 48) ∧ a (.virt 174) = a (.wire 64 49) ∧ a (.virt 174) = a (.wire 64 50) ∧ a (.virt 303) = a (.wire 64 52) ∧ a (.virt 178) = a (.wire 64 53) ∧ a (.wire 64 51) = a (.wire 64 54) ∧ a (.virt 303) = a (.wire 64 56) ∧ a (.virt 182) = a (.wire 64 57) ∧ a (.virt 182) = a (.wire 64 58) ∧ a (.virt 303) = a (.wire 65 0) ∧ a (.virt 186) = a (.wire 65 1) ∧ a (.wire 64 59) = a (.wire 65 2) ∧ a (.virt 304) = a (.wire 65 4) ∧ a (.wire 64 55) = a (.wire 65 5) ∧ a (.wire 64 55) = a (.wire 65 6) := by
  have hc : ∀ q ∈ leafCircuit.copies59, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies59, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies60 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 304) = a (.wire 65 8) ∧ a (.wire 65 3) = a (.wire 65 9) ∧ a (.wire 65 7) = a (.wire 65 10) ∧ a (.wire 65 11) = a (.wire 64 7) ∧ a (.virt 303) = a (.wire 65 12) ∧ a (.virt 175) = a (.wire 65 13) ∧ a (.virt 175) = a (.wire 65 14) ∧ a (.virt 303) = a (.wire 65 16) ∧ a (.virt 179) = a (.wire 65 17) ∧ a (.wire 65 15) = a (.wire 65 18) ∧ a (.virt 303) = a (.wire 65 20) ∧ a (.virt 183) = a (.wire 65 21) ∧ a (.virt 183) = a (.wire 65 22) ∧ a (.virt 303) = a (.wire 65 24) ∧ a (.virt 187) = a (.wire 65 25) ∧ a (.wire 65 23) = a (.wire 65 26) ∧ a (.virt 304) = a (.wire 65 28) ∧ a (.wire 65 19) = a (.wire 65 29) ∧ a (.wire 65 19) = a (.wire 65 30) ∧ a (.virt 304) = a (.wire 65 32) ∧ a (.wire 65 27) = a (.wire 65 33) ∧ a (.wire 65 31) = a (.wire 65 34) ∧ a (.wire 65 35) = a (.wire 64 15) ∧ a (.virt 303) = a (.wire 65 36) ∧ a (.virt 176) = a (.wire 65 37) ∧ a (.virt 176) = a (.wire 65 38) ∧ a (.virt 303) = a (.wire 65 40) ∧ a (.virt 180) = a (.wire 65 41) ∧ a (.wire 65 39) = a (.wire 65 42) ∧ a (.virt 303) = a (.wire 65 44) ∧ a (.virt 184) = a (.wire 65 45) ∧ a (.virt 184) = a (.wire 65 46) := by
  have hc : ∀ q ∈ leafCircuit.copies60, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies60, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies61 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 303) = a (.wire 65 48) ∧ a (.virt 188) = a (.wire 65 49) ∧ a (.wire 65 47) = a (.wire 65 50) ∧ a (.virt 304) = a (.wire 65 52) ∧ a (.wire 65 43) = a (.wire 65 53) ∧ a (.wire 65 43) = a (.wire 65 54) ∧ a (.virt 304) = a (.wire 65 56) ∧ a (.wire 65 51) = a (.wire 65 57) ∧ a (.wire 65 55) = a (.wire 65 58) ∧ a (.wire 65 59) = a (.wire 64 23) ∧ a (.virt 173) = a (.wire 66 0) ∧ a (.virt 174) = a (.wire 66 1) ∧ a (.virt 175) = a (.wire 66 2) ∧ a (.virt 176) = a (.wire 66 3) ∧ a (.virt 177) = a (.wire 66 4) ∧ a (.virt 178) = a (.wire 66 5) ∧ a (.virt 179) = a (.wire 66 6) ∧ a (.virt 180) = a (.wire 66 7) ∧ a (.virt 13) = a (.wire 66 8) ∧ a (.virt 13) = a (.wire 66 9) ∧ a (.virt 13) = a (.wire 66 10) ∧ a (.virt 13) = a (.wire 66 11) ∧ a (.wire 66 12) = a (.wire 61 28) ∧ a (.virt 386) = a (.wire 61 29) ∧ a (.virt 181) = a (.wire 61 30) ∧ a (.wire 66 13) = a (.wire 61 32) ∧ a (.virt 386) = a (.wire 61 33) ∧ a (.virt 182) = a (.wire 61 34) ∧ a (.wire 66 14) = a (.wire 61 36) ∧ a (.virt 386) = a (.wire 61 37) ∧ a (.virt 183) = a (.wire 61 38) ∧ a (.wire 66 15) = a (.wire 61 40) := by
  have hc : ∀ q ∈ leafCircuit.copies61, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies61, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies62 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 386) = a (.wire 61 41) ∧ a (.virt 184) = a (.wire 61 42) ∧ a (.wire 66 16) = a (.wire 61 44) ∧ a (.virt 386) = a (.wire 61 45) ∧ a (.virt 185) = a (.wire 61 46) ∧ a (.wire 66 17) = a (.wire 61 48) ∧ a (.virt 386) = a (.wire 61 49) ∧ a (.virt 186) = a (.wire 61 50) ∧ a (.wire 66 18) = a (.wire 61 52) ∧ a (.virt 386) = a (.wire 61 53) ∧ a (.virt 187) = a (.wire 61 54) ∧ a (.wire 66 19) = a (.wire 61 56) ∧ a (.virt 386) = a (.wire 61 57) ∧ a (.virt 188) = a (.wire 61 58) ∧ a (.wire 61 31) = a (.wire 67 0) ∧ a (.wire 61 35) = a (.wire 67 1) ∧ a (.wire 61 39) = a (.wire 67 2) ∧ a (.wire 61 43) = a (.wire 67 3) ∧ a (.wire 61 47) = a (.wire 67 4) ∧ a (.wire 61 51) = a (.wire 67 5) ∧ a (.wire 61 55) = a (.wire 67 6) ∧ a (.wire 61 59) = a (.wire 67 7) ∧ a (.wire 66 20) = a (.wire 67 8) ∧ a (.wire 66 21) = a (.wire 67 9) ∧ a (.wire 66 22) = a (.wire 67 10) ∧ a (.wire 66 23) = a (.wire 67 11) ∧ a (.wire 67 12) = a (.wire 68 0) ∧ a (.virt 386) = a (.wire 68 1) ∧ a (.virt 386) = a (.wire 68 2) ∧ a (.wire 68 3) = a (.wire 69 0) ∧ a (.wire 67 13) = a (.wire 69 1) ∧ a (.wire 67 14) = a (.wire 69 2) := by
  have hc : ∀ q ∈ leafCircuit.copies62, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies62, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies63 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 67 15) = a (.wire 69 3) ∧ a (.wire 67 16) = a (.wire 69 4) ∧ a (.wire 67 17) = a (.wire 69 5) ∧ a (.wire 67 18) = a (.wire 69 6) ∧ a (.wire 67 19) = a (.wire 69 7) ∧ a (.wire 67 20) = a (.wire 69 8) ∧ a (.wire 67 21) = a (.wire 69 9) ∧ a (.wire 67 22) = a (.wire 69 10) ∧ a (.wire 67 23) = a (.wire 69 11) ∧ a (.virt 22) = a (.wire 70 0) ∧ a (.wire 59 59) = a (.wire 70 1) ∧ a (.wire 59 59) = a (.wire 70 2) ∧ a (.virt 22) = a (.wire 70 4) ∧ a (.wire 69 12) = a (.wire 70 5) ∧ a (.wire 70 3) = a (.wire 70 6) ∧ a (.virt 22) = a (.wire 70 8) ∧ a (.wire 64 7) = a (.wire 70 9) ∧ a (.wire 64 7) = a (.wire 70 10) ∧ a (.virt 22) = a (.wire 70 12) ∧ a (.wire 69 13) = a (.wire 70 13) ∧ a (.wire 70 11) = a (.wire 70 14) ∧ a (.virt 22) = a (.wire 70 16) ∧ a (.wire 64 15) = a (.wire 70 17) ∧ a (.wire 64 15) = a (.wire 70 18) ∧ a (.virt 22) = a (.wire 70 20) ∧ a (.wire 69 14) = a (.wire 70 21) ∧ a (.wire 70 19) = a (.wire 70 22) ∧ a (.virt 22) = a (.wire 70 24) ∧ a (.wire 64 23) = a (.wire 70 25) ∧ a (.wire 64 23) = a (.wire 70 26) ∧ a (.virt 22) = a (.wire 70 28) ∧ a (.wire 69 15) = a (.wire 70 29) := by
  have hc : ∀ q ∈ leafCircuit.copies63, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies63, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies64 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 70 27) = a (.wire 70 30) ∧ a (.virt 305) = a (.wire 70 32) ∧ a (.virt 189) = a (.wire 70 33) ∧ a (.virt 189) = a (.wire 70 34) ∧ a (.virt 305) = a (.wire 70 36) ∧ a (.virt 193) = a (.wire 70 37) ∧ a (.wire 70 35) = a (.wire 70 38) ∧ a (.virt 305) = a (.wire 70 40) ∧ a (.virt 197) = a (.wire 70 41) ∧ a (.virt 197) = a (.wire 70 42) ∧ a (.virt 305) = a (.wire 70 44) ∧ a (.virt 201) = a (.wire 70 45) ∧ a (.wire 70 43) = a (.wire 70 46) ∧ a (.virt 306) = a (.wire 70 48) ∧ a (.wire 70 39) = a (.wire 70 49) ∧ a (.wire 70 39) = a (.wire 70 50) ∧ a (.virt 306) = a (.wire 70 52) ∧ a (.wire 70 47) = a (.wire 70 53) ∧ a (.wire 70 51) = a (.wire 70 54) ∧ a (.wire 70 55) = a (.wire 70 7) ∧ a (.virt 305) = a (.wire 70 56) ∧ a (.virt 190) = a (.wire 70 57) ∧ a (.virt 190) = a (.wire 70 58) ∧ a (.virt 305) = a (.wire 71 0) ∧ a (.virt 194) = a (.wire 71 1) ∧ a (.wire 70 59) = a (.wire 71 2) ∧ a (.virt 305) = a (.wire 71 4) ∧ a (.virt 198) = a (.wire 71 5) ∧ a (.virt 198) = a (.wire 71 6) ∧ a (.virt 305) = a (.wire 71 8) ∧ a (.virt 202) = a (.wire 71 9) ∧ a (.wire 71 7) = a (.wire 71 10) := by
  have hc : ∀ q ∈ leafCircuit.copies64, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies64, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies65 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 306) = a (.wire 71 12) ∧ a (.wire 71 3) = a (.wire 71 13) ∧ a (.wire 71 3) = a (.wire 71 14) ∧ a (.virt 306) = a (.wire 71 16) ∧ a (.wire 71 11) = a (.wire 71 17) ∧ a (.wire 71 15) = a (.wire 71 18) ∧ a (.wire 71 19) = a (.wire 70 15) ∧ a (.virt 305) = a (.wire 71 20) ∧ a (.virt 191) = a (.wire 71 21) ∧ a (.virt 191) = a (.wire 71 22) ∧ a (.virt 305) = a (.wire 71 24) ∧ a (.virt 195) = a (.wire 71 25) ∧ a (.wire 71 23) = a (.wire 71 26) ∧ a (.virt 305) = a (.wire 71 28) ∧ a (.virt 199) = a (.wire 71 29) ∧ a (.virt 199) = a (.wire 71 30) ∧ a (.virt 305) = a (.wire 71 32) ∧ a (.virt 203) = a (.wire 71 33) ∧ a (.wire 71 31) = a (.wire 71 34) ∧ a (.virt 306) = a (.wire 71 36) ∧ a (.wire 71 27) = a (.wire 71 37) ∧ a (.wire 71 27) = a (.wire 71 38) ∧ a (.virt 306) = a (.wire 71 40) ∧ a (.wire 71 35) = a (.wire 71 41) ∧ a (.wire 71 39) = a (.wire 71 42) ∧ a (.wire 71 43) = a (.wire 70 23) ∧ a (.virt 305) = a (.wire 71 44) ∧ a (.virt 192) = a (.wire 71 45) ∧ a (.virt 192) = a (.wire 71 46) ∧ a (.virt 305) = a (.wire 71 48) ∧ a (.virt 196) = a (.wire 71 49) ∧ a (.wire 71 47) = a (.wire 71 50) := by
  have hc : ∀ q ∈ leafCircuit.copies65, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies65, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies66 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 305) = a (.wire 71 52) ∧ a (.virt 200) = a (.wire 71 53) ∧ a (.virt 200) = a (.wire 71 54) ∧ a (.virt 305) = a (.wire 71 56) ∧ a (.virt 204) = a (.wire 71 57) ∧ a (.wire 71 55) = a (.wire 71 58) ∧ a (.virt 306) = a (.wire 72 0) ∧ a (.wire 71 51) = a (.wire 72 1) ∧ a (.wire 71 51) = a (.wire 72 2) ∧ a (.virt 306) = a (.wire 72 4) ∧ a (.wire 71 59) = a (.wire 72 5) ∧ a (.wire 72 3) = a (.wire 72 6) ∧ a (.wire 72 7) = a (.wire 70 31) ∧ a (.virt 189) = a (.wire 73 0) ∧ a (.virt 190) = a (.wire 73 1) ∧ a (.virt 191) = a (.wire 73 2) ∧ a (.virt 192) = a (.wire 73 3) ∧ a (.virt 193) = a (.wire 73 4) ∧ a (.virt 194) = a (.wire 73 5) ∧ a (.virt 195) = a (.wire 73 6) ∧ a (.virt 196) = a (.wire 73 7) ∧ a (.virt 13) = a (.wire 73 8) ∧ a (.virt 13) = a (.wire 73 9) ∧ a (.virt 13) = a (.wire 73 10) ∧ a (.virt 13) = a (.wire 73 11) ∧ a (.wire 73 12) = a (.wire 68 4) ∧ a (.virt 386) = a (.wire 68 5) ∧ a (.virt 197) = a (.wire 68 6) ∧ a (.wire 73 13) = a (.wire 68 8) ∧ a (.virt 386) = a (.wire 68 9) ∧ a (.virt 198) = a (.wire 68 10) ∧ a (.wire 73 14) = a (.wire 68 12) := by
  have hc : ∀ q ∈ leafCircuit.copies66, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies66, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies67 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 386) = a (.wire 68 13) ∧ a (.virt 199) = a (.wire 68 14) ∧ a (.wire 73 15) = a (.wire 68 16) ∧ a (.virt 386) = a (.wire 68 17) ∧ a (.virt 200) = a (.wire 68 18) ∧ a (.wire 73 16) = a (.wire 68 20) ∧ a (.virt 386) = a (.wire 68 21) ∧ a (.virt 201) = a (.wire 68 22) ∧ a (.wire 73 17) = a (.wire 68 24) ∧ a (.virt 386) = a (.wire 68 25) ∧ a (.virt 202) = a (.wire 68 26) ∧ a (.wire 73 18) = a (.wire 68 28) ∧ a (.virt 386) = a (.wire 68 29) ∧ a (.virt 203) = a (.wire 68 30) ∧ a (.wire 73 19) = a (.wire 68 32) ∧ a (.virt 386) = a (.wire 68 33) ∧ a (.virt 204) = a (.wire 68 34) ∧ a (.wire 68 7) = a (.wire 74 0) ∧ a (.wire 68 11) = a (.wire 74 1) ∧ a (.wire 68 15) = a (.wire 74 2) ∧ a (.wire 68 19) = a (.wire 74 3) ∧ a (.wire 68 23) = a (.wire 74 4) ∧ a (.wire 68 27) = a (.wire 74 5) ∧ a (.wire 68 31) = a (.wire 74 6) ∧ a (.wire 68 35) = a (.wire 74 7) ∧ a (.wire 73 20) = a (.wire 74 8) ∧ a (.wire 73 21) = a (.wire 74 9) ∧ a (.wire 73 22) = a (.wire 74 10) ∧ a (.wire 73 23) = a (.wire 74 11) ∧ a (.wire 74 12) = a (.wire 68 36) ∧ a (.virt 386) = a (.wire 68 37) ∧ a (.virt 386) = a (.wire 68 38) := by
  have hc : ∀ q ∈ leafCircuit.copies67, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies67, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies68 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 68 39) = a (.wire 75 0) ∧ a (.wire 74 13) = a (.wire 75 1) ∧ a (.wire 74 14) = a (.wire 75 2) ∧ a (.wire 74 15) = a (.wire 75 3) ∧ a (.wire 74 16) = a (.wire 75 4) ∧ a (.wire 74 17) = a (.wire 75 5) ∧ a (.wire 74 18) = a (.wire 75 6) ∧ a (.wire 74 19) = a (.wire 75 7) ∧ a (.wire 74 20) = a (.wire 75 8) ∧ a (.wire 74 21) = a (.wire 75 9) ∧ a (.wire 74 22) = a (.wire 75 10) ∧ a (.wire 74 23) = a (.wire 75 11) ∧ a (.virt 23) = a (.wire 72 8) ∧ a (.wire 70 7) = a (.wire 72 9) ∧ a (.wire 70 7) = a (.wire 72 10) ∧ a (.virt 23) = a (.wire 72 12) ∧ a (.wire 75 12) = a (.wire 72 13) ∧ a (.wire 72 11) = a (.wire 72 14) ∧ a (.virt 23) = a (.wire 72 16) ∧ a (.wire 70 15) = a (.wire 72 17) ∧ a (.wire 70 15) = a (.wire 72 18) ∧ a (.virt 23) = a (.wire 72 20) ∧ a (.wire 75 13) = a (.wire 72 21) ∧ a (.wire 72 19) = a (.wire 72 22) ∧ a (.virt 23) = a (.wire 72 24) ∧ a (.wire 70 23) = a (.wire 72 25) ∧ a (.wire 70 23) = a (.wire 72 26) ∧ a (.virt 23) = a (.wire 72 28) ∧ a (.wire 75 14) = a (.wire 72 29) ∧ a (.wire 72 27) = a (.wire 72 30) ∧ a (.virt 23) = a (.wire 72 32) ∧ a (.wire 70 31) = a (.wire 72 33) := by
  have hc : ∀ q ∈ leafCircuit.copies68, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies68, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies69 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 70 31) = a (.wire 72 34) ∧ a (.virt 23) = a (.wire 72 36) ∧ a (.wire 75 15) = a (.wire 72 37) ∧ a (.wire 72 35) = a (.wire 72 38) ∧ a (.virt 307) = a (.wire 72 40) ∧ a (.virt 205) = a (.wire 72 41) ∧ a (.virt 205) = a (.wire 72 42) ∧ a (.virt 307) = a (.wire 72 44) ∧ a (.virt 209) = a (.wire 72 45) ∧ a (.wire 72 43) = a (.wire 72 46) ∧ a (.virt 307) = a (.wire 72 48) ∧ a (.virt 213) = a (.wire 72 49) ∧ a (.virt 213) = a (.wire 72 50) ∧ a (.virt 307) = a (.wire 72 52) ∧ a (.virt 217) = a (.wire 72 53) ∧ a (.wire 72 51) = a (.wire 72 54) ∧ a (.virt 308) = a (.wire 72 56) ∧ a (.wire 72 47) = a (.wire 72 57) ∧ a (.wire 72 47) = a (.wire 72 58) ∧ a (.virt 308) = a (.wire 76 0) ∧ a (.wire 72 55) = a (.wire 76 1) ∧ a (.wire 72 59) = a (.wire 76 2) ∧ a (.wire 76 3) = a (.wire 72 15) ∧ a (.virt 307) = a (.wire 76 4) ∧ a (.virt 206) = a (.wire 76 5) ∧ a (.virt 206) = a (.wire 76 6) ∧ a (.virt 307) = a (.wire 76 8) ∧ a (.virt 210) = a (.wire 76 9) ∧ a (.wire 76 7) = a (.wire 76 10) ∧ a (.virt 307) = a (.wire 76 12) ∧ a (.virt 214) = a (.wire 76 13) ∧ a (.virt 214) = a (.wire 76 14) := by
  have hc : ∀ q ∈ leafCircuit.copies69, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies69, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies70 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 307) = a (.wire 76 16) ∧ a (.virt 218) = a (.wire 76 17) ∧ a (.wire 76 15) = a (.wire 76 18) ∧ a (.virt 308) = a (.wire 76 20) ∧ a (.wire 76 11) = a (.wire 76 21) ∧ a (.wire 76 11) = a (.wire 76 22) ∧ a (.virt 308) = a (.wire 76 24) ∧ a (.wire 76 19) = a (.wire 76 25) ∧ a (.wire 76 23) = a (.wire 76 26) ∧ a (.wire 76 27) = a (.wire 72 23) ∧ a (.virt 307) = a (.wire 76 28) ∧ a (.virt 207) = a (.wire 76 29) ∧ a (.virt 207) = a (.wire 76 30) ∧ a (.virt 307) = a (.wire 76 32) ∧ a (.virt 211) = a (.wire 76 33) ∧ a (.wire 76 31) = a (.wire 76 34) ∧ a (.virt 307) = a (.wire 76 36) ∧ a (.virt 215) = a (.wire 76 37) ∧ a (.virt 215) = a (.wire 76 38) ∧ a (.virt 307) = a (.wire 76 40) ∧ a (.virt 219) = a (.wire 76 41) ∧ a (.wire 76 39) = a (.wire 76 42) ∧ a (.virt 308) = a (.wire 76 44) ∧ a (.wire 76 35) = a (.wire 76 45) ∧ a (.wire 76 35) = a (.wire 76 46) ∧ a (.virt 308) = a (.wire 76 48) ∧ a (.wire 76 43) = a (.wire 76 49) ∧ a (.wire 76 47) = a (.wire 76 50) ∧ a (.wire 76 51) = a (.wire 72 31) ∧ a (.virt 307) = a (.wire 76 52) ∧ a (.virt 208) = a (.wire 76 53) ∧ a (.virt 208) = a (.wire 76 54) := by
  have hc : ∀ q ∈ leafCircuit.copies70, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies70, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies71 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 307) = a (.wire 76 56) ∧ a (.virt 212) = a (.wire 76 57) ∧ a (.wire 76 55) = a (.wire 76 58) ∧ a (.virt 307) = a (.wire 77 0) ∧ a (.virt 216) = a (.wire 77 1) ∧ a (.virt 216) = a (.wire 77 2) ∧ a (.virt 307) = a (.wire 77 4) ∧ a (.virt 220) = a (.wire 77 5) ∧ a (.wire 77 3) = a (.wire 77 6) ∧ a (.virt 308) = a (.wire 77 8) ∧ a (.wire 76 59) = a (.wire 77 9) ∧ a (.wire 76 59) = a (.wire 77 10) ∧ a (.virt 308) = a (.wire 77 12) ∧ a (.wire 77 7) = a (.wire 77 13) ∧ a (.wire 77 11) = a (.wire 77 14) ∧ a (.wire 77 15) = a (.wire 72 39) ∧ a (.virt 205) = a (.wire 78 0) ∧ a (.virt 206) = a (.wire 78 1) ∧ a (.virt 207) = a (.wire 78 2) ∧ a (.virt 208) = a (.wire 78 3) ∧ a (.virt 209) = a (.wire 78 4) ∧ a (.virt 210) = a (.wire 78 5) ∧ a (.virt 211) = a (.wire 78 6) ∧ a (.virt 212) = a (.wire 78 7) ∧ a (.virt 13) = a (.wire 78 8) ∧ a (.virt 13) = a (.wire 78 9) ∧ a (.virt 13) = a (.wire 78 10) ∧ a (.virt 13) = a (.wire 78 11) ∧ a (.wire 78 12) = a (.wire 68 40) ∧ a (.virt 386) = a (.wire 68 41) ∧ a (.virt 213) = a (.wire 68 42) ∧ a (.wire 78 13) = a (.wire 68 44) := by
  have hc : ∀ q ∈ leafCircuit.copies71, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies71, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies72 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 386) = a (.wire 68 45) ∧ a (.virt 214) = a (.wire 68 46) ∧ a (.wire 78 14) = a (.wire 68 48) ∧ a (.virt 386) = a (.wire 68 49) ∧ a (.virt 215) = a (.wire 68 50) ∧ a (.wire 78 15) = a (.wire 68 52) ∧ a (.virt 386) = a (.wire 68 53) ∧ a (.virt 216) = a (.wire 68 54) ∧ a (.wire 78 16) = a (.wire 68 56) ∧ a (.virt 386) = a (.wire 68 57) ∧ a (.virt 217) = a (.wire 68 58) ∧ a (.wire 78 17) = a (.wire 79 0) ∧ a (.virt 386) = a (.wire 79 1) ∧ a (.virt 218) = a (.wire 79 2) ∧ a (.wire 78 18) = a (.wire 79 4) ∧ a (.virt 386) = a (.wire 79 5) ∧ a (.virt 219) = a (.wire 79 6) ∧ a (.wire 78 19) = a (.wire 79 8) ∧ a (.virt 386) = a (.wire 79 9) ∧ a (.virt 220) = a (.wire 79 10) ∧ a (.wire 68 43) = a (.wire 80 0) ∧ a (.wire 68 47) = a (.wire 80 1) ∧ a (.wire 68 51) = a (.wire 80 2) ∧ a (.wire 68 55) = a (.wire 80 3) ∧ a (.wire 68 59) = a (.wire 80 4) ∧ a (.wire 79 3) = a (.wire 80 5) ∧ a (.wire 79 7) = a (.wire 80 6) ∧ a (.wire 79 11) = a (.wire 80 7) ∧ a (.wire 78 20) = a (.wire 80 8) ∧ a (.wire 78 21) = a (.wire 80 9) ∧ a (.wire 78 22) = a (.wire 80 10) ∧ a (.wire 78 23) = a (.wire 80 11) := by
  have hc : ∀ q ∈ leafCircuit.copies72, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies72, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies73 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 80 12) = a (.wire 79 12) ∧ a (.virt 386) = a (.wire 79 13) ∧ a (.virt 386) = a (.wire 79 14) ∧ a (.wire 79 15) = a (.wire 81 0) ∧ a (.wire 80 13) = a (.wire 81 1) ∧ a (.wire 80 14) = a (.wire 81 2) ∧ a (.wire 80 15) = a (.wire 81 3) ∧ a (.wire 80 16) = a (.wire 81 4) ∧ a (.wire 80 17) = a (.wire 81 5) ∧ a (.wire 80 18) = a (.wire 81 6) ∧ a (.wire 80 19) = a (.wire 81 7) ∧ a (.wire 80 20) = a (.wire 81 8) ∧ a (.wire 80 21) = a (.wire 81 9) ∧ a (.wire 80 22) = a (.wire 81 10) ∧ a (.wire 80 23) = a (.wire 81 11) ∧ a (.virt 24) = a (.wire 77 16) ∧ a (.wire 72 15) = a (.wire 77 17) ∧ a (.wire 72 15) = a (.wire 77 18) ∧ a (.virt 24) = a (.wire 77 20) ∧ a (.wire 81 12) = a (.wire 77 21) ∧ a (.wire 77 19) = a (.wire 77 22) ∧ a (.virt 24) = a (.wire 77 24) ∧ a (.wire 72 23) = a (.wire 77 25) ∧ a (.wire 72 23) = a (.wire 77 26) ∧ a (.virt 24) = a (.wire 77 28) ∧ a (.wire 81 13) = a (.wire 77 29) ∧ a (.wire 77 27) = a (.wire 77 30) ∧ a (.virt 24) = a (.wire 77 32) ∧ a (.wire 72 31) = a (.wire 77 33) ∧ a (.wire 72 31) = a (.wire 77 34) ∧ a (.virt 24) = a (.wire 77 36) ∧ a (.wire 81 14) = a (.wire 77 37) := by
  have hc : ∀ q ∈ leafCircuit.copies73, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies73, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies74 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 77 35) = a (.wire 77 38) ∧ a (.virt 24) = a (.wire 77 40) ∧ a (.wire 72 39) = a (.wire 77 41) ∧ a (.wire 72 39) = a (.wire 77 42) ∧ a (.virt 24) = a (.wire 77 44) ∧ a (.wire 81 15) = a (.wire 77 45) ∧ a (.wire 77 43) = a (.wire 77 46) ∧ a (.virt 309) = a (.wire 77 48) ∧ a (.virt 221) = a (.wire 77 49) ∧ a (.virt 221) = a (.wire 77 50) ∧ a (.virt 309) = a (.wire 77 52) ∧ a (.virt 225) = a (.wire 77 53) ∧ a (.wire 77 51) = a (.wire 77 54) ∧ a (.virt 309) = a (.wire 77 56) ∧ a (.virt 229) = a (.wire 77 57) ∧ a (.virt 229) = a (.wire 77 58) ∧ a (.virt 309) = a (.wire 82 0) ∧ a (.virt 233) = a (.wire 82 1) ∧ a (.wire 77 59) = a (.wire 82 2) ∧ a (.virt 310) = a (.wire 82 4) ∧ a (.wire 77 55) = a (.wire 82 5) ∧ a (.wire 77 55) = a (.wire 82 6) ∧ a (.virt 310) = a (.wire 82 8) ∧ a (.wire 82 3) = a (.wire 82 9) ∧ a (.wire 82 7) = a (.wire 82 10) ∧ a (.wire 82 11) = a (.wire 77 23) ∧ a (.virt 309) = a (.wire 82 12) ∧ a (.virt 222) = a (.wire 82 13) ∧ a (.virt 222) = a (.wire 82 14) ∧ a (.virt 309) = a (.wire 82 16) ∧ a (.virt 226) = a (.wire 82 17) ∧ a (.wire 82 15) = a (.wire 82 18) := by
  have hc : ∀ q ∈ leafCircuit.copies74, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies74, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies75 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 309) = a (.wire 82 20) ∧ a (.virt 230) = a (.wire 82 21) ∧ a (.virt 230) = a (.wire 82 22) ∧ a (.virt 309) = a (.wire 82 24) ∧ a (.virt 234) = a (.wire 82 25) ∧ a (.wire 82 23) = a (.wire 82 26) ∧ a (.virt 310) = a (.wire 82 28) ∧ a (.wire 82 19) = a (.wire 82 29) ∧ a (.wire 82 19) = a (.wire 82 30) ∧ a (.virt 310) = a (.wire 82 32) ∧ a (.wire 82 27) = a (.wire 82 33) ∧ a (.wire 82 31) = a (.wire 82 34) ∧ a (.wire 82 35) = a (.wire 77 31) ∧ a (.virt 309) = a (.wire 82 36) ∧ a (.virt 223) = a (.wire 82 37) ∧ a (.virt 223) = a (.wire 82 38) ∧ a (.virt 309) = a (.wire 82 40) ∧ a (.virt 227) = a (.wire 82 41) ∧ a (.wire 82 39) = a (.wire 82 42) ∧ a (.virt 309) = a (.wire 82 44) ∧ a (.virt 231) = a (.wire 82 45) ∧ a (.virt 231) = a (.wire 82 46) ∧ a (.virt 309) = a (.wire 82 48) ∧ a (.virt 235) = a (.wire 82 49) ∧ a (.wire 82 47) = a (.wire 82 50) ∧ a (.virt 310) = a (.wire 82 52) ∧ a (.wire 82 43) = a (.wire 82 53) ∧ a (.wire 82 43) = a (.wire 82 54) ∧ a (.virt 310) = a (.wire 82 56) ∧ a (.wire 82 51) = a (.wire 82 57) ∧ a (.wire 82 55) = a (.wire 82 58) ∧ a (.wire 82 59) = a (.wire 77 39) := by
  have hc : ∀ q ∈ leafCircuit.copies75, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies75, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies76 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 309) = a (.wire 83 0) ∧ a (.virt 224) = a (.wire 83 1) ∧ a (.virt 224) = a (.wire 83 2) ∧ a (.virt 309) = a (.wire 83 4) ∧ a (.virt 228) = a (.wire 83 5) ∧ a (.wire 83 3) = a (.wire 83 6) ∧ a (.virt 309) = a (.wire 83 8) ∧ a (.virt 232) = a (.wire 83 9) ∧ a (.virt 232) = a (.wire 83 10) ∧ a (.virt 309) = a (.wire 83 12) ∧ a (.virt 236) = a (.wire 83 13) ∧ a (.wire 83 11) = a (.wire 83 14) ∧ a (.virt 310) = a (.wire 83 16) ∧ a (.wire 83 7) = a (.wire 83 17) ∧ a (.wire 83 7) = a (.wire 83 18) ∧ a (.virt 310) = a (.wire 83 20) ∧ a (.wire 83 15) = a (.wire 83 21) ∧ a (.wire 83 19) = a (.wire 83 22) ∧ a (.wire 83 23) = a (.wire 77 47) ∧ a (.virt 221) = a (.wire 84 0) ∧ a (.virt 222) = a (.wire 84 1) ∧ a (.virt 223) = a (.wire 84 2) ∧ a (.virt 224) = a (.wire 84 3) ∧ a (.virt 225) = a (.wire 84 4) ∧ a (.virt 226) = a (.wire 84 5) ∧ a (.virt 227) = a (.wire 84 6) ∧ a (.virt 228) = a (.wire 84 7) ∧ a (.virt 13) = a (.wire 84 8) ∧ a (.virt 13) = a (.wire 84 9) ∧ a (.virt 13) = a (.wire 84 10) ∧ a (.virt 13) = a (.wire 84 11) ∧ a (.wire 84 12) = a (.wire 79 16) := by
  have hc : ∀ q ∈ leafCircuit.copies76, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies76, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies77 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 386) = a (.wire 79 17) ∧ a (.virt 229) = a (.wire 79 18) ∧ a (.wire 84 13) = a (.wire 79 20) ∧ a (.virt 386) = a (.wire 79 21) ∧ a (.virt 230) = a (.wire 79 22) ∧ a (.wire 84 14) = a (.wire 79 24) ∧ a (.virt 386) = a (.wire 79 25) ∧ a (.virt 231) = a (.wire 79 26) ∧ a (.wire 84 15) = a (.wire 79 28) ∧ a (.virt 386) = a (.wire 79 29) ∧ a (.virt 232) = a (.wire 79 30) ∧ a (.wire 84 16) = a (.wire 79 32) ∧ a (.virt 386) = a (.wire 79 33) ∧ a (.virt 233) = a (.wire 79 34) ∧ a (.wire 84 17) = a (.wire 79 36) ∧ a (.virt 386) = a (.wire 79 37) ∧ a (.virt 234) = a (.wire 79 38) ∧ a (.wire 84 18) = a (.wire 79 40) ∧ a (.virt 386) = a (.wire 79 41) ∧ a (.virt 235) = a (.wire 79 42) ∧ a (.wire 84 19) = a (.wire 79 44) ∧ a (.virt 386) = a (.wire 79 45) ∧ a (.virt 236) = a (.wire 79 46) ∧ a (.wire 79 19) = a (.wire 85 0) ∧ a (.wire 79 23) = a (.wire 85 1) ∧ a (.wire 79 27) = a (.wire 85 2) ∧ a (.wire 79 31) = a (.wire 85 3) ∧ a (.wire 79 35) = a (.wire 85 4) ∧ a (.wire 79 39) = a (.wire 85 5) ∧ a (.wire 79 43) = a (.wire 85 6) ∧ a (.wire 79 47) = a (.wire 85 7) ∧ a (.wire 84 20) = a (.wire 85 8) := by
  have hc : ∀ q ∈ leafCircuit.copies77, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies77, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies78 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 84 21) = a (.wire 85 9) ∧ a (.wire 84 22) = a (.wire 85 10) ∧ a (.wire 84 23) = a (.wire 85 11) ∧ a (.wire 85 12) = a (.wire 79 48) ∧ a (.virt 386) = a (.wire 79 49) ∧ a (.virt 386) = a (.wire 79 50) ∧ a (.wire 79 51) = a (.wire 86 0) ∧ a (.wire 85 13) = a (.wire 86 1) ∧ a (.wire 85 14) = a (.wire 86 2) ∧ a (.wire 85 15) = a (.wire 86 3) ∧ a (.wire 85 16) = a (.wire 86 4) ∧ a (.wire 85 17) = a (.wire 86 5) ∧ a (.wire 85 18) = a (.wire 86 6) ∧ a (.wire 85 19) = a (.wire 86 7) ∧ a (.wire 85 20) = a (.wire 86 8) ∧ a (.wire 85 21) = a (.wire 86 9) ∧ a (.wire 85 22) = a (.wire 86 10) ∧ a (.wire 85 23) = a (.wire 86 11) ∧ a (.virt 25) = a (.wire 83 24) ∧ a (.wire 77 23) = a (.wire 83 25) ∧ a (.wire 77 23) = a (.wire 83 26) ∧ a (.virt 25) = a (.wire 83 28) ∧ a (.wire 86 12) = a (.wire 83 29) ∧ a (.wire 83 27) = a (.wire 83 30) ∧ a (.virt 25) = a (.wire 83 32) ∧ a (.wire 77 31) = a (.wire 83 33) ∧ a (.wire 77 31) = a (.wire 83 34) ∧ a (.virt 25) = a (.wire 83 36) ∧ a (.wire 86 13) = a (.wire 83 37) ∧ a (.wire 83 35) = a (.wire 83 38) ∧ a (.virt 25) = a (.wire 83 40) ∧ a (.wire 77 39) = a (.wire 83 41) := by
  have hc : ∀ q ∈ leafCircuit.copies78, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies78, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies79 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 77 39) = a (.wire 83 42) ∧ a (.virt 25) = a (.wire 83 44) ∧ a (.wire 86 14) = a (.wire 83 45) ∧ a (.wire 83 43) = a (.wire 83 46) ∧ a (.virt 25) = a (.wire 83 48) ∧ a (.wire 77 47) = a (.wire 83 49) ∧ a (.wire 77 47) = a (.wire 83 50) ∧ a (.virt 25) = a (.wire 83 52) ∧ a (.wire 86 15) = a (.wire 83 53) ∧ a (.wire 83 51) = a (.wire 83 54) ∧ a (.virt 311) = a (.wire 83 56) ∧ a (.virt 237) = a (.wire 83 57) ∧ a (.virt 237) = a (.wire 83 58) ∧ a (.virt 311) = a (.wire 87 0) ∧ a (.virt 241) = a (.wire 87 1) ∧ a (.wire 83 59) = a (.wire 87 2) ∧ a (.virt 311) = a (.wire 87 4) ∧ a (.virt 245) = a (.wire 87 5) ∧ a (.virt 245) = a (.wire 87 6) ∧ a (.virt 311) = a (.wire 87 8) ∧ a (.virt 249) = a (.wire 87 9) ∧ a (.wire 87 7) = a (.wire 87 10) ∧ a (.virt 312) = a (.wire 87 12) ∧ a (.wire 87 3) = a (.wire 87 13) ∧ a (.wire 87 3) = a (.wire 87 14) ∧ a (.virt 312) = a (.wire 87 16) ∧ a (.wire 87 11) = a (.wire 87 17) ∧ a (.wire 87 15) = a (.wire 87 18) ∧ a (.wire 87 19) = a (.wire 83 31) ∧ a (.virt 311) = a (.wire 87 20) ∧ a (.virt 238) = a (.wire 87 21) ∧ a (.virt 238) = a (.wire 87 22) := by
  have hc : ∀ q ∈ leafCircuit.copies79, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies79, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies80 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 311) = a (.wire 87 24) ∧ a (.virt 242) = a (.wire 87 25) ∧ a (.wire 87 23) = a (.wire 87 26) ∧ a (.virt 311) = a (.wire 87 28) ∧ a (.virt 246) = a (.wire 87 29) ∧ a (.virt 246) = a (.wire 87 30) ∧ a (.virt 311) = a (.wire 87 32) ∧ a (.virt 250) = a (.wire 87 33) ∧ a (.wire 87 31) = a (.wire 87 34) ∧ a (.virt 312) = a (.wire 87 36) ∧ a (.wire 87 27) = a (.wire 87 37) ∧ a (.wire 87 27) = a (.wire 87 38) ∧ a (.virt 312) = a (.wire 87 40) ∧ a (.wire 87 35) = a (.wire 87 41) ∧ a (.wire 87 39) = a (.wire 87 42) ∧ a (.wire 87 43) = a (.wire 83 39) ∧ a (.virt 311) = a (.wire 87 44) ∧ a (.virt 239) = a (.wire 87 45) ∧ a (.virt 239) = a (.wire 87 46) ∧ a (.virt 311) = a (.wire 87 48) ∧ a (.virt 243) = a (.wire 87 49) ∧ a (.wire 87 47) = a (.wire 87 50) ∧ a (.virt 311) = a (.wire 87 52) ∧ a (.virt 247) = a (.wire 87 53) ∧ a (.virt 247) = a (.wire 87 54) ∧ a (.virt 311) = a (.wire 87 56) ∧ a (.virt 251) = a (.wire 87 57) ∧ a (.wire 87 55) = a (.wire 87 58) ∧ a (.virt 312) = a (.wire 88 0) ∧ a (.wire 87 51) = a (.wire 88 1) ∧ a (.wire 87 51) = a (.wire 88 2) ∧ a (.virt 312) = a (.wire 88 4) := by
  have hc : ∀ q ∈ leafCircuit.copies80, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies80, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies81 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 87 59) = a (.wire 88 5) ∧ a (.wire 88 3) = a (.wire 88 6) ∧ a (.wire 88 7) = a (.wire 83 47) ∧ a (.virt 311) = a (.wire 88 8) ∧ a (.virt 240) = a (.wire 88 9) ∧ a (.virt 240) = a (.wire 88 10) ∧ a (.virt 311) = a (.wire 88 12) ∧ a (.virt 244) = a (.wire 88 13) ∧ a (.wire 88 11) = a (.wire 88 14) ∧ a (.virt 311) = a (.wire 88 16) ∧ a (.virt 248) = a (.wire 88 17) ∧ a (.virt 248) = a (.wire 88 18) ∧ a (.virt 311) = a (.wire 88 20) ∧ a (.virt 252) = a (.wire 88 21) ∧ a (.wire 88 19) = a (.wire 88 22) ∧ a (.virt 312) = a (.wire 88 24) ∧ a (.wire 88 15) = a (.wire 88 25) ∧ a (.wire 88 15) = a (.wire 88 26) ∧ a (.virt 312) = a (.wire 88 28) ∧ a (.wire 88 23) = a (.wire 88 29) ∧ a (.wire 88 27) = a (.wire 88 30) ∧ a (.wire 88 31) = a (.wire 83 55) ∧ a (.virt 237) = a (.wire 89 0) ∧ a (.virt 238) = a (.wire 89 1) ∧ a (.virt 239) = a (.wire 89 2) ∧ a (.virt 240) = a (.wire 89 3) ∧ a (.virt 241) = a (.wire 89 4) ∧ a (.virt 242) = a (.wire 89 5) ∧ a (.virt 243) = a (.wire 89 6) ∧ a (.virt 244) = a (.wire 89 7) ∧ a (.virt 13) = a (.wire 89 8) ∧ a (.virt 13) = a (.wire 89 9) := by
  have hc : ∀ q ∈ leafCircuit.copies81, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies81, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies82 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 13) = a (.wire 89 10) ∧ a (.virt 13) = a (.wire 89 11) ∧ a (.wire 89 12) = a (.wire 79 52) ∧ a (.virt 386) = a (.wire 79 53) ∧ a (.virt 245) = a (.wire 79 54) ∧ a (.wire 89 13) = a (.wire 79 56) ∧ a (.virt 386) = a (.wire 79 57) ∧ a (.virt 246) = a (.wire 79 58) ∧ a (.wire 89 14) = a (.wire 90 0) ∧ a (.virt 386) = a (.wire 90 1) ∧ a (.virt 247) = a (.wire 90 2) ∧ a (.wire 89 15) = a (.wire 90 4) ∧ a (.virt 386) = a (.wire 90 5) ∧ a (.virt 248) = a (.wire 90 6) ∧ a (.wire 89 16) = a (.wire 90 8) ∧ a (.virt 386) = a (.wire 90 9) ∧ a (.virt 249) = a (.wire 90 10) ∧ a (.wire 89 17) = a (.wire 90 12) ∧ a (.virt 386) = a (.wire 90 13) ∧ a (.virt 250) = a (.wire 90 14) ∧ a (.wire 89 18) = a (.wire 90 16) ∧ a (.virt 386) = a (.wire 90 17) ∧ a (.virt 251) = a (.wire 90 18) ∧ a (.wire 89 19) = a (.wire 90 20) ∧ a (.virt 386) = a (.wire 90 21) ∧ a (.virt 252) = a (.wire 90 22) ∧ a (.wire 79 55) = a (.wire 91 0) ∧ a (.wire 79 59) = a (.wire 91 1) ∧ a (.wire 90 3) = a (.wire 91 2) ∧ a (.wire 90 7) = a (.wire 91 3) ∧ a (.wire 90 11) = a (.wire 91 4) ∧ a (.wire 90 15) = a (.wire 91 5) := by
  have hc : ∀ q ∈ leafCircuit.copies82, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies82, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies83 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 90 19) = a (.wire 91 6) ∧ a (.wire 90 23) = a (.wire 91 7) ∧ a (.wire 89 20) = a (.wire 91 8) ∧ a (.wire 89 21) = a (.wire 91 9) ∧ a (.wire 89 22) = a (.wire 91 10) ∧ a (.wire 89 23) = a (.wire 91 11) ∧ a (.wire 91 12) = a (.wire 90 24) ∧ a (.virt 386) = a (.wire 90 25) ∧ a (.virt 386) = a (.wire 90 26) ∧ a (.wire 90 27) = a (.wire 92 0) ∧ a (.wire 91 13) = a (.wire 92 1) ∧ a (.wire 91 14) = a (.wire 92 2) ∧ a (.wire 91 15) = a (.wire 92 3) ∧ a (.wire 91 16) = a (.wire 92 4) ∧ a (.wire 91 17) = a (.wire 92 5) ∧ a (.wire 91 18) = a (.wire 92 6) ∧ a (.wire 91 19) = a (.wire 92 7) ∧ a (.wire 91 20) = a (.wire 92 8) ∧ a (.wire 91 21) = a (.wire 92 9) ∧ a (.wire 91 22) = a (.wire 92 10) ∧ a (.wire 91 23) = a (.wire 92 11) ∧ a (.virt 26) = a (.wire 88 32) ∧ a (.wire 83 31) = a (.wire 88 33) ∧ a (.wire 83 31) = a (.wire 88 34) ∧ a (.virt 26) = a (.wire 88 36) ∧ a (.wire 92 12) = a (.wire 88 37) ∧ a (.wire 88 35) = a (.wire 88 38) ∧ a (.virt 26) = a (.wire 88 40) ∧ a (.wire 83 39) = a (.wire 88 41) ∧ a (.wire 83 39) = a (.wire 88 42) ∧ a (.virt 26) = a (.wire 88 44) ∧ a (.wire 92 13) = a (.wire 88 45) := by
  have hc : ∀ q ∈ leafCircuit.copies83, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies83, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies84 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 88 43) = a (.wire 88 46) ∧ a (.virt 26) = a (.wire 88 48) ∧ a (.wire 83 47) = a (.wire 88 49) ∧ a (.wire 83 47) = a (.wire 88 50) ∧ a (.virt 26) = a (.wire 88 52) ∧ a (.wire 92 14) = a (.wire 88 53) ∧ a (.wire 88 51) = a (.wire 88 54) ∧ a (.virt 26) = a (.wire 88 56) ∧ a (.wire 83 55) = a (.wire 88 57) ∧ a (.wire 83 55) = a (.wire 88 58) ∧ a (.virt 26) = a (.wire 93 0) ∧ a (.wire 92 15) = a (.wire 93 1) ∧ a (.wire 88 59) = a (.wire 93 2) ∧ a (.virt 313) = a (.wire 93 4) ∧ a (.virt 253) = a (.wire 93 5) ∧ a (.virt 253) = a (.wire 93 6) ∧ a (.virt 313) = a (.wire 93 8) ∧ a (.virt 257) = a (.wire 93 9) ∧ a (.wire 93 7) = a (.wire 93 10) ∧ a (.virt 313) = a (.wire 93 12) ∧ a (.virt 261) = a (.wire 93 13) ∧ a (.virt 261) = a (.wire 93 14) ∧ a (.virt 313) = a (.wire 93 16) ∧ a (.virt 265) = a (.wire 93 17) ∧ a (.wire 93 15) = a (.wire 93 18) ∧ a (.virt 314) = a (.wire 93 20) ∧ a (.wire 93 11) = a (.wire 93 21) ∧ a (.wire 93 11) = a (.wire 93 22) ∧ a (.virt 314) = a (.wire 93 24) ∧ a (.wire 93 19) = a (.wire 93 25) ∧ a (.wire 93 23) = a (.wire 93 26) ∧ a (.wire 93 27) = a (.wire 88 39) := by
  have hc : ∀ q ∈ leafCircuit.copies84, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies84, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies85 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 313) = a (.wire 93 28) ∧ a (.virt 254) = a (.wire 93 29) ∧ a (.virt 254) = a (.wire 93 30) ∧ a (.virt 313) = a (.wire 93 32) ∧ a (.virt 258) = a (.wire 93 33) ∧ a (.wire 93 31) = a (.wire 93 34) ∧ a (.virt 313) = a (.wire 93 36) ∧ a (.virt 262) = a (.wire 93 37) ∧ a (.virt 262) = a (.wire 93 38) ∧ a (.virt 313) = a (.wire 93 40) ∧ a (.virt 266) = a (.wire 93 41) ∧ a (.wire 93 39) = a (.wire 93 42) ∧ a (.virt 314) = a (.wire 93 44) ∧ a (.wire 93 35) = a (.wire 93 45) ∧ a (.wire 93 35) = a (.wire 93 46) ∧ a (.virt 314) = a (.wire 93 48) ∧ a (.wire 93 43) = a (.wire 93 49) ∧ a (.wire 93 47) = a (.wire 93 50) ∧ a (.wire 93 51) = a (.wire 88 47) ∧ a (.virt 313) = a (.wire 93 52) ∧ a (.virt 255) = a (.wire 93 53) ∧ a (.virt 255) = a (.wire 93 54) ∧ a (.virt 313) = a (.wire 93 56) ∧ a (.virt 259) = a (.wire 93 57) ∧ a (.wire 93 55) = a (.wire 93 58) ∧ a (.virt 313) = a (.wire 94 0) ∧ a (.virt 263) = a (.wire 94 1) ∧ a (.virt 263) = a (.wire 94 2) ∧ a (.virt 313) = a (.wire 94 4) ∧ a (.virt 267) = a (.wire 94 5) ∧ a (.wire 94 3) = a (.wire 94 6) ∧ a (.virt 314) = a (.wire 94 8) := by
  have hc : ∀ q ∈ leafCircuit.copies85, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies85, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies86 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 93 59) = a (.wire 94 9) ∧ a (.wire 93 59) = a (.wire 94 10) ∧ a (.virt 314) = a (.wire 94 12) ∧ a (.wire 94 7) = a (.wire 94 13) ∧ a (.wire 94 11) = a (.wire 94 14) ∧ a (.wire 94 15) = a (.wire 88 55) ∧ a (.virt 313) = a (.wire 94 16) ∧ a (.virt 256) = a (.wire 94 17) ∧ a (.virt 256) = a (.wire 94 18) ∧ a (.virt 313) = a (.wire 94 20) ∧ a (.virt 260) = a (.wire 94 21) ∧ a (.wire 94 19) = a (.wire 94 22) ∧ a (.virt 313) = a (.wire 94 24) ∧ a (.virt 264) = a (.wire 94 25) ∧ a (.virt 264) = a (.wire 94 26) ∧ a (.virt 313) = a (.wire 94 28) ∧ a (.virt 268) = a (.wire 94 29) ∧ a (.wire 94 27) = a (.wire 94 30) ∧ a (.virt 314) = a (.wire 94 32) ∧ a (.wire 94 23) = a (.wire 94 33) ∧ a (.wire 94 23) = a (.wire 94 34) ∧ a (.virt 314) = a (.wire 94 36) ∧ a (.wire 94 31) = a (.wire 94 37) ∧ a (.wire 94 35) = a (.wire 94 38) ∧ a (.wire 94 39) = a (.wire 93 3) ∧ a (.virt 253) = a (.wire 95 0) ∧ a (.virt 254) = a (.wire 95 1) ∧ a (.virt 255) = a (.wire 95 2) ∧ a (.virt 256) = a (.wire 95 3) ∧ a (.virt 257) = a (.wire 95 4) ∧ a (.virt 258) = a (.wire 95 5) ∧ a (.virt 259) = a (.wire 95 6) := by
  have hc : ∀ q ∈ leafCircuit.copies86, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies86, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies87 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 260) = a (.wire 95 7) ∧ a (.virt 13) = a (.wire 95 8) ∧ a (.virt 13) = a (.wire 95 9) ∧ a (.virt 13) = a (.wire 95 10) ∧ a (.virt 13) = a (.wire 95 11) ∧ a (.wire 95 12) = a (.wire 90 28) ∧ a (.virt 386) = a (.wire 90 29) ∧ a (.virt 261) = a (.wire 90 30) ∧ a (.wire 95 13) = a (.wire 90 32) ∧ a (.virt 386) = a (.wire 90 33) ∧ a (.virt 262) = a (.wire 90 34) ∧ a (.wire 95 14) = a (.wire 90 36) ∧ a (.virt 386) = a (.wire 90 37) ∧ a (.virt 263) = a (.wire 90 38) ∧ a (.wire 95 15) = a (.wire 90 40) ∧ a (.virt 386) = a (.wire 90 41) ∧ a (.virt 264) = a (.wire 90 42) ∧ a (.wire 95 16) = a (.wire 90 44) ∧ a (.virt 386) = a (.wire 90 45) ∧ a (.virt 265) = a (.wire 90 46) ∧ a (.wire 95 17) = a (.wire 90 48) ∧ a (.virt 386) = a (.wire 90 49) ∧ a (.virt 266) = a (.wire 90 50) ∧ a (.wire 95 18) = a (.wire 90 52) ∧ a (.virt 386) = a (.wire 90 53) ∧ a (.virt 267) = a (.wire 90 54) ∧ a (.wire 95 19) = a (.wire 90 56) ∧ a (.virt 386) = a (.wire 90 57) ∧ a (.virt 268) = a (.wire 90 58) ∧ a (.wire 90 31) = a (.wire 96 0) ∧ a (.wire 90 35) = a (.wire 96 1) ∧ a (.wire 90 39) = a (.wire 96 2) := by
  have hc : ∀ q ∈ leafCircuit.copies87, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies87, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies88 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 90 43) = a (.wire 96 3) ∧ a (.wire 90 47) = a (.wire 96 4) ∧ a (.wire 90 51) = a (.wire 96 5) ∧ a (.wire 90 55) = a (.wire 96 6) ∧ a (.wire 90 59) = a (.wire 96 7) ∧ a (.wire 95 20) = a (.wire 96 8) ∧ a (.wire 95 21) = a (.wire 96 9) ∧ a (.wire 95 22) = a (.wire 96 10) ∧ a (.wire 95 23) = a (.wire 96 11) ∧ a (.wire 96 12) = a (.wire 97 0) ∧ a (.virt 386) = a (.wire 97 1) ∧ a (.virt 386) = a (.wire 97 2) ∧ a (.wire 97 3) = a (.wire 98 0) ∧ a (.wire 96 13) = a (.wire 98 1) ∧ a (.wire 96 14) = a (.wire 98 2) ∧ a (.wire 96 15) = a (.wire 98 3) ∧ a (.wire 96 16) = a (.wire 98 4) ∧ a (.wire 96 17) = a (.wire 98 5) ∧ a (.wire 96 18) = a (.wire 98 6) ∧ a (.wire 96 19) = a (.wire 98 7) ∧ a (.wire 96 20) = a (.wire 98 8) ∧ a (.wire 96 21) = a (.wire 98 9) ∧ a (.wire 96 22) = a (.wire 98 10) ∧ a (.wire 96 23) = a (.wire 98 11) ∧ a (.virt 27) = a (.wire 94 40) ∧ a (.wire 88 39) = a (.wire 94 41) ∧ a (.wire 88 39) = a (.wire 94 42) ∧ a (.virt 27) = a (.wire 94 44) ∧ a (.wire 98 12) = a (.wire 94 45) ∧ a (.wire 94 43) = a (.wire 94 46) ∧ a (.virt 27) = a (.wire 94 48) ∧ a (.wire 88 47) = a (.wire 94 49) := by
  have hc : ∀ q ∈ leafCircuit.copies88, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies88, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies89 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 88 47) = a (.wire 94 50) ∧ a (.virt 27) = a (.wire 94 52) ∧ a (.wire 98 13) = a (.wire 94 53) ∧ a (.wire 94 51) = a (.wire 94 54) ∧ a (.virt 27) = a (.wire 94 56) ∧ a (.wire 88 55) = a (.wire 94 57) ∧ a (.wire 88 55) = a (.wire 94 58) ∧ a (.virt 27) = a (.wire 99 0) ∧ a (.wire 98 14) = a (.wire 99 1) ∧ a (.wire 94 59) = a (.wire 99 2) ∧ a (.virt 27) = a (.wire 99 4) ∧ a (.wire 93 3) = a (.wire 99 5) ∧ a (.wire 93 3) = a (.wire 99 6) ∧ a (.virt 27) = a (.wire 99 8) ∧ a (.wire 98 15) = a (.wire 99 9) ∧ a (.wire 99 7) = a (.wire 99 10) ∧ a (.virt 315) = a (.wire 99 12) ∧ a (.virt 269) = a (.wire 99 13) ∧ a (.virt 269) = a (.wire 99 14) ∧ a (.virt 315) = a (.wire 99 16) ∧ a (.virt 273) = a (.wire 99 17) ∧ a (.wire 99 15) = a (.wire 99 18) ∧ a (.virt 315) = a (.wire 99 20) ∧ a (.virt 277) = a (.wire 99 21) ∧ a (.virt 277) = a (.wire 99 22) ∧ a (.virt 315) = a (.wire 99 24) ∧ a (.virt 281) = a (.wire 99 25) ∧ a (.wire 99 23) = a (.wire 99 26) ∧ a (.virt 316) = a (.wire 99 28) ∧ a (.wire 99 19) = a (.wire 99 29) ∧ a (.wire 99 19) = a (.wire 99 30) ∧ a (.virt 316) = a (.wire 99 32) := by
  have hc : ∀ q ∈ leafCircuit.copies89, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies89, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies90 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 99 27) = a (.wire 99 33) ∧ a (.wire 99 31) = a (.wire 99 34) ∧ a (.wire 99 35) = a (.wire 94 47) ∧ a (.virt 315) = a (.wire 99 36) ∧ a (.virt 270) = a (.wire 99 37) ∧ a (.virt 270) = a (.wire 99 38) ∧ a (.virt 315) = a (.wire 99 40) ∧ a (.virt 274) = a (.wire 99 41) ∧ a (.wire 99 39) = a (.wire 99 42) ∧ a (.virt 315) = a (.wire 99 44) ∧ a (.virt 278) = a (.wire 99 45) ∧ a (.virt 278) = a (.wire 99 46) ∧ a (.virt 315) = a (.wire 99 48) ∧ a (.virt 282) = a (.wire 99 49) ∧ a (.wire 99 47) = a (.wire 99 50) ∧ a (.virt 316) = a (.wire 99 52) ∧ a (.wire 99 43) = a (.wire 99 53) ∧ a (.wire 99 43) = a (.wire 99 54) ∧ a (.virt 316) = a (.wire 99 56) ∧ a (.wire 99 51) = a (.wire 99 57) ∧ a (.wire 99 55) = a (.wire 99 58) ∧ a (.wire 99 59) = a (.wire 94 55) ∧ a (.virt 315) = a (.wire 100 0) ∧ a (.virt 271) = a (.wire 100 1) ∧ a (.virt 271) = a (.wire 100 2) ∧ a (.virt 315) = a (.wire 100 4) ∧ a (.virt 275) = a (.wire 100 5) ∧ a (.wire 100 3) = a (.wire 100 6) ∧ a (.virt 315) = a (.wire 100 8) ∧ a (.virt 279) = a (.wire 100 9) ∧ a (.virt 279) = a (.wire 100 10) ∧ a (.virt 315) = a (.wire 100 12) := by
  have hc : ∀ q ∈ leafCircuit.copies90, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies90, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies91 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 283) = a (.wire 100 13) ∧ a (.wire 100 11) = a (.wire 100 14) ∧ a (.virt 316) = a (.wire 100 16) ∧ a (.wire 100 7) = a (.wire 100 17) ∧ a (.wire 100 7) = a (.wire 100 18) ∧ a (.virt 316) = a (.wire 100 20) ∧ a (.wire 100 15) = a (.wire 100 21) ∧ a (.wire 100 19) = a (.wire 100 22) ∧ a (.wire 100 23) = a (.wire 99 3) ∧ a (.virt 315) = a (.wire 100 24) ∧ a (.virt 272) = a (.wire 100 25) ∧ a (.virt 272) = a (.wire 100 26) ∧ a (.virt 315) = a (.wire 100 28) ∧ a (.virt 276) = a (.wire 100 29) ∧ a (.wire 100 27) = a (.wire 100 30) ∧ a (.virt 315) = a (.wire 100 32) ∧ a (.virt 280) = a (.wire 100 33) ∧ a (.virt 280) = a (.wire 100 34) ∧ a (.virt 315) = a (.wire 100 36) ∧ a (.virt 284) = a (.wire 100 37) ∧ a (.wire 100 35) = a (.wire 100 38) ∧ a (.virt 316) = a (.wire 100 40) ∧ a (.wire 100 31) = a (.wire 100 41) ∧ a (.wire 100 31) = a (.wire 100 42) ∧ a (.virt 316) = a (.wire 100 44) ∧ a (.wire 100 39) = a (.wire 100 45) ∧ a (.wire 100 43) = a (.wire 100 46) ∧ a (.wire 100 47) = a (.wire 99 11) ∧ a (.virt 269) = a (.wire 101 0) ∧ a (.virt 270) = a (.wire 101 1) ∧ a (.virt 271) = a (.wire 101 2) ∧ a (.virt 272) = a (.wire 101 3) := by
  have hc : ∀ q ∈ leafCircuit.copies91, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies91, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies92 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 273) = a (.wire 101 4) ∧ a (.virt 274) = a (.wire 101 5) ∧ a (.virt 275) = a (.wire 101 6) ∧ a (.virt 276) = a (.wire 101 7) ∧ a (.virt 13) = a (.wire 101 8) ∧ a (.virt 13) = a (.wire 101 9) ∧ a (.virt 13) = a (.wire 101 10) ∧ a (.virt 13) = a (.wire 101 11) ∧ a (.wire 101 12) = a (.wire 97 4) ∧ a (.virt 386) = a (.wire 97 5) ∧ a (.virt 277) = a (.wire 97 6) ∧ a (.wire 101 13) = a (.wire 97 8) ∧ a (.virt 386) = a (.wire 97 9) ∧ a (.virt 278) = a (.wire 97 10) ∧ a (.wire 101 14) = a (.wire 97 12) ∧ a (.virt 386) = a (.wire 97 13) ∧ a (.virt 279) = a (.wire 97 14) ∧ a (.wire 101 15) = a (.wire 97 16) ∧ a (.virt 386) = a (.wire 97 17) ∧ a (.virt 280) = a (.wire 97 18) ∧ a (.wire 101 16) = a (.wire 97 20) ∧ a (.virt 386) = a (.wire 97 21) ∧ a (.virt 281) = a (.wire 97 22) ∧ a (.wire 101 17) = a (.wire 97 24) ∧ a (.virt 386) = a (.wire 97 25) ∧ a (.virt 282) = a (.wire 97 26) ∧ a (.wire 101 18) = a (.wire 97 28) ∧ a (.virt 386) = a (.wire 97 29) ∧ a (.virt 283) = a (.wire 97 30) ∧ a (.wire 101 19) = a (.wire 97 32) ∧ a (.virt 386) = a (.wire 97 33) ∧ a (.virt 284) = a (.wire 97 34) := by
  have hc : ∀ q ∈ leafCircuit.copies92, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies92, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies93 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 97 7) = a (.wire 102 0) ∧ a (.wire 97 11) = a (.wire 102 1) ∧ a (.wire 97 15) = a (.wire 102 2) ∧ a (.wire 97 19) = a (.wire 102 3) ∧ a (.wire 97 23) = a (.wire 102 4) ∧ a (.wire 97 27) = a (.wire 102 5) ∧ a (.wire 97 31) = a (.wire 102 6) ∧ a (.wire 97 35) = a (.wire 102 7) ∧ a (.wire 101 20) = a (.wire 102 8) ∧ a (.wire 101 21) = a (.wire 102 9) ∧ a (.wire 101 22) = a (.wire 102 10) ∧ a (.wire 101 23) = a (.wire 102 11) ∧ a (.wire 102 12) = a (.wire 97 36) ∧ a (.virt 386) = a (.wire 97 37) ∧ a (.virt 386) = a (.wire 97 38) ∧ a (.wire 97 39) = a (.wire 103 0) ∧ a (.wire 102 13) = a (.wire 103 1) ∧ a (.wire 102 14) = a (.wire 103 2) ∧ a (.wire 102 15) = a (.wire 103 3) ∧ a (.wire 102 16) = a (.wire 103 4) ∧ a (.wire 102 17) = a (.wire 103 5) ∧ a (.wire 102 18) = a (.wire 103 6) ∧ a (.wire 102 19) = a (.wire 103 7) ∧ a (.wire 102 20) = a (.wire 103 8) ∧ a (.wire 102 21) = a (.wire 103 9) ∧ a (.wire 102 22) = a (.wire 103 10) ∧ a (.wire 102 23) = a (.wire 103 11) ∧ a (.virt 28) = a (.wire 100 48) ∧ a (.wire 94 47) = a (.wire 100 49) ∧ a (.wire 94 47) = a (.wire 100 50) ∧ a (.virt 28) = a (.wire 100 52) ∧ a (.wire 103 12) = a (.wire 100 53) := by
  have hc : ∀ q ∈ leafCircuit.copies93, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies93, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies94 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 100 51) = a (.wire 100 54) ∧ a (.virt 28) = a (.wire 100 56) ∧ a (.wire 94 55) = a (.wire 100 57) ∧ a (.wire 94 55) = a (.wire 100 58) ∧ a (.virt 28) = a (.wire 104 0) ∧ a (.wire 103 13) = a (.wire 104 1) ∧ a (.wire 100 59) = a (.wire 104 2) ∧ a (.virt 28) = a (.wire 104 4) ∧ a (.wire 99 3) = a (.wire 104 5) ∧ a (.wire 99 3) = a (.wire 104 6) ∧ a (.virt 28) = a (.wire 104 8) ∧ a (.wire 103 14) = a (.wire 104 9) ∧ a (.wire 104 7) = a (.wire 104 10) ∧ a (.virt 28) = a (.wire 104 12) ∧ a (.wire 99 11) = a (.wire 104 13) ∧ a (.wire 99 11) = a (.wire 104 14) ∧ a (.virt 28) = a (.wire 104 16) ∧ a (.wire 103 15) = a (.wire 104 17) ∧ a (.wire 104 15) = a (.wire 104 18) ∧ a (.wire 105 33) = a (.virt 13) ∧ a (.wire 105 34) = a (.virt 13) ∧ a (.wire 105 35) = a (.virt 13) ∧ a (.wire 105 36) = a (.virt 13) ∧ a (.wire 105 37) = a (.virt 13) ∧ a (.wire 105 38) = a (.virt 13) ∧ a (.wire 105 39) = a (.virt 13) ∧ a (.wire 105 40) = a (.virt 13) ∧ a (.wire 105 41) = a (.virt 13) ∧ a (.wire 105 42) = a (.virt 13) ∧ a (.wire 105 43) = a (.virt 13) ∧ a (.wire 105 44) = a (.virt 13) ∧ a (.wire 105 45) = a (.virt 13) := by
  have hc : ∀ q ∈ leafCircuit.copies94, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies94, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies95 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 105 46) = a (.virt 13) ∧ a (.wire 105 47) = a (.virt 13) ∧ a (.wire 105 48) = a (.virt 13) ∧ a (.wire 105 49) = a (.virt 13) ∧ a (.wire 105 50) = a (.virt 13) ∧ a (.wire 105 51) = a (.virt 13) ∧ a (.wire 105 52) = a (.virt 13) ∧ a (.wire 105 53) = a (.virt 13) ∧ a (.wire 105 54) = a (.virt 13) ∧ a (.wire 105 55) = a (.virt 13) ∧ a (.wire 105 56) = a (.virt 13) ∧ a (.wire 105 57) = a (.virt 13) ∧ a (.wire 105 58) = a (.virt 13) ∧ a (.wire 105 59) = a (.virt 13) ∧ a (.wire 105 0) = a (.virt 343) ∧ a (.virt 321) = a (.virt 331) ∧ a (.virt 322) = a (.virt 332) ∧ a (.virt 323) = a (.virt 333) ∧ a (.virt 324) = a (.virt 334) ∧ a (.virt 325) = a (.virt 5) ∧ a (.virt 326) = a (.virt 6) ∧ a (.virt 327) = a (.virt 1) ∧ a (.virt 328) = a (.virt 2) ∧ a (.virt 329) = a (.virt 3) ∧ a (.virt 330) = a (.virt 4) ∧ a (.virt 352) = a (.virt 8) ∧ a (.virt 353) = a (.virt 9) ∧ a (.virt 354) = a (.virt 10) ∧ a (.virt 355) = a (.virt 11) ∧ a (.virt 386) = a (.wire 104 20) ∧ a (.virt 386) = a (.wire 104 21) ∧ a (.virt 388) = a (.wire 104 22) := by
  have hc : ∀ q ∈ leafCircuit.copies95, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies95, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies96 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 388) = a (.wire 106 0) ∧ a (.virt 335) = a (.wire 106 1) ∧ a (.virt 388) = a (.wire 106 2) ∧ a (.virt 335) = a (.wire 106 4) ∧ a (.virt 389) = a (.wire 106 5) ∧ a (.virt 335) = a (.wire 106 6) ∧ a (.wire 106 7) = a (.wire 104 24) ∧ a (.virt 386) = a (.wire 104 25) ∧ a (.wire 104 23) = a (.wire 104 26) ∧ a (.wire 106 3) = a (.virt 13) ∧ a (.wire 104 27) = a (.virt 13) ∧ a (.virt 386) = a (.wire 104 28) ∧ a (.virt 386) = a (.wire 104 29) ∧ a (.virt 390) = a (.wire 104 30) ∧ a (.virt 390) = a (.wire 106 8) ∧ a (.virt 336) = a (.wire 106 9) ∧ a (.virt 390) = a (.wire 106 10) ∧ a (.virt 336) = a (.wire 106 12) ∧ a (.virt 391) = a (.wire 106 13) ∧ a (.virt 336) = a (.wire 106 14) ∧ a (.wire 106 15) = a (.wire 104 32) ∧ a (.virt 386) = a (.wire 104 33) ∧ a (.wire 104 31) = a (.wire 104 34) ∧ a (.wire 106 11) = a (.virt 13) ∧ a (.wire 104 35) = a (.virt 13) ∧ a (.virt 386) = a (.wire 104 36) ∧ a (.virt 386) = a (.wire 104 37) ∧ a (.virt 392) = a (.wire 104 38) ∧ a (.virt 392) = a (.wire 106 16) ∧ a (.virt 337) = a (.wire 106 17) ∧ a (.virt 392) = a (.wire 106 18) ∧ a (.virt 337) = a (.wire 106 20) := by
  have hc : ∀ q ∈ leafCircuit.copies96, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies96, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies97 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 393) = a (.wire 106 21) ∧ a (.virt 337) = a (.wire 106 22) ∧ a (.wire 106 23) = a (.wire 104 40) ∧ a (.virt 386) = a (.wire 104 41) ∧ a (.wire 104 39) = a (.wire 104 42) ∧ a (.wire 106 19) = a (.virt 13) ∧ a (.wire 104 43) = a (.virt 13) ∧ a (.virt 386) = a (.wire 104 44) ∧ a (.virt 386) = a (.wire 104 45) ∧ a (.virt 394) = a (.wire 104 46) ∧ a (.virt 394) = a (.wire 106 24) ∧ a (.virt 338) = a (.wire 106 25) ∧ a (.virt 394) = a (.wire 106 26) ∧ a (.virt 338) = a (.wire 106 28) ∧ a (.virt 395) = a (.wire 106 29) ∧ a (.virt 338) = a (.wire 106 30) ∧ a (.wire 106 31) = a (.wire 104 48) ∧ a (.virt 386) = a (.wire 104 49) ∧ a (.wire 104 47) = a (.wire 104 50) ∧ a (.wire 106 27) = a (.virt 13) ∧ a (.wire 104 51) = a (.virt 13) ∧ a (.virt 388) = a (.wire 106 32) ∧ a (.virt 390) = a (.wire 106 33) ∧ a (.virt 388) = a (.wire 106 34) ∧ a (.virt 392) = a (.wire 106 36) ∧ a (.virt 394) = a (.wire 106 37) ∧ a (.virt 392) = a (.wire 106 38) ∧ a (.wire 106 35) = a (.wire 106 40) ∧ a (.wire 106 39) = a (.wire 106 41) ∧ a (.wire 106 35) = a (.wire 106 42) ∧ a (.virt 386) = a (.wire 104 52) ∧ a (.virt 386) = a (.wire 104 53) := by
  have hc : ∀ q ∈ leafCircuit.copies97, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies97, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies98 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 106 43) = a (.wire 104 54) ∧ a (.wire 106 43) = a (.wire 106 44) ∧ a (.virt 7) = a (.wire 106 45) ∧ a (.wire 106 43) = a (.wire 106 46) ∧ a (.wire 106 47) = a (.virt 13) ∧ a (.virt 396) = a (.wire 107 0) ∧ a (.virt 397) = a (.wire 107 1) ∧ a (.virt 386) = a (.wire 107 2) ∧ a (.virt 321) = a (.wire 107 3) ∧ a (.virt 322) = a (.wire 107 4) ∧ a (.virt 323) = a (.wire 107 5) ∧ a (.virt 324) = a (.wire 107 6) ∧ a (.virt 325) = a (.wire 107 7) ∧ a (.virt 13) = a (.wire 107 8) ∧ a (.virt 13) = a (.wire 107 9) ∧ a (.virt 13) = a (.wire 107 10) ∧ a (.virt 13) = a (.wire 107 11) ∧ a (.wire 107 12) = a (.wire 97 40) ∧ a (.virt 386) = a (.wire 97 41) ∧ a (.virt 326) = a (.wire 97 42) ∧ a (.wire 107 13) = a (.wire 97 44) ∧ a (.virt 386) = a (.wire 97 45) ∧ a (.virt 386) = a (.wire 97 46) ∧ a (.wire 97 43) = a (.wire 108 0) ∧ a (.wire 97 47) = a (.wire 108 1) ∧ a (.wire 107 14) = a (.wire 108 2) ∧ a (.wire 107 15) = a (.wire 108 3) ∧ a (.wire 107 16) = a (.wire 108 4) ∧ a (.wire 107 17) = a (.wire 108 5) ∧ a (.wire 107 18) = a (.wire 108 6) ∧ a (.wire 107 19) = a (.wire 108 7) ∧ a (.wire 107 20) = a (.wire 108 8) := by
  have hc : ∀ q ∈ leafCircuit.copies98, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies98, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies99 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 107 21) = a (.wire 108 9) ∧ a (.wire 107 22) = a (.wire 108 10) ∧ a (.wire 107 23) = a (.wire 108 11) ∧ a (.wire 108 12) = a (.wire 109 0) ∧ a (.wire 108 13) = a (.wire 109 1) ∧ a (.wire 108 14) = a (.wire 109 2) ∧ a (.wire 108 15) = a (.wire 109 3) ∧ a (.virt 386) = a (.wire 109 4) ∧ a (.virt 13) = a (.wire 109 5) ∧ a (.virt 13) = a (.wire 109 6) ∧ a (.virt 13) = a (.wire 109 7) ∧ a (.virt 13) = a (.wire 109 8) ∧ a (.virt 13) = a (.wire 109 9) ∧ a (.virt 13) = a (.wire 109 10) ∧ a (.virt 13) = a (.wire 109 11) ∧ a (.virt 317) = a (.wire 104 56) ∧ a (.virt 386) = a (.wire 104 57) ∧ a (.wire 109 12) = a (.wire 104 58) ∧ a (.wire 104 59) = a (.wire 106 48) ∧ a (.wire 104 55) = a (.wire 106 49) ∧ a (.wire 104 59) = a (.wire 106 50) ∧ a (.wire 106 51) = a (.virt 13) ∧ a (.virt 318) = a (.wire 110 0) ∧ a (.virt 386) = a (.wire 110 1) ∧ a (.wire 109 13) = a (.wire 110 2) ∧ a (.wire 110 3) = a (.wire 106 52) ∧ a (.wire 104 55) = a (.wire 106 53) ∧ a (.wire 110 3) = a (.wire 106 54) ∧ a (.wire 106 55) = a (.virt 13) ∧ a (.virt 319) = a (.wire 110 4) ∧ a (.virt 386) = a (.wire 110 5) ∧ a (.wire 109 14) = a (.wire 110 6) := by
  have hc : ∀ q ∈ leafCircuit.copies99, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies99, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies100 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 110 7) = a (.wire 106 56) ∧ a (.wire 104 55) = a (.wire 106 57) ∧ a (.wire 110 7) = a (.wire 106 58) ∧ a (.wire 106 59) = a (.virt 13) ∧ a (.virt 320) = a (.wire 110 8) ∧ a (.virt 386) = a (.wire 110 9) ∧ a (.wire 109 15) = a (.wire 110 10) ∧ a (.wire 110 11) = a (.wire 111 0) ∧ a (.wire 104 55) = a (.wire 111 1) ∧ a (.wire 110 11) = a (.wire 111 2) ∧ a (.wire 111 3) = a (.virt 13) ∧ a (.virt 339) = a (.wire 112 0) ∧ a (.virt 340) = a (.wire 112 1) ∧ a (.virt 341) = a (.wire 112 2) ∧ a (.virt 342) = a (.wire 112 3) ∧ a (.virt 343) = a (.wire 112 4) ∧ a (.virt 344) = a (.wire 112 5) ∧ a (.virt 345) = a (.wire 112 6) ∧ a (.virt 346) = a (.wire 112 7) ∧ a (.virt 13) = a (.wire 112 8) ∧ a (.virt 13) = a (.wire 112 9) ∧ a (.virt 13) = a (.wire 112 10) ∧ a (.virt 13) = a (.wire 112 11) ∧ a (.wire 112 12) = a (.wire 97 48) ∧ a (.virt 386) = a (.wire 97 49) ∧ a (.virt 347) = a (.wire 97 50) ∧ a (.wire 112 13) = a (.wire 97 52) ∧ a (.virt 386) = a (.wire 97 53) ∧ a (.virt 348) = a (.wire 97 54) ∧ a (.wire 112 14) = a (.wire 97 56) ∧ a (.virt 386) = a (.wire 97 57) ∧ a (.virt 349) = a (.wire 97 58) := by
  have hc : ∀ q ∈ leafCircuit.copies100, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies100, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies101 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 112 15) = a (.wire 113 0) ∧ a (.virt 386) = a (.wire 113 1) ∧ a (.virt 350) = a (.wire 113 2) ∧ a (.wire 112 16) = a (.wire 113 4) ∧ a (.virt 386) = a (.wire 113 5) ∧ a (.virt 351) = a (.wire 113 6) ∧ a (.wire 112 17) = a (.wire 113 8) ∧ a (.virt 386) = a (.wire 113 9) ∧ a (.virt 352) = a (.wire 113 10) ∧ a (.wire 112 18) = a (.wire 113 12) ∧ a (.virt 386) = a (.wire 113 13) ∧ a (.virt 353) = a (.wire 113 14) ∧ a (.wire 112 19) = a (.wire 113 16) ∧ a (.virt 386) = a (.wire 113 17) ∧ a (.virt 354) = a (.wire 113 18) ∧ a (.wire 97 51) = a (.wire 114 0) ∧ a (.wire 97 55) = a (.wire 114 1) ∧ a (.wire 97 59) = a (.wire 114 2) ∧ a (.wire 113 3) = a (.wire 114 3) ∧ a (.wire 113 7) = a (.wire 114 4) ∧ a (.wire 113 11) = a (.wire 114 5) ∧ a (.wire 113 15) = a (.wire 114 6) ∧ a (.wire 113 19) = a (.wire 114 7) ∧ a (.wire 112 20) = a (.wire 114 8) ∧ a (.wire 112 21) = a (.wire 114 9) ∧ a (.wire 112 22) = a (.wire 114 10) ∧ a (.wire 112 23) = a (.wire 114 11) ∧ a (.wire 114 12) = a (.wire 113 20) ∧ a (.virt 386) = a (.wire 113 21) ∧ a (.virt 355) = a (.wire 113 22) ∧ a (.wire 114 13) = a (.wire 113 24) ∧ a (.virt 386) = a (.wire 113 25) := by
  have hc : ∀ q ∈ leafCircuit.copies101, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))
  simp only [leafCircuit.copies101, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies102 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 356) = a (.wire 113 26) ∧ a (.wire 114 14) = a (.wire 113 28) ∧ a (.virt 386) = a (.wire 113 29) ∧ a (.virt 357) = a (.wire 113 30) ∧ a (.wire 114 15) = a (.wire 113 32) ∧ a (.virt 386) = a (.wire 113 33) ∧ a (.virt 358) = a (.wire 113 34) ∧ a (.wire 114 16) = a (.wire 113 36) ∧ a (.virt 386) = a (.wire 113 37) ∧ a (.virt 359) = a (.wire 113 38) ∧ a (.wire 114 17) = a (.wire 113 40) ∧ a (.virt 386) = a (.wire 113 41) ∧ a (.virt 360) = a (.wire 113 42) ∧ a (.wire 114 18) = a (.wire 113 44) ∧ a (.virt 386) = a (.wire 113 45) ∧ a (.virt 361) = a (.wire 113 46) ∧ a (.wire 114 19) = a (.wire 113 48) ∧ a (.virt 386) = a (.wire 113 49) ∧ a (.virt 362) = a (.wire 113 50) ∧ a (.wire 113 23) = a (.wire 115 0) ∧ a (.wire 113 27) = a (.wire 115 1) ∧ a (.wire 113 31) = a (.wire 115 2) ∧ a (.wire 113 35) = a (.wire 115 3) ∧ a (.wire 113 39) = a (.wire 115 4) ∧ a (.wire 113 43) = a (.wire 115 5) ∧ a (.wire 113 47) = a (.wire 115 6) ∧ a (.wire 113 51) = a (.wire 115 7) ∧ a (.wire 114 20) = a (.wire 115 8) ∧ a (.wire 114 21) = a (.wire 115 9) ∧ a (.wire 114 22) = a (.wire 115 10) ∧ a (.wire 114 23) = a (.wire 115 11) ∧ a (.wire 115 12) = a (.wire 113 52) := by
  have hc : ∀ q ∈ leafCircuit.copies102, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies102, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies103 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 386) = a (.wire 113 53) ∧ a (.virt 363) = a (.wire 113 54) ∧ a (.wire 115 13) = a (.wire 113 56) ∧ a (.virt 386) = a (.wire 113 57) ∧ a (.virt 364) = a (.wire 113 58) ∧ a (.wire 115 14) = a (.wire 116 0) ∧ a (.virt 386) = a (.wire 116 1) ∧ a (.virt 365) = a (.wire 116 2) ∧ a (.wire 115 15) = a (.wire 116 4) ∧ a (.virt 386) = a (.wire 116 5) ∧ a (.virt 366) = a (.wire 116 6) ∧ a (.wire 115 16) = a (.wire 116 8) ∧ a (.virt 386) = a (.wire 116 9) ∧ a (.virt 367) = a (.wire 116 10) ∧ a (.wire 115 17) = a (.wire 116 12) ∧ a (.virt 386) = a (.wire 116 13) ∧ a (.virt 368) = a (.wire 116 14) ∧ a (.wire 115 18) = a (.wire 116 16) ∧ a (.virt 386) = a (.wire 116 17) ∧ a (.virt 369) = a (.wire 116 18) ∧ a (.wire 115 19) = a (.wire 116 20) ∧ a (.virt 386) = a (.wire 116 21) ∧ a (.virt 370) = a (.wire 116 22) ∧ a (.wire 113 55) = a (.wire 117 0) ∧ a (.wire 113 59) = a (.wire 117 1) ∧ a (.wire 116 3) = a (.wire 117 2) ∧ a (.wire 116 7) = a (.wire 117 3) ∧ a (.wire 116 11) = a (.wire 117 4) ∧ a (.wire 116 15) = a (.wire 117 5) ∧ a (.wire 116 19) = a (.wire 117 6) ∧ a (.wire 116 23) = a (.wire 117 7) ∧ a (.wire 115 20) = a (.wire 117 8) := by
  have hc : ∀ q ∈ leafCircuit.copies103, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies103, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies104 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 115 21) = a (.wire 117 9) ∧ a (.wire 115 22) = a (.wire 117 10) ∧ a (.wire 115 23) = a (.wire 117 11) ∧ a (.wire 117 12) = a (.wire 116 24) ∧ a (.virt 386) = a (.wire 116 25) ∧ a (.virt 371) = a (.wire 116 26) ∧ a (.wire 117 13) = a (.wire 116 28) ∧ a (.virt 386) = a (.wire 116 29) ∧ a (.virt 372) = a (.wire 116 30) ∧ a (.wire 117 14) = a (.wire 116 32) ∧ a (.virt 386) = a (.wire 116 33) ∧ a (.virt 373) = a (.wire 116 34) ∧ a (.wire 117 15) = a (.wire 116 36) ∧ a (.virt 386) = a (.wire 116 37) ∧ a (.virt 374) = a (.wire 116 38) ∧ a (.wire 117 16) = a (.wire 116 40) ∧ a (.virt 386) = a (.wire 116 41) ∧ a (.virt 375) = a (.wire 116 42) ∧ a (.wire 117 17) = a (.wire 116 44) ∧ a (.virt 386) = a (.wire 116 45) ∧ a (.virt 376) = a (.wire 116 46) ∧ a (.wire 117 18) = a (.wire 116 48) ∧ a (.virt 386) = a (.wire 116 49) ∧ a (.virt 377) = a (.wire 116 50) ∧ a (.wire 117 19) = a (.wire 116 52) ∧ a (.virt 386) = a (.wire 116 53) ∧ a (.virt 378) = a (.wire 116 54) ∧ a (.wire 116 27) = a (.wire 118 0) ∧ a (.wire 116 31) = a (.wire 118 1) ∧ a (.wire 116 35) = a (.wire 118 2) ∧ a (.wire 116 39) = a (.wire 118 3) ∧ a (.wire 116 43) = a (.wire 118 4) := by
  have hc : ∀ q ∈ leafCircuit.copies104, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies104, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies105 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 116 47) = a (.wire 118 5) ∧ a (.wire 116 51) = a (.wire 118 6) ∧ a (.wire 116 55) = a (.wire 118 7) ∧ a (.wire 117 20) = a (.wire 118 8) ∧ a (.wire 117 21) = a (.wire 118 9) ∧ a (.wire 117 22) = a (.wire 118 10) ∧ a (.wire 117 23) = a (.wire 118 11) ∧ a (.wire 118 12) = a (.wire 116 56) ∧ a (.virt 386) = a (.wire 116 57) ∧ a (.virt 379) = a (.wire 116 58) ∧ a (.wire 118 13) = a (.wire 119 0) ∧ a (.virt 386) = a (.wire 119 1) ∧ a (.virt 380) = a (.wire 119 2) ∧ a (.wire 118 14) = a (.wire 119 4) ∧ a (.virt 386) = a (.wire 119 5) ∧ a (.virt 381) = a (.wire 119 6) ∧ a (.wire 118 15) = a (.wire 119 8) ∧ a (.virt 386) = a (.wire 119 9) ∧ a (.virt 382) = a (.wire 119 10) ∧ a (.wire 118 16) = a (.wire 119 12) ∧ a (.virt 386) = a (.wire 119 13) ∧ a (.virt 383) = a (.wire 119 14) ∧ a (.wire 118 17) = a (.wire 119 16) ∧ a (.virt 386) = a (.wire 119 17) ∧ a (.virt 386) = a (.wire 119 18) ∧ a (.wire 116 59) = a (.wire 120 0) ∧ a (.wire 119 3) = a (.wire 120 1) ∧ a (.wire 119 7) = a (.wire 120 2) ∧ a (.wire 119 11) = a (.wire 120 3) ∧ a (.wire 119 15) = a (.wire 120 4) ∧ a (.wire 119 19) = a (.wire 120 5) ∧ a (.wire 118 18) = a (.wire 120 6) := by
  have hc : ∀ q ∈ leafCircuit.copies105, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies105, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies106 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 118 19) = a (.wire 120 7) ∧ a (.wire 118 20) = a (.wire 120 8) ∧ a (.wire 118 21) = a (.wire 120 9) ∧ a (.wire 118 22) = a (.wire 120 10) ∧ a (.wire 118 23) = a (.wire 120 11) ∧ a (.virt 335) = a (.wire 110 12) ∧ a (.virt 386) = a (.wire 110 13) ∧ a (.wire 120 12) = a (.wire 110 14) ∧ a (.wire 110 15) = a (.wire 111 4) ∧ a (.wire 104 55) = a (.wire 111 5) ∧ a (.wire 110 15) = a (.wire 111 6) ∧ a (.wire 111 7) = a (.virt 13) ∧ a (.virt 336) = a (.wire 110 16) ∧ a (.virt 386) = a (.wire 110 17) ∧ a (.wire 120 13) = a (.wire 110 18) ∧ a (.wire 110 19) = a (.wire 111 8) ∧ a (.wire 104 55) = a (.wire 111 9) ∧ a (.wire 110 19) = a (.wire 111 10) ∧ a (.wire 111 11) = a (.virt 13) ∧ a (.virt 337) = a (.wire 110 20) ∧ a (.virt 386) = a (.wire 110 21) ∧ a (.wire 120 14) = a (.wire 110 22) ∧ a (.wire 110 23) = a (.wire 111 12) ∧ a (.wire 104 55) = a (.wire 111 13) ∧ a (.wire 110 23) = a (.wire 111 14) ∧ a (.wire 111 15) = a (.virt 13) ∧ a (.virt 338) = a (.wire 110 24) ∧ a (.virt 386) = a (.wire 110 25) ∧ a (.wire 120 15) = a (.wire 110 26) ∧ a (.wire 110 27) = a (.wire 111 16) ∧ a (.wire 104 55) = a (.wire 111 17) ∧ a (.wire 110 27) = a (.wire 111 18) := by
  have hc : ∀ q ∈ leafCircuit.copies106, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))
  simp only [leafCircuit.copies106, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_copies107 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 19) = a (.virt 13) ∧ a (.wire 100 55) = a (.wire 110 28) ∧ a (.virt 386) = a (.wire 110 29) ∧ a (.virt 8) = a (.wire 110 30) ∧ a (.wire 110 31) = a (.wire 111 20) ∧ a (.wire 104 55) = a (.wire 111 21) ∧ a (.wire 110 31) = a (.wire 111 22) ∧ a (.wire 111 23) = a (.virt 13) ∧ a (.wire 104 3) = a (.wire 110 32) ∧ a (.virt 386) = a (.wire 110 33) ∧ a (.virt 9) = a (.wire 110 34) ∧ a (.wire 110 35) = a (.wire 111 24) ∧ a (.wire 104 55) = a (.wire 111 25) ∧ a (.wire 110 35) = a (.wire 111 26) ∧ a (.wire 111 27) = a (.virt 13) ∧ a (.wire 104 11) = a (.wire 110 36) ∧ a (.virt 386) = a (.wire 110 37) ∧ a (.virt 10) = a (.wire 110 38) ∧ a (.wire 110 39) = a (.wire 111 28) ∧ a (.wire 104 55) = a (.wire 111 29) ∧ a (.wire 110 39) = a (.wire 111 30) ∧ a (.wire 111 31) = a (.virt 13) ∧ a (.wire 104 19) = a (.wire 110 40) ∧ a (.virt 386) = a (.wire 110 41) ∧ a (.virt 11) = a (.wire 110 42) ∧ a (.wire 110 43) = a (.wire 111 32) ∧ a (.wire 104 55) = a (.wire 111 33) ∧ a (.wire 110 43) = a (.wire 111 34) ∧ a (.wire 111 35) = a (.virt 13) := by
  have hc : ∀ q ∈ leafCircuit.copies107, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))
  simp only [leafCircuit.copies107, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem leafCircuit_row0 : (leafCircuit p).rows[0]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row1 : (leafCircuit p).rows[1]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row2 : (leafCircuit p).rows[2]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row3 : (leafCircuit p).rows[3]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row11 : (leafCircuit p).rows[11]? = some ⟨.arithmetic 15, [1, 1]⟩ := rfl

theorem leafCircuit_row13 : (leafCircuit p).rows[13]? = some ⟨.arithmetic 15, [1, 0]⟩ := rfl

theorem leafCircuit_row14 : (leafCircuit p).rows[14]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row18 : (leafCircuit p).rows[18]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row19 : (leafCircuit p).rows[19]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row21 : (leafCircuit p).rows[21]? = some ⟨.arithmetic 15, [1, 1]⟩ := rfl

theorem leafCircuit_row24 : (leafCircuit p).rows[24]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row25 : (leafCircuit p).rows[25]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row26 : (leafCircuit p).rows[26]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row30 : (leafCircuit p).rows[30]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row31 : (leafCircuit p).rows[31]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row33 : (leafCircuit p).rows[33]? = some ⟨.arithmetic 15, [1, 1]⟩ := rfl

theorem leafCircuit_row36 : (leafCircuit p).rows[36]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row37 : (leafCircuit p).rows[37]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row40 : (leafCircuit p).rows[40]? = some ⟨.arithmetic 15, [1, 1]⟩ := rfl

theorem leafCircuit_row42 : (leafCircuit p).rows[42]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row43 : (leafCircuit p).rows[43]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row47 : (leafCircuit p).rows[47]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row48 : (leafCircuit p).rows[48]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row50 : (leafCircuit p).rows[50]? = some ⟨.arithmetic 15, [1, 1]⟩ := rfl

theorem leafCircuit_row53 : (leafCircuit p).rows[53]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row54 : (leafCircuit p).rows[54]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row58 : (leafCircuit p).rows[58]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row59 : (leafCircuit p).rows[59]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row61 : (leafCircuit p).rows[61]? = some ⟨.arithmetic 15, [1, 1]⟩ := rfl

theorem leafCircuit_row64 : (leafCircuit p).rows[64]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row65 : (leafCircuit p).rows[65]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row68 : (leafCircuit p).rows[68]? = some ⟨.arithmetic 15, [1, 1]⟩ := rfl

theorem leafCircuit_row70 : (leafCircuit p).rows[70]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row71 : (leafCircuit p).rows[71]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row72 : (leafCircuit p).rows[72]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row76 : (leafCircuit p).rows[76]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row77 : (leafCircuit p).rows[77]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row79 : (leafCircuit p).rows[79]? = some ⟨.arithmetic 15, [1, 1]⟩ := rfl

theorem leafCircuit_row82 : (leafCircuit p).rows[82]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row83 : (leafCircuit p).rows[83]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row87 : (leafCircuit p).rows[87]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row88 : (leafCircuit p).rows[88]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row90 : (leafCircuit p).rows[90]? = some ⟨.arithmetic 15, [1, 1]⟩ := rfl

theorem leafCircuit_row93 : (leafCircuit p).rows[93]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row94 : (leafCircuit p).rows[94]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row97 : (leafCircuit p).rows[97]? = some ⟨.arithmetic 15, [1, 1]⟩ := rfl

theorem leafCircuit_row99 : (leafCircuit p).rows[99]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row100 : (leafCircuit p).rows[100]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row104 : (leafCircuit p).rows[104]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row106 : (leafCircuit p).rows[106]? = some ⟨.arithmetic 15, [1, 0]⟩ := rfl

theorem leafCircuit_row110 : (leafCircuit p).rows[110]? = some ⟨.arithmetic 15, [1, (-1)]⟩ := rfl

theorem leafCircuit_row111 : (leafCircuit p).rows[111]? = some ⟨.arithmetic 15, [1, 0]⟩ := rfl

theorem leafCircuit_row113 : (leafCircuit p).rows[113]? = some ⟨.arithmetic 15, [1, 1]⟩ := rfl

theorem leafCircuit_row116 : (leafCircuit p).rows[116]? = some ⟨.arithmetic 15, [1, 1]⟩ := rfl

theorem leafCircuit_row119 : (leafCircuit p).rows[119]? = some ⟨.arithmetic 15, [1, 1]⟩ := rfl

theorem leafCircuit_consts (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    (a (.virt 13) = 0 ∧ a (.virt 384) = 1836216183 ∧ a (.virt 385) = 1701605224 ∧ a (.virt 386) = 1 ∧ a (.virt 387) = 576460752303423488 ∧ a (.virt 396) = 1819635326 ∧ a (.virt 397) = 2120640876) := by
  have hconst := h.2.2
  simp only [leafCircuit, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hconst
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := hconst
  exact ⟨k0, k1, k2, k3, k4, k5, k6⟩

theorem leafCircuit_f0 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 12)) := by
  have c0 := (leafCircuit_copies0 a h).1
  have c1 := (leafCircuit_copies0 a h).2.1
  have c2 := (leafCircuit_copies0 a h).2.2.1
  have c3 := (leafCircuit_copies0 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_0 := arithEq_of_rows h (i := 0) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_0
  simp only [← c0, ← c1, ← c2] at e_0_0
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_0
  linear_combination c3.trans k0 - hc

theorem leafCircuit_f1 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 14)) := by
  have c4 := (leafCircuit_copies0 a h).2.2.2.2.1
  have c5 := (leafCircuit_copies0 a h).2.2.2.2.2.1
  have c6 := (leafCircuit_copies0 a h).2.2.2.2.2.2.1
  have c7 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_1 := arithEq_of_rows h (i := 1) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_1
  simp only [← c4, ← c5, ← c6] at e_0_1
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_1
  linear_combination c7.trans k0 - hc

theorem leafCircuit_f2 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 15)) := by
  have c8 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.1
  have c9 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.1
  have c10 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.1
  have c11 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_2 := arithEq_of_rows h (i := 2) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_2
  simp only [← c8, ← c9, ← c10] at e_0_2
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_2
  linear_combination c11.trans k0 - hc

theorem leafCircuit_f3 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 16)) := by
  have c12 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c13 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c14 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c15 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_3 := arithEq_of_rows h (i := 3) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_3
  simp only [← c12, ← c13, ← c14] at e_0_3
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_3
  linear_combination c15.trans k0 - hc

theorem leafCircuit_f4 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 17)) := by
  have c16 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_4 := arithEq_of_rows h (i := 4) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_4
  simp only [← c16, ← c17, ← c18] at e_0_4
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_4
  linear_combination c19.trans k0 - hc

theorem leafCircuit_f5 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 18)) := by
  have c20 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_5 := arithEq_of_rows h (i := 5) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_5
  simp only [← c20, ← c21, ← c22] at e_0_5
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_5
  linear_combination c23.trans k0 - hc

theorem leafCircuit_f6 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 19)) := by
  have c24 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_6 := arithEq_of_rows h (i := 6) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_6
  simp only [← c24, ← c25, ← c26] at e_0_6
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_6
  linear_combination c27.trans k0 - hc

theorem leafCircuit_f7 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 20)) := by
  have c28 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c29 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31 := (leafCircuit_copies0 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_7 := arithEq_of_rows h (i := 7) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_7
  simp only [← c28, ← c29, ← c30] at e_0_7
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_7
  linear_combination c31.trans k0 - hc

theorem leafCircuit_f8 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 21)) := by
  have c32 := (leafCircuit_copies1 a h).1
  have c33 := (leafCircuit_copies1 a h).2.1
  have c34 := (leafCircuit_copies1 a h).2.2.1
  have c35 := (leafCircuit_copies1 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_8 := arithEq_of_rows h (i := 8) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_8
  simp only [← c32, ← c33, ← c34] at e_0_8
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_8
  linear_combination c35.trans k0 - hc

theorem leafCircuit_f9 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 22)) := by
  have c36 := (leafCircuit_copies1 a h).2.2.2.2.1
  have c37 := (leafCircuit_copies1 a h).2.2.2.2.2.1
  have c38 := (leafCircuit_copies1 a h).2.2.2.2.2.2.1
  have c39 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_9 := arithEq_of_rows h (i := 9) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_9
  simp only [← c36, ← c37, ← c38] at e_0_9
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_9
  linear_combination c39.trans k0 - hc

theorem leafCircuit_f10 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 23)) := by
  have c40 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.1
  have c41 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.1
  have c42 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_10 := arithEq_of_rows h (i := 10) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_10
  simp only [← c40, ← c41, ← c42] at e_0_10
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_10
  linear_combination c43.trans k0 - hc

theorem leafCircuit_f11 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 24)) := by
  have c44 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_11 := arithEq_of_rows h (i := 11) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_11
  simp only [← c44, ← c45, ← c46] at e_0_11
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_11
  linear_combination c47.trans k0 - hc

theorem leafCircuit_f12 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 25)) := by
  have c48 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_12 := arithEq_of_rows h (i := 12) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_12
  simp only [← c48, ← c49, ← c50] at e_0_12
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_12
  linear_combination c51.trans k0 - hc

theorem leafCircuit_f13 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 26)) := by
  have c52 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_13 := arithEq_of_rows h (i := 13) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_13
  simp only [← c52, ← c53, ← c54] at e_0_13
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_13
  linear_combination c55.trans k0 - hc

theorem leafCircuit_f14 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 27)) := by
  have c56 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_0_14 := arithEq_of_rows h (i := 14) leafCircuit_row0 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_0_14
  simp only [← c56, ← c57, ← c58] at e_0_14
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_0_14
  linear_combination c59.trans k0 - hc

theorem leafCircuit_f15 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 28)) := by
  have c60 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63 := (leafCircuit_copies1 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_0 := arithEq_of_rows h (i := 0) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_0
  simp only [← c60, ← c61, ← c62] at e_1_0
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_0
  linear_combination c63.trans k0 - hc

theorem leafCircuit_f16 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 285)) := by
  have c64 := (leafCircuit_copies2 a h).1
  have c65 := (leafCircuit_copies2 a h).2.1
  have c66 := (leafCircuit_copies2 a h).2.2.1
  have c67 := (leafCircuit_copies2 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_1 := arithEq_of_rows h (i := 1) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_1
  simp only [← c64, ← c65, ← c66] at e_1_1
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_1
  linear_combination c67.trans k0 - hc

theorem leafCircuit_f17 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 286)) := by
  have c68 := (leafCircuit_copies2 a h).2.2.2.2.1
  have c69 := (leafCircuit_copies2 a h).2.2.2.2.2.1
  have c70 := (leafCircuit_copies2 a h).2.2.2.2.2.2.1
  have c71 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_2 := arithEq_of_rows h (i := 2) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_2
  simp only [← c68, ← c69, ← c70] at e_1_2
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_2
  linear_combination c71.trans k0 - hc

theorem leafCircuit_f18 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 287)) := by
  have c72 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.1
  have c73 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.1
  have c74 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.1
  have c75 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_3 := arithEq_of_rows h (i := 3) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_3
  simp only [← c72, ← c73, ← c74] at e_1_3
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_3
  linear_combination c75.trans k0 - hc

theorem leafCircuit_f19 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 288)) := by
  have c76 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c77 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c78 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c79 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_4 := arithEq_of_rows h (i := 4) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_4
  simp only [← c76, ← c77, ← c78] at e_1_4
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_4
  linear_combination c79.trans k0 - hc

theorem leafCircuit_f20 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 289)) := by
  have c80 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c81 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c82 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c83 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_5 := arithEq_of_rows h (i := 5) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_5
  simp only [← c80, ← c81, ← c82] at e_1_5
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_5
  linear_combination c83.trans k0 - hc

theorem leafCircuit_f21 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 290)) := by
  have c84 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c85 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c86 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c87 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_6 := arithEq_of_rows h (i := 6) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_6
  simp only [← c84, ← c85, ← c86] at e_1_6
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_6
  linear_combination c87.trans k0 - hc

theorem leafCircuit_f22 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 291)) := by
  have c88 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c89 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c90 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c91 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_7 := arithEq_of_rows h (i := 7) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_7
  simp only [← c88, ← c89, ← c90] at e_1_7
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_7
  linear_combination c91.trans k0 - hc

theorem leafCircuit_f23 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 292)) := by
  have c92 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c93 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c94 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c95 := (leafCircuit_copies2 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_8 := arithEq_of_rows h (i := 8) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_8
  simp only [← c92, ← c93, ← c94] at e_1_8
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_8
  linear_combination c95.trans k0 - hc

theorem leafCircuit_f24 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 293)) := by
  have c96 := (leafCircuit_copies3 a h).1
  have c97 := (leafCircuit_copies3 a h).2.1
  have c98 := (leafCircuit_copies3 a h).2.2.1
  have c99 := (leafCircuit_copies3 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_9 := arithEq_of_rows h (i := 9) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_9
  simp only [← c96, ← c97, ← c98] at e_1_9
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_9
  linear_combination c99.trans k0 - hc

theorem leafCircuit_f25 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 294)) := by
  have c100 := (leafCircuit_copies3 a h).2.2.2.2.1
  have c101 := (leafCircuit_copies3 a h).2.2.2.2.2.1
  have c102 := (leafCircuit_copies3 a h).2.2.2.2.2.2.1
  have c103 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_10 := arithEq_of_rows h (i := 10) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_10
  simp only [← c100, ← c101, ← c102] at e_1_10
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_10
  linear_combination c103.trans k0 - hc

theorem leafCircuit_f26 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 295)) := by
  have c104 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.1
  have c105 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.1
  have c106 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.1
  have c107 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_11 := arithEq_of_rows h (i := 11) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_11
  simp only [← c104, ← c105, ← c106] at e_1_11
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_11
  linear_combination c107.trans k0 - hc

theorem leafCircuit_f27 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 296)) := by
  have c108 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c109 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c110 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c111 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_12 := arithEq_of_rows h (i := 12) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_12
  simp only [← c108, ← c109, ← c110] at e_1_12
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_12
  linear_combination c111.trans k0 - hc

theorem leafCircuit_f28 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 297)) := by
  have c112 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c113 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c114 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c115 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_13 := arithEq_of_rows h (i := 13) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_13
  simp only [← c112, ← c113, ← c114] at e_1_13
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_13
  linear_combination c115.trans k0 - hc

theorem leafCircuit_f29 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 298)) := by
  have c116 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c117 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c118 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c119 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_1_14 := arithEq_of_rows h (i := 14) leafCircuit_row1 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1_14
  simp only [← c116, ← c117, ← c118] at e_1_14
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_1_14
  linear_combination c119.trans k0 - hc

theorem leafCircuit_f30 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 299)) := by
  have c120 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c121 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c122 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c123 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_0 := arithEq_of_rows h (i := 0) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_0
  simp only [← c120, ← c121, ← c122] at e_2_0
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_0
  linear_combination c123.trans k0 - hc

theorem leafCircuit_f31 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 300)) := by
  have c124 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c125 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c126 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c127 := (leafCircuit_copies3 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_1 := arithEq_of_rows h (i := 1) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_1
  simp only [← c124, ← c125, ← c126] at e_2_1
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_1
  linear_combination c127.trans k0 - hc

theorem leafCircuit_f32 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 301)) := by
  have c128 := (leafCircuit_copies4 a h).1
  have c129 := (leafCircuit_copies4 a h).2.1
  have c130 := (leafCircuit_copies4 a h).2.2.1
  have c131 := (leafCircuit_copies4 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_2 := arithEq_of_rows h (i := 2) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_2
  simp only [← c128, ← c129, ← c130] at e_2_2
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_2
  linear_combination c131.trans k0 - hc

theorem leafCircuit_f33 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 302)) := by
  have c132 := (leafCircuit_copies4 a h).2.2.2.2.1
  have c133 := (leafCircuit_copies4 a h).2.2.2.2.2.1
  have c134 := (leafCircuit_copies4 a h).2.2.2.2.2.2.1
  have c135 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_3 := arithEq_of_rows h (i := 3) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_3
  simp only [← c132, ← c133, ← c134] at e_2_3
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_3
  linear_combination c135.trans k0 - hc

theorem leafCircuit_f34 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 303)) := by
  have c136 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.1
  have c137 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.1
  have c138 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.1
  have c139 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_4 := arithEq_of_rows h (i := 4) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_4
  simp only [← c136, ← c137, ← c138] at e_2_4
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_4
  linear_combination c139.trans k0 - hc

theorem leafCircuit_f35 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 304)) := by
  have c140 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c141 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c142 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c143 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_5 := arithEq_of_rows h (i := 5) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_5
  simp only [← c140, ← c141, ← c142] at e_2_5
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_5
  linear_combination c143.trans k0 - hc

theorem leafCircuit_f36 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 305)) := by
  have c144 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c145 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c146 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c147 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_6 := arithEq_of_rows h (i := 6) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_6
  simp only [← c144, ← c145, ← c146] at e_2_6
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_6
  linear_combination c147.trans k0 - hc

theorem leafCircuit_f37 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 306)) := by
  have c148 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c149 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c150 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c151 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_7 := arithEq_of_rows h (i := 7) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_7
  simp only [← c148, ← c149, ← c150] at e_2_7
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_7
  linear_combination c151.trans k0 - hc

theorem leafCircuit_f38 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 307)) := by
  have c152 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c153 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c154 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c155 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_8 := arithEq_of_rows h (i := 8) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_8
  simp only [← c152, ← c153, ← c154] at e_2_8
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_8
  linear_combination c155.trans k0 - hc

theorem leafCircuit_f39 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 308)) := by
  have c156 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c157 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c158 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c159 := (leafCircuit_copies4 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_9 := arithEq_of_rows h (i := 9) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_9
  simp only [← c156, ← c157, ← c158] at e_2_9
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_9
  linear_combination c159.trans k0 - hc

theorem leafCircuit_f40 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 309)) := by
  have c160 := (leafCircuit_copies5 a h).1
  have c161 := (leafCircuit_copies5 a h).2.1
  have c162 := (leafCircuit_copies5 a h).2.2.1
  have c163 := (leafCircuit_copies5 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_10 := arithEq_of_rows h (i := 10) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_10
  simp only [← c160, ← c161, ← c162] at e_2_10
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_10
  linear_combination c163.trans k0 - hc

theorem leafCircuit_f41 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 310)) := by
  have c164 := (leafCircuit_copies5 a h).2.2.2.2.1
  have c165 := (leafCircuit_copies5 a h).2.2.2.2.2.1
  have c166 := (leafCircuit_copies5 a h).2.2.2.2.2.2.1
  have c167 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_11 := arithEq_of_rows h (i := 11) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_11
  simp only [← c164, ← c165, ← c166] at e_2_11
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_11
  linear_combination c167.trans k0 - hc

theorem leafCircuit_f42 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 311)) := by
  have c168 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.1
  have c169 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.1
  have c170 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.1
  have c171 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_12 := arithEq_of_rows h (i := 12) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_12
  simp only [← c168, ← c169, ← c170] at e_2_12
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_12
  linear_combination c171.trans k0 - hc

theorem leafCircuit_f43 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 312)) := by
  have c172 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c173 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c174 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c175 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_13 := arithEq_of_rows h (i := 13) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_13
  simp only [← c172, ← c173, ← c174] at e_2_13
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_13
  linear_combination c175.trans k0 - hc

theorem leafCircuit_f44 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 313)) := by
  have c176 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c177 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c178 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c179 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_2_14 := arithEq_of_rows h (i := 14) leafCircuit_row2 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_2_14
  simp only [← c176, ← c177, ← c178] at e_2_14
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_2_14
  linear_combination c179.trans k0 - hc

theorem leafCircuit_f45 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 314)) := by
  have c180 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c181 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c182 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c183 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_3_0 := arithEq_of_rows h (i := 0) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_0
  simp only [← c180, ← c181, ← c182] at e_3_0
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_3_0
  linear_combination c183.trans k0 - hc

theorem leafCircuit_f46 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 315)) := by
  have c184 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c185 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c186 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c187 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_3_1 := arithEq_of_rows h (i := 1) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_1
  simp only [← c184, ← c185, ← c186] at e_3_1
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_3_1
  linear_combination c187.trans k0 - hc

theorem leafCircuit_f47 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsBool (a (.virt 316)) := by
  have c188 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c189 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c190 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c191 := (leafCircuit_copies5 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_3_2 := arithEq_of_rows h (i := 2) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_2
  simp only [← c188, ← c189, ← c190] at e_3_2
  refine isBool_iff_assertBool.mpr ?_
  have hc := e_3_2
  linear_combination c191.trans k0 - hc

theorem leafCircuit_f48 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 4 12) = spongeHash perm [a (.virt 384), a (.virt 385), a (.virt 386), a (.virt 331), a (.virt 332), a (.virt 333), a (.virt 334)] 0 ∧ a (.wire 4 13) = spongeHash perm [a (.virt 384), a (.virt 385), a (.virt 386), a (.virt 331), a (.virt 332), a (.virt 333), a (.virt 334)] 1 ∧ a (.wire 4 14) = spongeHash perm [a (.virt 384), a (.virt 385), a (.virt 386), a (.virt 331), a (.virt 332), a (.virt 333), a (.virt 334)] 2 ∧ a (.wire 4 15) = spongeHash perm [a (.virt 384), a (.virt 385), a (.virt 386), a (.virt 331), a (.virt 332), a (.virt 333), a (.virt 334)] 3) := by
  have c192 := (leafCircuit_copies6 a h).1
  have c193 := (leafCircuit_copies6 a h).2.1
  have c194 := (leafCircuit_copies6 a h).2.2.1
  have c195 := (leafCircuit_copies6 a h).2.2.2.1
  have c196 := (leafCircuit_copies6 a h).2.2.2.2.1
  have c197 := (leafCircuit_copies6 a h).2.2.2.2.2.1
  have c198 := (leafCircuit_copies6 a h).2.2.2.2.2.2.1
  have c199 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.1
  have c200 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.1
  have c201 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.1
  have c202 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.1
  have c203 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have hin0 : poseidon2In a 4 = addBlock (fun _ => 0) [a (.virt 384), a (.virt 385), a (.virt 386), a (.virt 331), a (.virt 332), a (.virt 333), a (.virt 334), 1] :=
    poseidon2In_first c192.symm c193.symm c194.symm c195.symm c196.symm c197.symm c198.symm (c199.symm.trans k3) (c200.symm.trans k0) (c201.symm.trans k0) (c202.symm.trans k0) (c203.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 4) rfl rfl hin0
  have hpad : pad10 [a (.virt 384), a (.virt 385), a (.virt 386), a (.virt 331), a (.virt 332), a (.virt 333), a (.virt 334)] =
      [a (.virt 384), a (.virt 385), a (.virt 386), a (.virt 331), a (.virt 332), a (.virt 333), a (.virt 334), 1] ++ [] := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_nil, ← hout0]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f49 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 5 12) = spongeHash perm [a (.wire 4 12), a (.wire 4 13), a (.wire 4 14), a (.wire 4 15)] 0 ∧ a (.wire 5 13) = spongeHash perm [a (.wire 4 12), a (.wire 4 13), a (.wire 4 14), a (.wire 4 15)] 1 ∧ a (.wire 5 14) = spongeHash perm [a (.wire 4 12), a (.wire 4 13), a (.wire 4 14), a (.wire 4 15)] 2 ∧ a (.wire 5 15) = spongeHash perm [a (.wire 4 12), a (.wire 4 13), a (.wire 4 14), a (.wire 4 15)] 3) := by
  have c204 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c205 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c206 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c207 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c208 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c209 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c210 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c211 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c212 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c213 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c214 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c215 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have hin0 : poseidon2In a 5 = addBlock (fun _ => 0) [a (.wire 4 12), a (.wire 4 13), a (.wire 4 14), a (.wire 4 15), 1, 0, 0, 0] :=
    poseidon2In_first c204.symm c205.symm c206.symm c207.symm (c208.symm.trans k3) (c209.symm.trans k0) (c210.symm.trans k0) (c211.symm.trans k0) (c212.symm.trans k0) (c213.symm.trans k0) (c214.symm.trans k0) (c215.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 5) rfl rfl hin0
  have hpad : pad10 [a (.wire 4 12), a (.wire 4 13), a (.wire 4 14), a (.wire 4 15)] =
      [a (.wire 4 12), a (.wire 4 13), a (.wire 4 14), a (.wire 4 15), 1, 0, 0, 0] ++ [] := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_nil, ← hout0]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f50 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 5 12) = a (.virt 327) := by
  have c216 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c216

theorem leafCircuit_f51 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 5 13) = a (.virt 328) := by
  have c217 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c217

theorem leafCircuit_f52 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 5 14) = a (.virt 329) := by
  have c218 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c218

theorem leafCircuit_f53 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 5 15) = a (.virt 330) := by
  have c219 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c219

theorem leafCircuit_f54 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    rangeCheck (a (.virt 5)) 32 := by
  have c220 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c221 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c222 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c223 := (leafCircuit_copies6 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c224 := (leafCircuit_copies7 a h).1
  have c225 := (leafCircuit_copies7 a h).2.1
  have c226 := (leafCircuit_copies7 a h).2.2.1
  have c227 := (leafCircuit_copies7 a h).2.2.2.1
  have c228 := (leafCircuit_copies7 a h).2.2.2.2.1
  have c229 := (leafCircuit_copies7 a h).2.2.2.2.2.1
  have c230 := (leafCircuit_copies7 a h).2.2.2.2.2.2.1
  have c231 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.1
  have c232 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.1
  have c233 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.1
  have c234 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.1
  have c235 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c236 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c237 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c238 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c239 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c240 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c241 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c242 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c243 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c244 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c245 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c246 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c247 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have hr := rangeCheck_of_row h (row := 6) (N := 59) (n := 32) rfl rfl (by decide) (by
    intro i hi1 hi2
    interval_cases i
    · exact c220.trans k0
    · exact c221.trans k0
    · exact c222.trans k0
    · exact c223.trans k0
    · exact c224.trans k0
    · exact c225.trans k0
    · exact c226.trans k0
    · exact c227.trans k0
    · exact c228.trans k0
    · exact c229.trans k0
    · exact c230.trans k0
    · exact c231.trans k0
    · exact c232.trans k0
    · exact c233.trans k0
    · exact c234.trans k0
    · exact c235.trans k0
    · exact c236.trans k0
    · exact c237.trans k0
    · exact c238.trans k0
    · exact c239.trans k0
    · exact c240.trans k0
    · exact c241.trans k0
    · exact c242.trans k0
    · exact c243.trans k0
    · exact c244.trans k0
    · exact c245.trans k0
    · exact c246.trans k0
    )
  rwa [c247] at hr

theorem leafCircuit_f55 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    rangeCheck (a (.virt 6)) 32 := by
  have c248 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c249 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c250 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c251 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c252 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c253 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c254 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c255 := (leafCircuit_copies7 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c256 := (leafCircuit_copies8 a h).1
  have c257 := (leafCircuit_copies8 a h).2.1
  have c258 := (leafCircuit_copies8 a h).2.2.1
  have c259 := (leafCircuit_copies8 a h).2.2.2.1
  have c260 := (leafCircuit_copies8 a h).2.2.2.2.1
  have c261 := (leafCircuit_copies8 a h).2.2.2.2.2.1
  have c262 := (leafCircuit_copies8 a h).2.2.2.2.2.2.1
  have c263 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.1
  have c264 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.1
  have c265 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.1
  have c266 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.1
  have c267 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c268 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c269 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c270 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c271 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c272 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c273 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c274 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c275 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have hr := rangeCheck_of_row h (row := 7) (N := 59) (n := 32) rfl rfl (by decide) (by
    intro i hi1 hi2
    interval_cases i
    · exact c248.trans k0
    · exact c249.trans k0
    · exact c250.trans k0
    · exact c251.trans k0
    · exact c252.trans k0
    · exact c253.trans k0
    · exact c254.trans k0
    · exact c255.trans k0
    · exact c256.trans k0
    · exact c257.trans k0
    · exact c258.trans k0
    · exact c259.trans k0
    · exact c260.trans k0
    · exact c261.trans k0
    · exact c262.trans k0
    · exact c263.trans k0
    · exact c264.trans k0
    · exact c265.trans k0
    · exact c266.trans k0
    · exact c267.trans k0
    · exact c268.trans k0
    · exact c269.trans k0
    · exact c270.trans k0
    · exact c271.trans k0
    · exact c272.trans k0
    · exact c273.trans k0
    · exact c274.trans k0
    )
  rwa [c275] at hr

theorem leafCircuit_f56 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    rangeCheck (a (.virt 0)) 32 := by
  have c276 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c277 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c278 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c279 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c280 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c281 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c282 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c283 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c284 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c285 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c286 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c287 := (leafCircuit_copies8 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c288 := (leafCircuit_copies9 a h).1
  have c289 := (leafCircuit_copies9 a h).2.1
  have c290 := (leafCircuit_copies9 a h).2.2.1
  have c291 := (leafCircuit_copies9 a h).2.2.2.1
  have c292 := (leafCircuit_copies9 a h).2.2.2.2.1
  have c293 := (leafCircuit_copies9 a h).2.2.2.2.2.1
  have c294 := (leafCircuit_copies9 a h).2.2.2.2.2.2.1
  have c295 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.1
  have c296 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.1
  have c297 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.1
  have c298 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.1
  have c299 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c300 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c301 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c302 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c303 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have hr := rangeCheck_of_row h (row := 8) (N := 59) (n := 32) rfl rfl (by decide) (by
    intro i hi1 hi2
    interval_cases i
    · exact c276.trans k0
    · exact c277.trans k0
    · exact c278.trans k0
    · exact c279.trans k0
    · exact c280.trans k0
    · exact c281.trans k0
    · exact c282.trans k0
    · exact c283.trans k0
    · exact c284.trans k0
    · exact c285.trans k0
    · exact c286.trans k0
    · exact c287.trans k0
    · exact c288.trans k0
    · exact c289.trans k0
    · exact c290.trans k0
    · exact c291.trans k0
    · exact c292.trans k0
    · exact c293.trans k0
    · exact c294.trans k0
    · exact c295.trans k0
    · exact c296.trans k0
    · exact c297.trans k0
    · exact c298.trans k0
    · exact c299.trans k0
    · exact c300.trans k0
    · exact c301.trans k0
    · exact c302.trans k0
    )
  rwa [c303] at hr

theorem leafCircuit_f57 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    rangeCheck (a (.virt 7)) 32 := by
  have c304 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c305 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c306 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c307 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c308 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c309 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c310 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c311 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c312 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c313 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c314 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c315 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c316 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c317 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c318 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c319 := (leafCircuit_copies9 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c320 := (leafCircuit_copies10 a h).1
  have c321 := (leafCircuit_copies10 a h).2.1
  have c322 := (leafCircuit_copies10 a h).2.2.1
  have c323 := (leafCircuit_copies10 a h).2.2.2.1
  have c324 := (leafCircuit_copies10 a h).2.2.2.2.1
  have c325 := (leafCircuit_copies10 a h).2.2.2.2.2.1
  have c326 := (leafCircuit_copies10 a h).2.2.2.2.2.2.1
  have c327 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.1
  have c328 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.1
  have c329 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.1
  have c330 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.1
  have c331 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have hr := rangeCheck_of_row h (row := 9) (N := 59) (n := 32) rfl rfl (by decide) (by
    intro i hi1 hi2
    interval_cases i
    · exact c304.trans k0
    · exact c305.trans k0
    · exact c306.trans k0
    · exact c307.trans k0
    · exact c308.trans k0
    · exact c309.trans k0
    · exact c310.trans k0
    · exact c311.trans k0
    · exact c312.trans k0
    · exact c313.trans k0
    · exact c314.trans k0
    · exact c315.trans k0
    · exact c316.trans k0
    · exact c317.trans k0
    · exact c318.trans k0
    · exact c319.trans k0
    · exact c320.trans k0
    · exact c321.trans k0
    · exact c322.trans k0
    · exact c323.trans k0
    · exact c324.trans k0
    · exact c325.trans k0
    · exact c326.trans k0
    · exact c327.trans k0
    · exact c328.trans k0
    · exact c329.trans k0
    · exact c330.trans k0
    )
  rwa [c331] at hr

theorem leafCircuit_f58 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 12 12) = spongeHash perm [a (.virt 1), a (.virt 2), a (.virt 3), a (.virt 4), a (.virt 5), a (.virt 6), a (.virt 0), a (.virt 7)] 0 ∧ a (.wire 12 13) = spongeHash perm [a (.virt 1), a (.virt 2), a (.virt 3), a (.virt 4), a (.virt 5), a (.virt 6), a (.virt 0), a (.virt 7)] 1 ∧ a (.wire 12 14) = spongeHash perm [a (.virt 1), a (.virt 2), a (.virt 3), a (.virt 4), a (.virt 5), a (.virt 6), a (.virt 0), a (.virt 7)] 2 ∧ a (.wire 12 15) = spongeHash perm [a (.virt 1), a (.virt 2), a (.virt 3), a (.virt 4), a (.virt 5), a (.virt 6), a (.virt 0), a (.virt 7)] 3) := by
  have c332 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c333 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c334 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c335 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c336 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c337 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c338 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c339 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c340 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c341 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c342 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c343 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c344 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c345 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c346 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c347 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c348 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c349 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c350 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c351 := (leafCircuit_copies10 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c352 := (leafCircuit_copies11 a h).1
  have c353 := (leafCircuit_copies11 a h).2.1
  have c354 := (leafCircuit_copies11 a h).2.2.1
  have c355 := (leafCircuit_copies11 a h).2.2.2.1
  have c356 := (leafCircuit_copies11 a h).2.2.2.2.1
  have c357 := (leafCircuit_copies11 a h).2.2.2.2.2.1
  have c358 := (leafCircuit_copies11 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_11_0 := arithEq_of_rows h (i := 0) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_0
  simp only [← c344, ← c345, k3, ← c346, k3] at e_11_0
  have hin0 : poseidon2In a 10 = addBlock (fun _ => 0) [a (.virt 1), a (.virt 2), a (.virt 3), a (.virt 4), a (.virt 5), a (.virt 6), a (.virt 0), a (.virt 7)] :=
    poseidon2In_first c332.symm c333.symm c334.symm c335.symm c336.symm c337.symm c338.symm c339.symm (c340.symm.trans k0) (c341.symm.trans k0) (c342.symm.trans k0) (c343.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 10) rfl rfl hin0
  have hin1 : poseidon2In a 12 = addBlock (poseidon2Out a 10) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c347 + e_11_0) (c348.symm.trans (add_zero _).symm) (c349.symm.trans (add_zero _).symm) (c350.symm.trans (add_zero _).symm) (c351.symm.trans (add_zero _).symm) (c352.symm.trans (add_zero _).symm) (c353.symm.trans (add_zero _).symm) (c354.symm.trans (add_zero _).symm) c355.symm c356.symm c357.symm c358.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 12) rfl rfl hin1
  have hpad : pad10 [a (.virt 1), a (.virt 2), a (.virt 3), a (.virt 4), a (.virt 5), a (.virt 6), a (.virt 0), a (.virt 7)] =
      [a (.virt 1), a (.virt 2), a (.virt 3), a (.virt 4), a (.virt 5), a (.virt 6), a (.virt 0), a (.virt 7)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ []) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f59 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 3) = band (a (.virt 12)) (a (.virt 14)) := by
  have c359 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.1
  have c360 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.1
  have c361 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.1
  have e_13_0 := arithEq_of_rows h (i := 0) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_0
  simp only [← c359, ← c360, ← c361] at e_13_0
  have hr := e_13_0
  simp only [band]
  linear_combination hr

theorem leafCircuit_f60 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 3) = a (.virt 14) := by
  have c362 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c362

theorem leafCircuit_f61 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 7) = band (a (.virt 14)) (a (.virt 15)) := by
  have c363 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c364 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c365 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_13_1 := arithEq_of_rows h (i := 1) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_1
  simp only [← c363, ← c364, ← c365] at e_13_1
  have hr := e_13_1
  simp only [band]
  linear_combination hr

theorem leafCircuit_f62 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 7) = a (.virt 15) := by
  have c366 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c366

theorem leafCircuit_f63 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 11) = band (a (.virt 15)) (a (.virt 16)) := by
  have c367 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c368 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c369 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_13_2 := arithEq_of_rows h (i := 2) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_2
  simp only [← c367, ← c368, ← c369] at e_13_2
  have hr := e_13_2
  simp only [band]
  linear_combination hr

theorem leafCircuit_f64 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 11) = a (.virt 16) := by
  have c370 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c370

theorem leafCircuit_f65 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 15) = band (a (.virt 16)) (a (.virt 17)) := by
  have c371 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c372 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c373 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_13_3 := arithEq_of_rows h (i := 3) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_3
  simp only [← c371, ← c372, ← c373] at e_13_3
  have hr := e_13_3
  simp only [band]
  linear_combination hr

theorem leafCircuit_f66 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 15) = a (.virt 17) := by
  have c374 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c374

theorem leafCircuit_f67 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 19) = band (a (.virt 17)) (a (.virt 18)) := by
  have c375 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c376 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c377 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_13_4 := arithEq_of_rows h (i := 4) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_4
  simp only [← c375, ← c376, ← c377] at e_13_4
  have hr := e_13_4
  simp only [band]
  linear_combination hr

theorem leafCircuit_f68 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 19) = a (.virt 18) := by
  have c378 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c378

theorem leafCircuit_f69 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 23) = band (a (.virt 18)) (a (.virt 19)) := by
  have c379 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c380 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c381 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_13_5 := arithEq_of_rows h (i := 5) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_5
  simp only [← c379, ← c380, ← c381] at e_13_5
  have hr := e_13_5
  simp only [band]
  linear_combination hr

theorem leafCircuit_f70 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 23) = a (.virt 19) := by
  have c382 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c382

theorem leafCircuit_f71 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 27) = band (a (.virt 19)) (a (.virt 20)) := by
  have c383 := (leafCircuit_copies11 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c384 := (leafCircuit_copies12 a h).1
  have c385 := (leafCircuit_copies12 a h).2.1
  have e_13_6 := arithEq_of_rows h (i := 6) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_6
  simp only [← c383, ← c384, ← c385] at e_13_6
  have hr := e_13_6
  simp only [band]
  linear_combination hr

theorem leafCircuit_f72 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 27) = a (.virt 20) := by
  have c386 := (leafCircuit_copies12 a h).2.2.1
  exact c386

theorem leafCircuit_f73 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 31) = band (a (.virt 20)) (a (.virt 21)) := by
  have c387 := (leafCircuit_copies12 a h).2.2.2.1
  have c388 := (leafCircuit_copies12 a h).2.2.2.2.1
  have c389 := (leafCircuit_copies12 a h).2.2.2.2.2.1
  have e_13_7 := arithEq_of_rows h (i := 7) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_7
  simp only [← c387, ← c388, ← c389] at e_13_7
  have hr := e_13_7
  simp only [band]
  linear_combination hr

theorem leafCircuit_f74 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 31) = a (.virt 21) := by
  have c390 := (leafCircuit_copies12 a h).2.2.2.2.2.2.1
  exact c390

theorem leafCircuit_f75 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 35) = band (a (.virt 21)) (a (.virt 22)) := by
  have c391 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.1
  have c392 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.1
  have c393 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.1
  have e_13_8 := arithEq_of_rows h (i := 8) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_8
  simp only [← c391, ← c392, ← c393] at e_13_8
  have hr := e_13_8
  simp only [band]
  linear_combination hr

theorem leafCircuit_f76 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 35) = a (.virt 22) := by
  have c394 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c394

theorem leafCircuit_f77 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 39) = band (a (.virt 22)) (a (.virt 23)) := by
  have c395 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c396 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c397 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_13_9 := arithEq_of_rows h (i := 9) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_9
  simp only [← c395, ← c396, ← c397] at e_13_9
  have hr := e_13_9
  simp only [band]
  linear_combination hr

theorem leafCircuit_f78 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 39) = a (.virt 23) := by
  have c398 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c398

theorem leafCircuit_f79 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 43) = band (a (.virt 23)) (a (.virt 24)) := by
  have c399 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c400 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c401 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_13_10 := arithEq_of_rows h (i := 10) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_10
  simp only [← c399, ← c400, ← c401] at e_13_10
  have hr := e_13_10
  simp only [band]
  linear_combination hr

theorem leafCircuit_f80 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 43) = a (.virt 24) := by
  have c402 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c402

theorem leafCircuit_f81 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 47) = band (a (.virt 24)) (a (.virt 25)) := by
  have c403 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c404 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c405 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_13_11 := arithEq_of_rows h (i := 11) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_11
  simp only [← c403, ← c404, ← c405] at e_13_11
  have hr := e_13_11
  simp only [band]
  linear_combination hr

theorem leafCircuit_f82 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 47) = a (.virt 25) := by
  have c406 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c406

theorem leafCircuit_f83 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 51) = band (a (.virt 25)) (a (.virt 26)) := by
  have c407 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c408 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c409 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_13_12 := arithEq_of_rows h (i := 12) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_12
  simp only [← c407, ← c408, ← c409] at e_13_12
  have hr := e_13_12
  simp only [band]
  linear_combination hr

theorem leafCircuit_f84 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 51) = a (.virt 26) := by
  have c410 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c410

theorem leafCircuit_f85 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 55) = band (a (.virt 26)) (a (.virt 27)) := by
  have c411 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c412 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c413 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_13_13 := arithEq_of_rows h (i := 13) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_13
  simp only [← c411, ← c412, ← c413] at e_13_13
  have hr := e_13_13
  simp only [band]
  linear_combination hr

theorem leafCircuit_f86 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 55) = a (.virt 27) := by
  have c414 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c414

theorem leafCircuit_f87 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 59) = band (a (.virt 27)) (a (.virt 28)) := by
  have c415 := (leafCircuit_copies12 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c416 := (leafCircuit_copies13 a h).1
  have c417 := (leafCircuit_copies13 a h).2.1
  have e_13_14 := arithEq_of_rows h (i := 14) leafCircuit_row13 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_13_14
  simp only [← c415, ← c416, ← c417] at e_13_14
  have hr := e_13_14
  simp only [band]
  linear_combination hr

theorem leafCircuit_f88 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 13 59) = a (.virt 28) := by
  have c418 := (leafCircuit_copies13 a h).2.2.1
  exact c418

theorem leafCircuit_f89 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 3 19) = bselect (a (.virt 285)) (a (.virt 33)) (a (.virt 29)) := by
  have c419 := (leafCircuit_copies13 a h).2.2.2.1
  have c420 := (leafCircuit_copies13 a h).2.2.2.2.1
  have c421 := (leafCircuit_copies13 a h).2.2.2.2.2.1
  have c422 := (leafCircuit_copies13 a h).2.2.2.2.2.2.1
  have c423 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.1
  have c424 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.1
  have e_3_3 := arithEq_of_rows h (i := 3) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_3
  simp only [← c419, ← c420, ← c421] at e_3_3
  have e_3_4 := arithEq_of_rows h (i := 4) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_4
  simp only [← c422, ← c423, ← c424] at e_3_4
  have hr := e_3_4
  simp only [e_3_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f90 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 3 27) = bselect (a (.virt 285)) (a (.virt 41)) (a (.virt 37)) := by
  have c425 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.1
  have c426 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.1
  have c427 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c428 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c429 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c430 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_3_5 := arithEq_of_rows h (i := 5) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_5
  simp only [← c425, ← c426, ← c427] at e_3_5
  have e_3_6 := arithEq_of_rows h (i := 6) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_6
  simp only [← c428, ← c429, ← c430] at e_3_6
  have hr := e_3_6
  simp only [e_3_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f91 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 3 35) = bselect (a (.virt 286)) (a (.wire 3 27)) (a (.wire 3 19)) := by
  have c431 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c432 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c433 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c434 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c435 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c436 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_3_7 := arithEq_of_rows h (i := 7) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_7
  simp only [← c431, ← c432, ← c433] at e_3_7
  have e_3_8 := arithEq_of_rows h (i := 8) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_8
  simp only [← c434, ← c435, ← c436] at e_3_8
  have hr := e_3_8
  simp only [e_3_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f92 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 3 35) = a (.wire 12 12) := by
  have c437 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c437

theorem leafCircuit_f93 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 3 43) = bselect (a (.virt 285)) (a (.virt 34)) (a (.virt 30)) := by
  have c438 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c439 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c440 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c441 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c442 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c443 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_3_9 := arithEq_of_rows h (i := 9) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_9
  simp only [← c438, ← c439, ← c440] at e_3_9
  have e_3_10 := arithEq_of_rows h (i := 10) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_10
  simp only [← c441, ← c442, ← c443] at e_3_10
  have hr := e_3_10
  simp only [e_3_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f94 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 3 51) = bselect (a (.virt 285)) (a (.virt 42)) (a (.virt 38)) := by
  have c444 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c445 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c446 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c447 := (leafCircuit_copies13 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c448 := (leafCircuit_copies14 a h).1
  have c449 := (leafCircuit_copies14 a h).2.1
  have e_3_11 := arithEq_of_rows h (i := 11) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_11
  simp only [← c444, ← c445, ← c446] at e_3_11
  have e_3_12 := arithEq_of_rows h (i := 12) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_12
  simp only [← c447, ← c448, ← c449] at e_3_12
  have hr := e_3_12
  simp only [e_3_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f95 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 3 59) = bselect (a (.virt 286)) (a (.wire 3 51)) (a (.wire 3 43)) := by
  have c450 := (leafCircuit_copies14 a h).2.2.1
  have c451 := (leafCircuit_copies14 a h).2.2.2.1
  have c452 := (leafCircuit_copies14 a h).2.2.2.2.1
  have c453 := (leafCircuit_copies14 a h).2.2.2.2.2.1
  have c454 := (leafCircuit_copies14 a h).2.2.2.2.2.2.1
  have c455 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.1
  have e_3_13 := arithEq_of_rows h (i := 13) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_13
  simp only [← c450, ← c451, ← c452] at e_3_13
  have e_3_14 := arithEq_of_rows h (i := 14) leafCircuit_row3 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_3_14
  simp only [← c453, ← c454, ← c455] at e_3_14
  have hr := e_3_14
  simp only [e_3_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f96 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 3 59) = a (.wire 12 13) := by
  have c456 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.1
  exact c456

theorem leafCircuit_f97 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 14 7) = bselect (a (.virt 285)) (a (.virt 35)) (a (.virt 31)) := by
  have c457 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.1
  have c458 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.1
  have c459 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c460 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c461 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c462 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_14_0 := arithEq_of_rows h (i := 0) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_0
  simp only [← c457, ← c458, ← c459] at e_14_0
  have e_14_1 := arithEq_of_rows h (i := 1) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_1
  simp only [← c460, ← c461, ← c462] at e_14_1
  have hr := e_14_1
  simp only [e_14_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f98 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 14 15) = bselect (a (.virt 285)) (a (.virt 43)) (a (.virt 39)) := by
  have c463 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c464 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c465 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c466 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c467 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c468 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_14_2 := arithEq_of_rows h (i := 2) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_2
  simp only [← c463, ← c464, ← c465] at e_14_2
  have e_14_3 := arithEq_of_rows h (i := 3) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_3
  simp only [← c466, ← c467, ← c468] at e_14_3
  have hr := e_14_3
  simp only [e_14_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f99 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 14 23) = bselect (a (.virt 286)) (a (.wire 14 15)) (a (.wire 14 7)) := by
  have c469 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c470 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c471 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c472 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c473 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c474 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_14_4 := arithEq_of_rows h (i := 4) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_4
  simp only [← c469, ← c470, ← c471] at e_14_4
  have e_14_5 := arithEq_of_rows h (i := 5) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_5
  simp only [← c472, ← c473, ← c474] at e_14_5
  have hr := e_14_5
  simp only [e_14_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f100 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 14 23) = a (.wire 12 14) := by
  have c475 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c475

theorem leafCircuit_f101 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 14 31) = bselect (a (.virt 285)) (a (.virt 36)) (a (.virt 32)) := by
  have c476 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c477 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c478 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c479 := (leafCircuit_copies14 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c480 := (leafCircuit_copies15 a h).1
  have c481 := (leafCircuit_copies15 a h).2.1
  have e_14_6 := arithEq_of_rows h (i := 6) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_6
  simp only [← c476, ← c477, ← c478] at e_14_6
  have e_14_7 := arithEq_of_rows h (i := 7) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_7
  simp only [← c479, ← c480, ← c481] at e_14_7
  have hr := e_14_7
  simp only [e_14_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f102 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 14 39) = bselect (a (.virt 285)) (a (.virt 44)) (a (.virt 40)) := by
  have c482 := (leafCircuit_copies15 a h).2.2.1
  have c483 := (leafCircuit_copies15 a h).2.2.2.1
  have c484 := (leafCircuit_copies15 a h).2.2.2.2.1
  have c485 := (leafCircuit_copies15 a h).2.2.2.2.2.1
  have c486 := (leafCircuit_copies15 a h).2.2.2.2.2.2.1
  have c487 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.1
  have e_14_8 := arithEq_of_rows h (i := 8) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_8
  simp only [← c482, ← c483, ← c484] at e_14_8
  have e_14_9 := arithEq_of_rows h (i := 9) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_9
  simp only [← c485, ← c486, ← c487] at e_14_9
  have hr := e_14_9
  simp only [e_14_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f103 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 14 47) = bselect (a (.virt 286)) (a (.wire 14 39)) (a (.wire 14 31)) := by
  have c488 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.1
  have c489 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.1
  have c490 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.1
  have c491 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c492 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c493 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_14_10 := arithEq_of_rows h (i := 10) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_10
  simp only [← c488, ← c489, ← c490] at e_14_10
  have e_14_11 := arithEq_of_rows h (i := 11) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_11
  simp only [← c491, ← c492, ← c493] at e_14_11
  have hr := e_14_11
  simp only [e_14_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f104 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 14 47) = a (.wire 12 15) := by
  have c494 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c494

theorem leafCircuit_f105 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 17 12) = spongeHash perm [a (.virt 29), a (.virt 30), a (.virt 31), a (.virt 32), a (.virt 33), a (.virt 34), a (.virt 35), a (.virt 36), a (.virt 37), a (.virt 38), a (.virt 39), a (.virt 40), a (.virt 41), a (.virt 42), a (.virt 43), a (.virt 44)] 0 ∧ a (.wire 17 13) = spongeHash perm [a (.virt 29), a (.virt 30), a (.virt 31), a (.virt 32), a (.virt 33), a (.virt 34), a (.virt 35), a (.virt 36), a (.virt 37), a (.virt 38), a (.virt 39), a (.virt 40), a (.virt 41), a (.virt 42), a (.virt 43), a (.virt 44)] 1 ∧ a (.wire 17 14) = spongeHash perm [a (.virt 29), a (.virt 30), a (.virt 31), a (.virt 32), a (.virt 33), a (.virt 34), a (.virt 35), a (.virt 36), a (.virt 37), a (.virt 38), a (.virt 39), a (.virt 40), a (.virt 41), a (.virt 42), a (.virt 43), a (.virt 44)] 2 ∧ a (.wire 17 15) = spongeHash perm [a (.virt 29), a (.virt 30), a (.virt 31), a (.virt 32), a (.virt 33), a (.virt 34), a (.virt 35), a (.virt 36), a (.virt 37), a (.virt 38), a (.virt 39), a (.virt 40), a (.virt 41), a (.virt 42), a (.virt 43), a (.virt 44)] 3) := by
  have c495 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c496 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c497 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c498 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c499 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c500 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c501 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c502 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c503 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c504 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c505 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c506 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c507 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c508 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c509 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c510 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c511 := (leafCircuit_copies15 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c512 := (leafCircuit_copies16 a h).1
  have c513 := (leafCircuit_copies16 a h).2.1
  have c514 := (leafCircuit_copies16 a h).2.2.1
  have c515 := (leafCircuit_copies16 a h).2.2.2.1
  have c516 := (leafCircuit_copies16 a h).2.2.2.2.1
  have c517 := (leafCircuit_copies16 a h).2.2.2.2.2.1
  have c518 := (leafCircuit_copies16 a h).2.2.2.2.2.2.1
  have c519 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.1
  have c520 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.1
  have c521 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.1
  have c522 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.1
  have c523 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c524 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c525 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c526 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c527 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c528 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c529 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c530 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c531 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c532 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c533 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c534 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c535 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c536 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c537 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c538 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c539 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c540 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c541 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c542 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c543 := (leafCircuit_copies16 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c544 := (leafCircuit_copies17 a h).1
  have c545 := (leafCircuit_copies17 a h).2.1
  have c546 := (leafCircuit_copies17 a h).2.2.1
  have c547 := (leafCircuit_copies17 a h).2.2.2.1
  have c548 := (leafCircuit_copies17 a h).2.2.2.2.1
  have c549 := (leafCircuit_copies17 a h).2.2.2.2.2.1
  have c550 := (leafCircuit_copies17 a h).2.2.2.2.2.2.1
  have c551 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.1
  have c552 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.1
  have c553 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.1
  have c554 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.1
  have c555 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c556 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c557 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_11_1 := arithEq_of_rows h (i := 1) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_1
  simp only [← c507, ← c508, k3, ← c509] at e_11_1
  have e_11_2 := arithEq_of_rows h (i := 2) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_2
  simp only [← c510, ← c511, k3, ← c512] at e_11_2
  have e_11_3 := arithEq_of_rows h (i := 3) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_3
  simp only [← c513, ← c514, k3, ← c515] at e_11_3
  have e_11_4 := arithEq_of_rows h (i := 4) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_4
  simp only [← c516, ← c517, k3, ← c518] at e_11_4
  have e_11_5 := arithEq_of_rows h (i := 5) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_5
  simp only [← c519, ← c520, k3, ← c521] at e_11_5
  have e_11_6 := arithEq_of_rows h (i := 6) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_6
  simp only [← c522, ← c523, k3, ← c524] at e_11_6
  have e_11_7 := arithEq_of_rows h (i := 7) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_7
  simp only [← c525, ← c526, k3, ← c527] at e_11_7
  have e_11_8 := arithEq_of_rows h (i := 8) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_8
  simp only [← c528, ← c529, k3, ← c530] at e_11_8
  have e_11_9 := arithEq_of_rows h (i := 9) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_9
  simp only [← c543, ← c544, k3, ← c545, k3] at e_11_9
  have hin0 : poseidon2In a 15 = addBlock (fun _ => 0) [a (.virt 29), a (.virt 30), a (.virt 31), a (.virt 32), a (.virt 33), a (.virt 34), a (.virt 35), a (.virt 36)] :=
    poseidon2In_first c495.symm c496.symm c497.symm c498.symm c499.symm c500.symm c501.symm c502.symm (c503.symm.trans k0) (c504.symm.trans k0) (c505.symm.trans k0) (c506.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 15) rfl rfl hin0
  have hin1 : poseidon2In a 16 = addBlock (poseidon2Out a 15) [a (.virt 37), a (.virt 38), a (.virt 39), a (.virt 40), a (.virt 41), a (.virt 42), a (.virt 43), a (.virt 44)] :=
    poseidon2In_chain (by linear_combination -c531 + e_11_1) (by linear_combination -c532 + e_11_2) (by linear_combination -c533 + e_11_3) (by linear_combination -c534 + e_11_4) (by linear_combination -c535 + e_11_5) (by linear_combination -c536 + e_11_6) (by linear_combination -c537 + e_11_7) (by linear_combination -c538 + e_11_8) c539.symm c540.symm c541.symm c542.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 16) rfl rfl hin1
  have hin2 : poseidon2In a 17 = addBlock (poseidon2Out a 16) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c546 + e_11_9) (c547.symm.trans (add_zero _).symm) (c548.symm.trans (add_zero _).symm) (c549.symm.trans (add_zero _).symm) (c550.symm.trans (add_zero _).symm) (c551.symm.trans (add_zero _).symm) (c552.symm.trans (add_zero _).symm) (c553.symm.trans (add_zero _).symm) c554.symm c555.symm c556.symm c557.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 17) rfl rfl hin2
  have hpad : pad10 [a (.virt 29), a (.virt 30), a (.virt 31), a (.virt 32), a (.virt 33), a (.virt 34), a (.virt 35), a (.virt 36), a (.virt 37), a (.virt 38), a (.virt 39), a (.virt 40), a (.virt 41), a (.virt 42), a (.virt 43), a (.virt 44)] =
      [a (.virt 29), a (.virt 30), a (.virt 31), a (.virt 32), a (.virt 33), a (.virt 34), a (.virt 35), a (.virt 36)] ++ ([a (.virt 37), a (.virt 38), a (.virt 39), a (.virt 40), a (.virt 41), a (.virt 42), a (.virt 43), a (.virt 44)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f106 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 14 55) = bselect (a (.virt 12)) (a (.wire 17 12)) (a (.wire 12 12)) := by
  have c558 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c559 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c560 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c561 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c562 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c563 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_14_12 := arithEq_of_rows h (i := 12) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_12
  simp only [← c558, ← c559, ← c560] at e_14_12
  have e_14_13 := arithEq_of_rows h (i := 13) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_13
  simp only [← c561, ← c562, ← c563] at e_14_13
  have hr := e_14_13
  simp only [e_14_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f107 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 18 3) = bselect (a (.virt 12)) (a (.wire 17 13)) (a (.wire 12 13)) := by
  have c564 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c565 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c566 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c567 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c568 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c569 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_14_14 := arithEq_of_rows h (i := 14) leafCircuit_row14 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_14_14
  simp only [← c564, ← c565, ← c566] at e_14_14
  have e_18_0 := arithEq_of_rows h (i := 0) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_0
  simp only [← c567, ← c568, ← c569] at e_18_0
  have hr := e_18_0
  simp only [e_14_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f108 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 18 11) = bselect (a (.virt 12)) (a (.wire 17 14)) (a (.wire 12 14)) := by
  have c570 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c571 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c572 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c573 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c574 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c575 := (leafCircuit_copies17 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_18_1 := arithEq_of_rows h (i := 1) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_1
  simp only [← c570, ← c571, ← c572] at e_18_1
  have e_18_2 := arithEq_of_rows h (i := 2) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_2
  simp only [← c573, ← c574, ← c575] at e_18_2
  have hr := e_18_2
  simp only [e_18_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f109 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 18 19) = bselect (a (.virt 12)) (a (.wire 17 15)) (a (.wire 12 15)) := by
  have c576 := (leafCircuit_copies18 a h).1
  have c577 := (leafCircuit_copies18 a h).2.1
  have c578 := (leafCircuit_copies18 a h).2.2.1
  have c579 := (leafCircuit_copies18 a h).2.2.2.1
  have c580 := (leafCircuit_copies18 a h).2.2.2.2.1
  have c581 := (leafCircuit_copies18 a h).2.2.2.2.2.1
  have e_18_3 := arithEq_of_rows h (i := 3) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_3
  simp only [← c576, ← c577, ← c578] at e_18_3
  have e_18_4 := arithEq_of_rows h (i := 4) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_4
  simp only [← c579, ← c580, ← c581] at e_18_4
  have hr := e_18_4
  simp only [e_18_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f110 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 18 27) = bselect (a (.virt 287)) (a (.virt 49)) (a (.virt 45)) := by
  have c582 := (leafCircuit_copies18 a h).2.2.2.2.2.2.1
  have c583 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.1
  have c584 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.1
  have c585 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.1
  have c586 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.1
  have c587 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_18_5 := arithEq_of_rows h (i := 5) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_5
  simp only [← c582, ← c583, ← c584] at e_18_5
  have e_18_6 := arithEq_of_rows h (i := 6) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_6
  simp only [← c585, ← c586, ← c587] at e_18_6
  have hr := e_18_6
  simp only [e_18_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f111 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 18 35) = bselect (a (.virt 287)) (a (.virt 57)) (a (.virt 53)) := by
  have c588 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c589 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c590 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c591 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c592 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c593 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_18_7 := arithEq_of_rows h (i := 7) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_7
  simp only [← c588, ← c589, ← c590] at e_18_7
  have e_18_8 := arithEq_of_rows h (i := 8) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_8
  simp only [← c591, ← c592, ← c593] at e_18_8
  have hr := e_18_8
  simp only [e_18_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f112 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 18 43) = bselect (a (.virt 288)) (a (.wire 18 35)) (a (.wire 18 27)) := by
  have c594 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c595 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c596 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c597 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c598 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c599 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_18_9 := arithEq_of_rows h (i := 9) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_9
  simp only [← c594, ← c595, ← c596] at e_18_9
  have e_18_10 := arithEq_of_rows h (i := 10) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_10
  simp only [← c597, ← c598, ← c599] at e_18_10
  have hr := e_18_10
  simp only [e_18_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f113 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 18 43) = a (.wire 14 55) := by
  have c600 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c600

theorem leafCircuit_f114 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 18 51) = bselect (a (.virt 287)) (a (.virt 50)) (a (.virt 46)) := by
  have c601 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c602 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c603 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c604 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c605 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c606 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_18_11 := arithEq_of_rows h (i := 11) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_11
  simp only [← c601, ← c602, ← c603] at e_18_11
  have e_18_12 := arithEq_of_rows h (i := 12) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_12
  simp only [← c604, ← c605, ← c606] at e_18_12
  have hr := e_18_12
  simp only [e_18_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f115 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 18 59) = bselect (a (.virt 287)) (a (.virt 58)) (a (.virt 54)) := by
  have c607 := (leafCircuit_copies18 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c608 := (leafCircuit_copies19 a h).1
  have c609 := (leafCircuit_copies19 a h).2.1
  have c610 := (leafCircuit_copies19 a h).2.2.1
  have c611 := (leafCircuit_copies19 a h).2.2.2.1
  have c612 := (leafCircuit_copies19 a h).2.2.2.2.1
  have e_18_13 := arithEq_of_rows h (i := 13) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_13
  simp only [← c607, ← c608, ← c609] at e_18_13
  have e_18_14 := arithEq_of_rows h (i := 14) leafCircuit_row18 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_18_14
  simp only [← c610, ← c611, ← c612] at e_18_14
  have hr := e_18_14
  simp only [e_18_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f116 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 19 7) = bselect (a (.virt 288)) (a (.wire 18 59)) (a (.wire 18 51)) := by
  have c613 := (leafCircuit_copies19 a h).2.2.2.2.2.1
  have c614 := (leafCircuit_copies19 a h).2.2.2.2.2.2.1
  have c615 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.1
  have c616 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.1
  have c617 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.1
  have c618 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_19_0 := arithEq_of_rows h (i := 0) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_0
  simp only [← c613, ← c614, ← c615] at e_19_0
  have e_19_1 := arithEq_of_rows h (i := 1) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_1
  simp only [← c616, ← c617, ← c618] at e_19_1
  have hr := e_19_1
  simp only [e_19_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f117 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 19 7) = a (.wire 18 3) := by
  have c619 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c619

theorem leafCircuit_f118 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 19 15) = bselect (a (.virt 287)) (a (.virt 51)) (a (.virt 47)) := by
  have c620 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c621 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c622 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c623 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c624 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c625 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_19_2 := arithEq_of_rows h (i := 2) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_2
  simp only [← c620, ← c621, ← c622] at e_19_2
  have e_19_3 := arithEq_of_rows h (i := 3) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_3
  simp only [← c623, ← c624, ← c625] at e_19_3
  have hr := e_19_3
  simp only [e_19_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f119 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 19 23) = bselect (a (.virt 287)) (a (.virt 59)) (a (.virt 55)) := by
  have c626 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c627 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c628 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c629 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c630 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c631 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_19_4 := arithEq_of_rows h (i := 4) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_4
  simp only [← c626, ← c627, ← c628] at e_19_4
  have e_19_5 := arithEq_of_rows h (i := 5) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_5
  simp only [← c629, ← c630, ← c631] at e_19_5
  have hr := e_19_5
  simp only [e_19_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f120 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 19 31) = bselect (a (.virt 288)) (a (.wire 19 23)) (a (.wire 19 15)) := by
  have c632 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c633 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c634 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c635 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c636 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c637 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_19_6 := arithEq_of_rows h (i := 6) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_6
  simp only [← c632, ← c633, ← c634] at e_19_6
  have e_19_7 := arithEq_of_rows h (i := 7) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_7
  simp only [← c635, ← c636, ← c637] at e_19_7
  have hr := e_19_7
  simp only [e_19_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f121 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 19 31) = a (.wire 18 11) := by
  have c638 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c638

theorem leafCircuit_f122 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 19 39) = bselect (a (.virt 287)) (a (.virt 52)) (a (.virt 48)) := by
  have c639 := (leafCircuit_copies19 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c640 := (leafCircuit_copies20 a h).1
  have c641 := (leafCircuit_copies20 a h).2.1
  have c642 := (leafCircuit_copies20 a h).2.2.1
  have c643 := (leafCircuit_copies20 a h).2.2.2.1
  have c644 := (leafCircuit_copies20 a h).2.2.2.2.1
  have e_19_8 := arithEq_of_rows h (i := 8) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_8
  simp only [← c639, ← c640, ← c641] at e_19_8
  have e_19_9 := arithEq_of_rows h (i := 9) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_9
  simp only [← c642, ← c643, ← c644] at e_19_9
  have hr := e_19_9
  simp only [e_19_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f123 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 19 47) = bselect (a (.virt 287)) (a (.virt 60)) (a (.virt 56)) := by
  have c645 := (leafCircuit_copies20 a h).2.2.2.2.2.1
  have c646 := (leafCircuit_copies20 a h).2.2.2.2.2.2.1
  have c647 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.1
  have c648 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.1
  have c649 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.1
  have c650 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_19_10 := arithEq_of_rows h (i := 10) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_10
  simp only [← c645, ← c646, ← c647] at e_19_10
  have e_19_11 := arithEq_of_rows h (i := 11) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_11
  simp only [← c648, ← c649, ← c650] at e_19_11
  have hr := e_19_11
  simp only [e_19_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f124 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 19 55) = bselect (a (.virt 288)) (a (.wire 19 47)) (a (.wire 19 39)) := by
  have c651 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c652 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c653 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c654 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c655 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c656 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_19_12 := arithEq_of_rows h (i := 12) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_12
  simp only [← c651, ← c652, ← c653] at e_19_12
  have e_19_13 := arithEq_of_rows h (i := 13) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_13
  simp only [← c654, ← c655, ← c656] at e_19_13
  have hr := e_19_13
  simp only [e_19_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f125 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 19 55) = a (.wire 18 19) := by
  have c657 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c657

theorem leafCircuit_f126 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 23 12) = spongeHash perm [a (.virt 45), a (.virt 46), a (.virt 47), a (.virt 48), a (.virt 49), a (.virt 50), a (.virt 51), a (.virt 52), a (.virt 53), a (.virt 54), a (.virt 55), a (.virt 56), a (.virt 57), a (.virt 58), a (.virt 59), a (.virt 60)] 0 ∧ a (.wire 23 13) = spongeHash perm [a (.virt 45), a (.virt 46), a (.virt 47), a (.virt 48), a (.virt 49), a (.virt 50), a (.virt 51), a (.virt 52), a (.virt 53), a (.virt 54), a (.virt 55), a (.virt 56), a (.virt 57), a (.virt 58), a (.virt 59), a (.virt 60)] 1 ∧ a (.wire 23 14) = spongeHash perm [a (.virt 45), a (.virt 46), a (.virt 47), a (.virt 48), a (.virt 49), a (.virt 50), a (.virt 51), a (.virt 52), a (.virt 53), a (.virt 54), a (.virt 55), a (.virt 56), a (.virt 57), a (.virt 58), a (.virt 59), a (.virt 60)] 2 ∧ a (.wire 23 15) = spongeHash perm [a (.virt 45), a (.virt 46), a (.virt 47), a (.virt 48), a (.virt 49), a (.virt 50), a (.virt 51), a (.virt 52), a (.virt 53), a (.virt 54), a (.virt 55), a (.virt 56), a (.virt 57), a (.virt 58), a (.virt 59), a (.virt 60)] 3) := by
  have c658 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c659 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c660 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c661 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c662 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c663 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c664 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c665 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c666 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c667 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c668 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c669 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c670 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c671 := (leafCircuit_copies20 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c672 := (leafCircuit_copies21 a h).1
  have c673 := (leafCircuit_copies21 a h).2.1
  have c674 := (leafCircuit_copies21 a h).2.2.1
  have c675 := (leafCircuit_copies21 a h).2.2.2.1
  have c676 := (leafCircuit_copies21 a h).2.2.2.2.1
  have c677 := (leafCircuit_copies21 a h).2.2.2.2.2.1
  have c678 := (leafCircuit_copies21 a h).2.2.2.2.2.2.1
  have c679 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.1
  have c680 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.1
  have c681 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.1
  have c682 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.1
  have c683 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c684 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c685 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c686 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c687 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c688 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c689 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c690 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c691 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c692 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c693 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c694 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c695 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c696 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c697 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c698 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c699 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c700 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c701 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c702 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c703 := (leafCircuit_copies21 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c704 := (leafCircuit_copies22 a h).1
  have c705 := (leafCircuit_copies22 a h).2.1
  have c706 := (leafCircuit_copies22 a h).2.2.1
  have c707 := (leafCircuit_copies22 a h).2.2.2.1
  have c708 := (leafCircuit_copies22 a h).2.2.2.2.1
  have c709 := (leafCircuit_copies22 a h).2.2.2.2.2.1
  have c710 := (leafCircuit_copies22 a h).2.2.2.2.2.2.1
  have c711 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.1
  have c712 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.1
  have c713 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.1
  have c714 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.1
  have c715 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c716 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c717 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c718 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c719 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c720 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_11_10 := arithEq_of_rows h (i := 10) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_10
  simp only [← c670, ← c671, k3, ← c672] at e_11_10
  have e_11_11 := arithEq_of_rows h (i := 11) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_11
  simp only [← c673, ← c674, k3, ← c675] at e_11_11
  have e_11_12 := arithEq_of_rows h (i := 12) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_12
  simp only [← c676, ← c677, k3, ← c678] at e_11_12
  have e_11_13 := arithEq_of_rows h (i := 13) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_13
  simp only [← c679, ← c680, k3, ← c681] at e_11_13
  have e_11_14 := arithEq_of_rows h (i := 14) leafCircuit_row11 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_11_14
  simp only [← c682, ← c683, k3, ← c684] at e_11_14
  have e_21_0 := arithEq_of_rows h (i := 0) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_0
  simp only [← c685, ← c686, k3, ← c687] at e_21_0
  have e_21_1 := arithEq_of_rows h (i := 1) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_1
  simp only [← c688, ← c689, k3, ← c690] at e_21_1
  have e_21_2 := arithEq_of_rows h (i := 2) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_2
  simp only [← c691, ← c692, k3, ← c693] at e_21_2
  have e_21_3 := arithEq_of_rows h (i := 3) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_3
  simp only [← c706, ← c707, k3, ← c708, k3] at e_21_3
  have hin0 : poseidon2In a 20 = addBlock (fun _ => 0) [a (.virt 45), a (.virt 46), a (.virt 47), a (.virt 48), a (.virt 49), a (.virt 50), a (.virt 51), a (.virt 52)] :=
    poseidon2In_first c658.symm c659.symm c660.symm c661.symm c662.symm c663.symm c664.symm c665.symm (c666.symm.trans k0) (c667.symm.trans k0) (c668.symm.trans k0) (c669.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 20) rfl rfl hin0
  have hin1 : poseidon2In a 22 = addBlock (poseidon2Out a 20) [a (.virt 53), a (.virt 54), a (.virt 55), a (.virt 56), a (.virt 57), a (.virt 58), a (.virt 59), a (.virt 60)] :=
    poseidon2In_chain (by linear_combination -c694 + e_11_10) (by linear_combination -c695 + e_11_11) (by linear_combination -c696 + e_11_12) (by linear_combination -c697 + e_11_13) (by linear_combination -c698 + e_11_14) (by linear_combination -c699 + e_21_0) (by linear_combination -c700 + e_21_1) (by linear_combination -c701 + e_21_2) c702.symm c703.symm c704.symm c705.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 22) rfl rfl hin1
  have hin2 : poseidon2In a 23 = addBlock (poseidon2Out a 22) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c709 + e_21_3) (c710.symm.trans (add_zero _).symm) (c711.symm.trans (add_zero _).symm) (c712.symm.trans (add_zero _).symm) (c713.symm.trans (add_zero _).symm) (c714.symm.trans (add_zero _).symm) (c715.symm.trans (add_zero _).symm) (c716.symm.trans (add_zero _).symm) c717.symm c718.symm c719.symm c720.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 23) rfl rfl hin2
  have hpad : pad10 [a (.virt 45), a (.virt 46), a (.virt 47), a (.virt 48), a (.virt 49), a (.virt 50), a (.virt 51), a (.virt 52), a (.virt 53), a (.virt 54), a (.virt 55), a (.virt 56), a (.virt 57), a (.virt 58), a (.virt 59), a (.virt 60)] =
      [a (.virt 45), a (.virt 46), a (.virt 47), a (.virt 48), a (.virt 49), a (.virt 50), a (.virt 51), a (.virt 52)] ++ ([a (.virt 53), a (.virt 54), a (.virt 55), a (.virt 56), a (.virt 57), a (.virt 58), a (.virt 59), a (.virt 60)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f127 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 24 3) = bselect (a (.virt 14)) (a (.wire 23 12)) (a (.wire 14 55)) := by
  have c721 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c722 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c723 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c724 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c725 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c726 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_19_14 := arithEq_of_rows h (i := 14) leafCircuit_row19 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_19_14
  simp only [← c721, ← c722, ← c723] at e_19_14
  have e_24_0 := arithEq_of_rows h (i := 0) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_0
  simp only [← c724, ← c725, ← c726] at e_24_0
  have hr := e_24_0
  simp only [e_19_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f128 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 24 11) = bselect (a (.virt 14)) (a (.wire 23 13)) (a (.wire 18 3)) := by
  have c727 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c728 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c729 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c730 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c731 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c732 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_24_1 := arithEq_of_rows h (i := 1) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_1
  simp only [← c727, ← c728, ← c729] at e_24_1
  have e_24_2 := arithEq_of_rows h (i := 2) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_2
  simp only [← c730, ← c731, ← c732] at e_24_2
  have hr := e_24_2
  simp only [e_24_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f129 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 24 19) = bselect (a (.virt 14)) (a (.wire 23 14)) (a (.wire 18 11)) := by
  have c733 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c734 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c735 := (leafCircuit_copies22 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c736 := (leafCircuit_copies23 a h).1
  have c737 := (leafCircuit_copies23 a h).2.1
  have c738 := (leafCircuit_copies23 a h).2.2.1
  have e_24_3 := arithEq_of_rows h (i := 3) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_3
  simp only [← c733, ← c734, ← c735] at e_24_3
  have e_24_4 := arithEq_of_rows h (i := 4) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_4
  simp only [← c736, ← c737, ← c738] at e_24_4
  have hr := e_24_4
  simp only [e_24_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f130 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 24 27) = bselect (a (.virt 14)) (a (.wire 23 15)) (a (.wire 18 19)) := by
  have c739 := (leafCircuit_copies23 a h).2.2.2.1
  have c740 := (leafCircuit_copies23 a h).2.2.2.2.1
  have c741 := (leafCircuit_copies23 a h).2.2.2.2.2.1
  have c742 := (leafCircuit_copies23 a h).2.2.2.2.2.2.1
  have c743 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.1
  have c744 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.1
  have e_24_5 := arithEq_of_rows h (i := 5) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_5
  simp only [← c739, ← c740, ← c741] at e_24_5
  have e_24_6 := arithEq_of_rows h (i := 6) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_6
  simp only [← c742, ← c743, ← c744] at e_24_6
  have hr := e_24_6
  simp only [e_24_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f131 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 24 35) = bselect (a (.virt 289)) (a (.virt 65)) (a (.virt 61)) := by
  have c745 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.1
  have c746 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.1
  have c747 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c748 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c749 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c750 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_24_7 := arithEq_of_rows h (i := 7) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_7
  simp only [← c745, ← c746, ← c747] at e_24_7
  have e_24_8 := arithEq_of_rows h (i := 8) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_8
  simp only [← c748, ← c749, ← c750] at e_24_8
  have hr := e_24_8
  simp only [e_24_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f132 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 24 43) = bselect (a (.virt 289)) (a (.virt 73)) (a (.virt 69)) := by
  have c751 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c752 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c753 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c754 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c755 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c756 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_24_9 := arithEq_of_rows h (i := 9) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_9
  simp only [← c751, ← c752, ← c753] at e_24_9
  have e_24_10 := arithEq_of_rows h (i := 10) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_10
  simp only [← c754, ← c755, ← c756] at e_24_10
  have hr := e_24_10
  simp only [e_24_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f133 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 24 51) = bselect (a (.virt 290)) (a (.wire 24 43)) (a (.wire 24 35)) := by
  have c757 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c758 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c759 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c760 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c761 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c762 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_24_11 := arithEq_of_rows h (i := 11) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_11
  simp only [← c757, ← c758, ← c759] at e_24_11
  have e_24_12 := arithEq_of_rows h (i := 12) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_12
  simp only [← c760, ← c761, ← c762] at e_24_12
  have hr := e_24_12
  simp only [e_24_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f134 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 24 51) = a (.wire 24 3) := by
  have c763 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c763

theorem leafCircuit_f135 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 24 59) = bselect (a (.virt 289)) (a (.virt 66)) (a (.virt 62)) := by
  have c764 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c765 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c766 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c767 := (leafCircuit_copies23 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c768 := (leafCircuit_copies24 a h).1
  have c769 := (leafCircuit_copies24 a h).2.1
  have e_24_13 := arithEq_of_rows h (i := 13) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_13
  simp only [← c764, ← c765, ← c766] at e_24_13
  have e_24_14 := arithEq_of_rows h (i := 14) leafCircuit_row24 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_24_14
  simp only [← c767, ← c768, ← c769] at e_24_14
  have hr := e_24_14
  simp only [e_24_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f136 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 25 7) = bselect (a (.virt 289)) (a (.virt 74)) (a (.virt 70)) := by
  have c770 := (leafCircuit_copies24 a h).2.2.1
  have c771 := (leafCircuit_copies24 a h).2.2.2.1
  have c772 := (leafCircuit_copies24 a h).2.2.2.2.1
  have c773 := (leafCircuit_copies24 a h).2.2.2.2.2.1
  have c774 := (leafCircuit_copies24 a h).2.2.2.2.2.2.1
  have c775 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.1
  have e_25_0 := arithEq_of_rows h (i := 0) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_0
  simp only [← c770, ← c771, ← c772] at e_25_0
  have e_25_1 := arithEq_of_rows h (i := 1) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_1
  simp only [← c773, ← c774, ← c775] at e_25_1
  have hr := e_25_1
  simp only [e_25_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f137 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 25 15) = bselect (a (.virt 290)) (a (.wire 25 7)) (a (.wire 24 59)) := by
  have c776 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.1
  have c777 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.1
  have c778 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.1
  have c779 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c780 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c781 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_25_2 := arithEq_of_rows h (i := 2) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_2
  simp only [← c776, ← c777, ← c778] at e_25_2
  have e_25_3 := arithEq_of_rows h (i := 3) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_3
  simp only [← c779, ← c780, ← c781] at e_25_3
  have hr := e_25_3
  simp only [e_25_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f138 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 25 15) = a (.wire 24 11) := by
  have c782 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c782

theorem leafCircuit_f139 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 25 23) = bselect (a (.virt 289)) (a (.virt 67)) (a (.virt 63)) := by
  have c783 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c784 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c785 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c786 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c787 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c788 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_25_4 := arithEq_of_rows h (i := 4) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_4
  simp only [← c783, ← c784, ← c785] at e_25_4
  have e_25_5 := arithEq_of_rows h (i := 5) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_5
  simp only [← c786, ← c787, ← c788] at e_25_5
  have hr := e_25_5
  simp only [e_25_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f140 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 25 31) = bselect (a (.virt 289)) (a (.virt 75)) (a (.virt 71)) := by
  have c789 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c790 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c791 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c792 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c793 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c794 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_25_6 := arithEq_of_rows h (i := 6) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_6
  simp only [← c789, ← c790, ← c791] at e_25_6
  have e_25_7 := arithEq_of_rows h (i := 7) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_7
  simp only [← c792, ← c793, ← c794] at e_25_7
  have hr := e_25_7
  simp only [e_25_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f141 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 25 39) = bselect (a (.virt 290)) (a (.wire 25 31)) (a (.wire 25 23)) := by
  have c795 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c796 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c797 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c798 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c799 := (leafCircuit_copies24 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c800 := (leafCircuit_copies25 a h).1
  have e_25_8 := arithEq_of_rows h (i := 8) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_8
  simp only [← c795, ← c796, ← c797] at e_25_8
  have e_25_9 := arithEq_of_rows h (i := 9) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_9
  simp only [← c798, ← c799, ← c800] at e_25_9
  have hr := e_25_9
  simp only [e_25_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f142 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 25 39) = a (.wire 24 19) := by
  have c801 := (leafCircuit_copies25 a h).2.1
  exact c801

theorem leafCircuit_f143 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 25 47) = bselect (a (.virt 289)) (a (.virt 68)) (a (.virt 64)) := by
  have c802 := (leafCircuit_copies25 a h).2.2.1
  have c803 := (leafCircuit_copies25 a h).2.2.2.1
  have c804 := (leafCircuit_copies25 a h).2.2.2.2.1
  have c805 := (leafCircuit_copies25 a h).2.2.2.2.2.1
  have c806 := (leafCircuit_copies25 a h).2.2.2.2.2.2.1
  have c807 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.1
  have e_25_10 := arithEq_of_rows h (i := 10) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_10
  simp only [← c802, ← c803, ← c804] at e_25_10
  have e_25_11 := arithEq_of_rows h (i := 11) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_11
  simp only [← c805, ← c806, ← c807] at e_25_11
  have hr := e_25_11
  simp only [e_25_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f144 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 25 55) = bselect (a (.virt 289)) (a (.virt 76)) (a (.virt 72)) := by
  have c808 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.1
  have c809 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.1
  have c810 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.1
  have c811 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c812 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c813 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_25_12 := arithEq_of_rows h (i := 12) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_12
  simp only [← c808, ← c809, ← c810] at e_25_12
  have e_25_13 := arithEq_of_rows h (i := 13) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_13
  simp only [← c811, ← c812, ← c813] at e_25_13
  have hr := e_25_13
  simp only [e_25_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f145 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 26 3) = bselect (a (.virt 290)) (a (.wire 25 55)) (a (.wire 25 47)) := by
  have c814 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c815 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c816 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c817 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c818 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c819 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_25_14 := arithEq_of_rows h (i := 14) leafCircuit_row25 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_25_14
  simp only [← c814, ← c815, ← c816] at e_25_14
  have e_26_0 := arithEq_of_rows h (i := 0) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_0
  simp only [← c817, ← c818, ← c819] at e_26_0
  have hr := e_26_0
  simp only [e_25_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f146 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 26 3) = a (.wire 24 27) := by
  have c820 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c820

theorem leafCircuit_f147 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 29 12) = spongeHash perm [a (.virt 61), a (.virt 62), a (.virt 63), a (.virt 64), a (.virt 65), a (.virt 66), a (.virt 67), a (.virt 68), a (.virt 69), a (.virt 70), a (.virt 71), a (.virt 72), a (.virt 73), a (.virt 74), a (.virt 75), a (.virt 76)] 0 ∧ a (.wire 29 13) = spongeHash perm [a (.virt 61), a (.virt 62), a (.virt 63), a (.virt 64), a (.virt 65), a (.virt 66), a (.virt 67), a (.virt 68), a (.virt 69), a (.virt 70), a (.virt 71), a (.virt 72), a (.virt 73), a (.virt 74), a (.virt 75), a (.virt 76)] 1 ∧ a (.wire 29 14) = spongeHash perm [a (.virt 61), a (.virt 62), a (.virt 63), a (.virt 64), a (.virt 65), a (.virt 66), a (.virt 67), a (.virt 68), a (.virt 69), a (.virt 70), a (.virt 71), a (.virt 72), a (.virt 73), a (.virt 74), a (.virt 75), a (.virt 76)] 2 ∧ a (.wire 29 15) = spongeHash perm [a (.virt 61), a (.virt 62), a (.virt 63), a (.virt 64), a (.virt 65), a (.virt 66), a (.virt 67), a (.virt 68), a (.virt 69), a (.virt 70), a (.virt 71), a (.virt 72), a (.virt 73), a (.virt 74), a (.virt 75), a (.virt 76)] 3) := by
  have c821 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c822 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c823 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c824 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c825 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c826 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c827 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c828 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c829 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c830 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c831 := (leafCircuit_copies25 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c832 := (leafCircuit_copies26 a h).1
  have c833 := (leafCircuit_copies26 a h).2.1
  have c834 := (leafCircuit_copies26 a h).2.2.1
  have c835 := (leafCircuit_copies26 a h).2.2.2.1
  have c836 := (leafCircuit_copies26 a h).2.2.2.2.1
  have c837 := (leafCircuit_copies26 a h).2.2.2.2.2.1
  have c838 := (leafCircuit_copies26 a h).2.2.2.2.2.2.1
  have c839 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.1
  have c840 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.1
  have c841 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.1
  have c842 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.1
  have c843 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c844 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c845 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c846 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c847 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c848 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c849 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c850 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c851 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c852 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c853 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c854 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c855 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c856 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c857 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c858 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c859 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c860 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c861 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c862 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c863 := (leafCircuit_copies26 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c864 := (leafCircuit_copies27 a h).1
  have c865 := (leafCircuit_copies27 a h).2.1
  have c866 := (leafCircuit_copies27 a h).2.2.1
  have c867 := (leafCircuit_copies27 a h).2.2.2.1
  have c868 := (leafCircuit_copies27 a h).2.2.2.2.1
  have c869 := (leafCircuit_copies27 a h).2.2.2.2.2.1
  have c870 := (leafCircuit_copies27 a h).2.2.2.2.2.2.1
  have c871 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.1
  have c872 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.1
  have c873 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.1
  have c874 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.1
  have c875 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c876 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c877 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c878 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c879 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c880 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c881 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c882 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c883 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_21_4 := arithEq_of_rows h (i := 4) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_4
  simp only [← c833, ← c834, k3, ← c835] at e_21_4
  have e_21_5 := arithEq_of_rows h (i := 5) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_5
  simp only [← c836, ← c837, k3, ← c838] at e_21_5
  have e_21_6 := arithEq_of_rows h (i := 6) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_6
  simp only [← c839, ← c840, k3, ← c841] at e_21_6
  have e_21_7 := arithEq_of_rows h (i := 7) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_7
  simp only [← c842, ← c843, k3, ← c844] at e_21_7
  have e_21_8 := arithEq_of_rows h (i := 8) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_8
  simp only [← c845, ← c846, k3, ← c847] at e_21_8
  have e_21_9 := arithEq_of_rows h (i := 9) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_9
  simp only [← c848, ← c849, k3, ← c850] at e_21_9
  have e_21_10 := arithEq_of_rows h (i := 10) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_10
  simp only [← c851, ← c852, k3, ← c853] at e_21_10
  have e_21_11 := arithEq_of_rows h (i := 11) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_11
  simp only [← c854, ← c855, k3, ← c856] at e_21_11
  have e_21_12 := arithEq_of_rows h (i := 12) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_12
  simp only [← c869, ← c870, k3, ← c871, k3] at e_21_12
  have hin0 : poseidon2In a 27 = addBlock (fun _ => 0) [a (.virt 61), a (.virt 62), a (.virt 63), a (.virt 64), a (.virt 65), a (.virt 66), a (.virt 67), a (.virt 68)] :=
    poseidon2In_first c821.symm c822.symm c823.symm c824.symm c825.symm c826.symm c827.symm c828.symm (c829.symm.trans k0) (c830.symm.trans k0) (c831.symm.trans k0) (c832.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 27) rfl rfl hin0
  have hin1 : poseidon2In a 28 = addBlock (poseidon2Out a 27) [a (.virt 69), a (.virt 70), a (.virt 71), a (.virt 72), a (.virt 73), a (.virt 74), a (.virt 75), a (.virt 76)] :=
    poseidon2In_chain (by linear_combination -c857 + e_21_4) (by linear_combination -c858 + e_21_5) (by linear_combination -c859 + e_21_6) (by linear_combination -c860 + e_21_7) (by linear_combination -c861 + e_21_8) (by linear_combination -c862 + e_21_9) (by linear_combination -c863 + e_21_10) (by linear_combination -c864 + e_21_11) c865.symm c866.symm c867.symm c868.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 28) rfl rfl hin1
  have hin2 : poseidon2In a 29 = addBlock (poseidon2Out a 28) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c872 + e_21_12) (c873.symm.trans (add_zero _).symm) (c874.symm.trans (add_zero _).symm) (c875.symm.trans (add_zero _).symm) (c876.symm.trans (add_zero _).symm) (c877.symm.trans (add_zero _).symm) (c878.symm.trans (add_zero _).symm) (c879.symm.trans (add_zero _).symm) c880.symm c881.symm c882.symm c883.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 29) rfl rfl hin2
  have hpad : pad10 [a (.virt 61), a (.virt 62), a (.virt 63), a (.virt 64), a (.virt 65), a (.virt 66), a (.virt 67), a (.virt 68), a (.virt 69), a (.virt 70), a (.virt 71), a (.virt 72), a (.virt 73), a (.virt 74), a (.virt 75), a (.virt 76)] =
      [a (.virt 61), a (.virt 62), a (.virt 63), a (.virt 64), a (.virt 65), a (.virt 66), a (.virt 67), a (.virt 68)] ++ ([a (.virt 69), a (.virt 70), a (.virt 71), a (.virt 72), a (.virt 73), a (.virt 74), a (.virt 75), a (.virt 76)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f148 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 26 11) = bselect (a (.virt 15)) (a (.wire 29 12)) (a (.wire 24 3)) := by
  have c884 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c885 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c886 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c887 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c888 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c889 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_26_1 := arithEq_of_rows h (i := 1) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_1
  simp only [← c884, ← c885, ← c886] at e_26_1
  have e_26_2 := arithEq_of_rows h (i := 2) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_2
  simp only [← c887, ← c888, ← c889] at e_26_2
  have hr := e_26_2
  simp only [e_26_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f149 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 26 19) = bselect (a (.virt 15)) (a (.wire 29 13)) (a (.wire 24 11)) := by
  have c890 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c891 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c892 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c893 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c894 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c895 := (leafCircuit_copies27 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_26_3 := arithEq_of_rows h (i := 3) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_3
  simp only [← c890, ← c891, ← c892] at e_26_3
  have e_26_4 := arithEq_of_rows h (i := 4) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_4
  simp only [← c893, ← c894, ← c895] at e_26_4
  have hr := e_26_4
  simp only [e_26_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f150 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 26 27) = bselect (a (.virt 15)) (a (.wire 29 14)) (a (.wire 24 19)) := by
  have c896 := (leafCircuit_copies28 a h).1
  have c897 := (leafCircuit_copies28 a h).2.1
  have c898 := (leafCircuit_copies28 a h).2.2.1
  have c899 := (leafCircuit_copies28 a h).2.2.2.1
  have c900 := (leafCircuit_copies28 a h).2.2.2.2.1
  have c901 := (leafCircuit_copies28 a h).2.2.2.2.2.1
  have e_26_5 := arithEq_of_rows h (i := 5) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_5
  simp only [← c896, ← c897, ← c898] at e_26_5
  have e_26_6 := arithEq_of_rows h (i := 6) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_6
  simp only [← c899, ← c900, ← c901] at e_26_6
  have hr := e_26_6
  simp only [e_26_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f151 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 26 35) = bselect (a (.virt 15)) (a (.wire 29 15)) (a (.wire 24 27)) := by
  have c902 := (leafCircuit_copies28 a h).2.2.2.2.2.2.1
  have c903 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.1
  have c904 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.1
  have c905 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.1
  have c906 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.1
  have c907 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_26_7 := arithEq_of_rows h (i := 7) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_7
  simp only [← c902, ← c903, ← c904] at e_26_7
  have e_26_8 := arithEq_of_rows h (i := 8) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_8
  simp only [← c905, ← c906, ← c907] at e_26_8
  have hr := e_26_8
  simp only [e_26_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f152 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 26 43) = bselect (a (.virt 291)) (a (.virt 81)) (a (.virt 77)) := by
  have c908 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c909 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c910 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c911 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c912 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c913 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_26_9 := arithEq_of_rows h (i := 9) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_9
  simp only [← c908, ← c909, ← c910] at e_26_9
  have e_26_10 := arithEq_of_rows h (i := 10) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_10
  simp only [← c911, ← c912, ← c913] at e_26_10
  have hr := e_26_10
  simp only [e_26_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f153 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 26 51) = bselect (a (.virt 291)) (a (.virt 89)) (a (.virt 85)) := by
  have c914 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c915 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c916 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c917 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c918 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c919 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_26_11 := arithEq_of_rows h (i := 11) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_11
  simp only [← c914, ← c915, ← c916] at e_26_11
  have e_26_12 := arithEq_of_rows h (i := 12) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_12
  simp only [← c917, ← c918, ← c919] at e_26_12
  have hr := e_26_12
  simp only [e_26_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f154 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 26 59) = bselect (a (.virt 292)) (a (.wire 26 51)) (a (.wire 26 43)) := by
  have c920 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c921 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c922 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c923 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c924 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c925 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_26_13 := arithEq_of_rows h (i := 13) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_13
  simp only [← c920, ← c921, ← c922] at e_26_13
  have e_26_14 := arithEq_of_rows h (i := 14) leafCircuit_row26 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_26_14
  simp only [← c923, ← c924, ← c925] at e_26_14
  have hr := e_26_14
  simp only [e_26_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f155 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 26 59) = a (.wire 26 11) := by
  have c926 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c926

theorem leafCircuit_f156 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 30 7) = bselect (a (.virt 291)) (a (.virt 82)) (a (.virt 78)) := by
  have c927 := (leafCircuit_copies28 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c928 := (leafCircuit_copies29 a h).1
  have c929 := (leafCircuit_copies29 a h).2.1
  have c930 := (leafCircuit_copies29 a h).2.2.1
  have c931 := (leafCircuit_copies29 a h).2.2.2.1
  have c932 := (leafCircuit_copies29 a h).2.2.2.2.1
  have e_30_0 := arithEq_of_rows h (i := 0) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_0
  simp only [← c927, ← c928, ← c929] at e_30_0
  have e_30_1 := arithEq_of_rows h (i := 1) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_1
  simp only [← c930, ← c931, ← c932] at e_30_1
  have hr := e_30_1
  simp only [e_30_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f157 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 30 15) = bselect (a (.virt 291)) (a (.virt 90)) (a (.virt 86)) := by
  have c933 := (leafCircuit_copies29 a h).2.2.2.2.2.1
  have c934 := (leafCircuit_copies29 a h).2.2.2.2.2.2.1
  have c935 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.1
  have c936 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.1
  have c937 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.1
  have c938 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_30_2 := arithEq_of_rows h (i := 2) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_2
  simp only [← c933, ← c934, ← c935] at e_30_2
  have e_30_3 := arithEq_of_rows h (i := 3) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_3
  simp only [← c936, ← c937, ← c938] at e_30_3
  have hr := e_30_3
  simp only [e_30_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f158 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 30 23) = bselect (a (.virt 292)) (a (.wire 30 15)) (a (.wire 30 7)) := by
  have c939 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c940 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c941 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c942 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c943 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c944 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_30_4 := arithEq_of_rows h (i := 4) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_4
  simp only [← c939, ← c940, ← c941] at e_30_4
  have e_30_5 := arithEq_of_rows h (i := 5) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_5
  simp only [← c942, ← c943, ← c944] at e_30_5
  have hr := e_30_5
  simp only [e_30_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f159 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 30 23) = a (.wire 26 19) := by
  have c945 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c945

theorem leafCircuit_f160 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 30 31) = bselect (a (.virt 291)) (a (.virt 83)) (a (.virt 79)) := by
  have c946 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c947 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c948 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c949 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c950 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c951 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_30_6 := arithEq_of_rows h (i := 6) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_6
  simp only [← c946, ← c947, ← c948] at e_30_6
  have e_30_7 := arithEq_of_rows h (i := 7) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_7
  simp only [← c949, ← c950, ← c951] at e_30_7
  have hr := e_30_7
  simp only [e_30_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f161 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 30 39) = bselect (a (.virt 291)) (a (.virt 91)) (a (.virt 87)) := by
  have c952 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c953 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c954 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c955 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c956 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c957 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_30_8 := arithEq_of_rows h (i := 8) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_8
  simp only [← c952, ← c953, ← c954] at e_30_8
  have e_30_9 := arithEq_of_rows h (i := 9) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_9
  simp only [← c955, ← c956, ← c957] at e_30_9
  have hr := e_30_9
  simp only [e_30_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f162 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 30 47) = bselect (a (.virt 292)) (a (.wire 30 39)) (a (.wire 30 31)) := by
  have c958 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c959 := (leafCircuit_copies29 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c960 := (leafCircuit_copies30 a h).1
  have c961 := (leafCircuit_copies30 a h).2.1
  have c962 := (leafCircuit_copies30 a h).2.2.1
  have c963 := (leafCircuit_copies30 a h).2.2.2.1
  have e_30_10 := arithEq_of_rows h (i := 10) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_10
  simp only [← c958, ← c959, ← c960] at e_30_10
  have e_30_11 := arithEq_of_rows h (i := 11) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_11
  simp only [← c961, ← c962, ← c963] at e_30_11
  have hr := e_30_11
  simp only [e_30_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f163 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 30 47) = a (.wire 26 27) := by
  have c964 := (leafCircuit_copies30 a h).2.2.2.2.1
  exact c964

theorem leafCircuit_f164 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 30 55) = bselect (a (.virt 291)) (a (.virt 84)) (a (.virt 80)) := by
  have c965 := (leafCircuit_copies30 a h).2.2.2.2.2.1
  have c966 := (leafCircuit_copies30 a h).2.2.2.2.2.2.1
  have c967 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.1
  have c968 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.1
  have c969 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.1
  have c970 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_30_12 := arithEq_of_rows h (i := 12) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_12
  simp only [← c965, ← c966, ← c967] at e_30_12
  have e_30_13 := arithEq_of_rows h (i := 13) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_13
  simp only [← c968, ← c969, ← c970] at e_30_13
  have hr := e_30_13
  simp only [e_30_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f165 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 31 3) = bselect (a (.virt 291)) (a (.virt 92)) (a (.virt 88)) := by
  have c971 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c972 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c973 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c974 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c975 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c976 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_30_14 := arithEq_of_rows h (i := 14) leafCircuit_row30 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_30_14
  simp only [← c971, ← c972, ← c973] at e_30_14
  have e_31_0 := arithEq_of_rows h (i := 0) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_0
  simp only [← c974, ← c975, ← c976] at e_31_0
  have hr := e_31_0
  simp only [e_30_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f166 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 31 11) = bselect (a (.virt 292)) (a (.wire 31 3)) (a (.wire 30 55)) := by
  have c977 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c978 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c979 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c980 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c981 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c982 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_31_1 := arithEq_of_rows h (i := 1) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_1
  simp only [← c977, ← c978, ← c979] at e_31_1
  have e_31_2 := arithEq_of_rows h (i := 2) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_2
  simp only [← c980, ← c981, ← c982] at e_31_2
  have hr := e_31_2
  simp only [e_31_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f167 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 31 11) = a (.wire 26 35) := by
  have c983 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c983

theorem leafCircuit_f168 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 35 12) = spongeHash perm [a (.virt 77), a (.virt 78), a (.virt 79), a (.virt 80), a (.virt 81), a (.virt 82), a (.virt 83), a (.virt 84), a (.virt 85), a (.virt 86), a (.virt 87), a (.virt 88), a (.virt 89), a (.virt 90), a (.virt 91), a (.virt 92)] 0 ∧ a (.wire 35 13) = spongeHash perm [a (.virt 77), a (.virt 78), a (.virt 79), a (.virt 80), a (.virt 81), a (.virt 82), a (.virt 83), a (.virt 84), a (.virt 85), a (.virt 86), a (.virt 87), a (.virt 88), a (.virt 89), a (.virt 90), a (.virt 91), a (.virt 92)] 1 ∧ a (.wire 35 14) = spongeHash perm [a (.virt 77), a (.virt 78), a (.virt 79), a (.virt 80), a (.virt 81), a (.virt 82), a (.virt 83), a (.virt 84), a (.virt 85), a (.virt 86), a (.virt 87), a (.virt 88), a (.virt 89), a (.virt 90), a (.virt 91), a (.virt 92)] 2 ∧ a (.wire 35 15) = spongeHash perm [a (.virt 77), a (.virt 78), a (.virt 79), a (.virt 80), a (.virt 81), a (.virt 82), a (.virt 83), a (.virt 84), a (.virt 85), a (.virt 86), a (.virt 87), a (.virt 88), a (.virt 89), a (.virt 90), a (.virt 91), a (.virt 92)] 3) := by
  have c984 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c985 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c986 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c987 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c988 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c989 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c990 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c991 := (leafCircuit_copies30 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c992 := (leafCircuit_copies31 a h).1
  have c993 := (leafCircuit_copies31 a h).2.1
  have c994 := (leafCircuit_copies31 a h).2.2.1
  have c995 := (leafCircuit_copies31 a h).2.2.2.1
  have c996 := (leafCircuit_copies31 a h).2.2.2.2.1
  have c997 := (leafCircuit_copies31 a h).2.2.2.2.2.1
  have c998 := (leafCircuit_copies31 a h).2.2.2.2.2.2.1
  have c999 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.1
  have c1000 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.1
  have c1001 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.1
  have c1002 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1003 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1004 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1005 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1006 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1007 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1008 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1009 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1010 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1011 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1012 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1013 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1014 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1015 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1016 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1017 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1018 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1019 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1020 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1021 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1022 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1023 := (leafCircuit_copies31 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1024 := (leafCircuit_copies32 a h).1
  have c1025 := (leafCircuit_copies32 a h).2.1
  have c1026 := (leafCircuit_copies32 a h).2.2.1
  have c1027 := (leafCircuit_copies32 a h).2.2.2.1
  have c1028 := (leafCircuit_copies32 a h).2.2.2.2.1
  have c1029 := (leafCircuit_copies32 a h).2.2.2.2.2.1
  have c1030 := (leafCircuit_copies32 a h).2.2.2.2.2.2.1
  have c1031 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.1
  have c1032 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.1
  have c1033 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.1
  have c1034 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1035 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1036 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1037 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1038 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1039 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1040 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1041 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1042 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1043 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1044 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1045 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1046 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_21_13 := arithEq_of_rows h (i := 13) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_13
  simp only [← c996, ← c997, k3, ← c998] at e_21_13
  have e_21_14 := arithEq_of_rows h (i := 14) leafCircuit_row21 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_21_14
  simp only [← c999, ← c1000, k3, ← c1001] at e_21_14
  have e_33_0 := arithEq_of_rows h (i := 0) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_0
  simp only [← c1002, ← c1003, k3, ← c1004] at e_33_0
  have e_33_1 := arithEq_of_rows h (i := 1) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_1
  simp only [← c1005, ← c1006, k3, ← c1007] at e_33_1
  have e_33_2 := arithEq_of_rows h (i := 2) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_2
  simp only [← c1008, ← c1009, k3, ← c1010] at e_33_2
  have e_33_3 := arithEq_of_rows h (i := 3) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_3
  simp only [← c1011, ← c1012, k3, ← c1013] at e_33_3
  have e_33_4 := arithEq_of_rows h (i := 4) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_4
  simp only [← c1014, ← c1015, k3, ← c1016] at e_33_4
  have e_33_5 := arithEq_of_rows h (i := 5) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_5
  simp only [← c1017, ← c1018, k3, ← c1019] at e_33_5
  have e_33_6 := arithEq_of_rows h (i := 6) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_6
  simp only [← c1032, ← c1033, k3, ← c1034, k3] at e_33_6
  have hin0 : poseidon2In a 32 = addBlock (fun _ => 0) [a (.virt 77), a (.virt 78), a (.virt 79), a (.virt 80), a (.virt 81), a (.virt 82), a (.virt 83), a (.virt 84)] :=
    poseidon2In_first c984.symm c985.symm c986.symm c987.symm c988.symm c989.symm c990.symm c991.symm (c992.symm.trans k0) (c993.symm.trans k0) (c994.symm.trans k0) (c995.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 32) rfl rfl hin0
  have hin1 : poseidon2In a 34 = addBlock (poseidon2Out a 32) [a (.virt 85), a (.virt 86), a (.virt 87), a (.virt 88), a (.virt 89), a (.virt 90), a (.virt 91), a (.virt 92)] :=
    poseidon2In_chain (by linear_combination -c1020 + e_21_13) (by linear_combination -c1021 + e_21_14) (by linear_combination -c1022 + e_33_0) (by linear_combination -c1023 + e_33_1) (by linear_combination -c1024 + e_33_2) (by linear_combination -c1025 + e_33_3) (by linear_combination -c1026 + e_33_4) (by linear_combination -c1027 + e_33_5) c1028.symm c1029.symm c1030.symm c1031.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 34) rfl rfl hin1
  have hin2 : poseidon2In a 35 = addBlock (poseidon2Out a 34) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c1035 + e_33_6) (c1036.symm.trans (add_zero _).symm) (c1037.symm.trans (add_zero _).symm) (c1038.symm.trans (add_zero _).symm) (c1039.symm.trans (add_zero _).symm) (c1040.symm.trans (add_zero _).symm) (c1041.symm.trans (add_zero _).symm) (c1042.symm.trans (add_zero _).symm) c1043.symm c1044.symm c1045.symm c1046.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 35) rfl rfl hin2
  have hpad : pad10 [a (.virt 77), a (.virt 78), a (.virt 79), a (.virt 80), a (.virt 81), a (.virt 82), a (.virt 83), a (.virt 84), a (.virt 85), a (.virt 86), a (.virt 87), a (.virt 88), a (.virt 89), a (.virt 90), a (.virt 91), a (.virt 92)] =
      [a (.virt 77), a (.virt 78), a (.virt 79), a (.virt 80), a (.virt 81), a (.virt 82), a (.virt 83), a (.virt 84)] ++ ([a (.virt 85), a (.virt 86), a (.virt 87), a (.virt 88), a (.virt 89), a (.virt 90), a (.virt 91), a (.virt 92)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f169 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 31 19) = bselect (a (.virt 16)) (a (.wire 35 12)) (a (.wire 26 11)) := by
  have c1047 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1048 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1049 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1050 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1051 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1052 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_31_3 := arithEq_of_rows h (i := 3) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_3
  simp only [← c1047, ← c1048, ← c1049] at e_31_3
  have e_31_4 := arithEq_of_rows h (i := 4) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_4
  simp only [← c1050, ← c1051, ← c1052] at e_31_4
  have hr := e_31_4
  simp only [e_31_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f170 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 31 27) = bselect (a (.virt 16)) (a (.wire 35 13)) (a (.wire 26 19)) := by
  have c1053 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1054 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1055 := (leafCircuit_copies32 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1056 := (leafCircuit_copies33 a h).1
  have c1057 := (leafCircuit_copies33 a h).2.1
  have c1058 := (leafCircuit_copies33 a h).2.2.1
  have e_31_5 := arithEq_of_rows h (i := 5) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_5
  simp only [← c1053, ← c1054, ← c1055] at e_31_5
  have e_31_6 := arithEq_of_rows h (i := 6) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_6
  simp only [← c1056, ← c1057, ← c1058] at e_31_6
  have hr := e_31_6
  simp only [e_31_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f171 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 31 35) = bselect (a (.virt 16)) (a (.wire 35 14)) (a (.wire 26 27)) := by
  have c1059 := (leafCircuit_copies33 a h).2.2.2.1
  have c1060 := (leafCircuit_copies33 a h).2.2.2.2.1
  have c1061 := (leafCircuit_copies33 a h).2.2.2.2.2.1
  have c1062 := (leafCircuit_copies33 a h).2.2.2.2.2.2.1
  have c1063 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.1
  have c1064 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.1
  have e_31_7 := arithEq_of_rows h (i := 7) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_7
  simp only [← c1059, ← c1060, ← c1061] at e_31_7
  have e_31_8 := arithEq_of_rows h (i := 8) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_8
  simp only [← c1062, ← c1063, ← c1064] at e_31_8
  have hr := e_31_8
  simp only [e_31_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f172 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 31 43) = bselect (a (.virt 16)) (a (.wire 35 15)) (a (.wire 26 35)) := by
  have c1065 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.1
  have c1066 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1067 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1068 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1069 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1070 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_31_9 := arithEq_of_rows h (i := 9) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_9
  simp only [← c1065, ← c1066, ← c1067] at e_31_9
  have e_31_10 := arithEq_of_rows h (i := 10) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_10
  simp only [← c1068, ← c1069, ← c1070] at e_31_10
  have hr := e_31_10
  simp only [e_31_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f173 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 31 51) = bselect (a (.virt 293)) (a (.virt 97)) (a (.virt 93)) := by
  have c1071 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1072 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1073 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1074 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1075 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1076 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_31_11 := arithEq_of_rows h (i := 11) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_11
  simp only [← c1071, ← c1072, ← c1073] at e_31_11
  have e_31_12 := arithEq_of_rows h (i := 12) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_12
  simp only [← c1074, ← c1075, ← c1076] at e_31_12
  have hr := e_31_12
  simp only [e_31_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f174 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 31 59) = bselect (a (.virt 293)) (a (.virt 105)) (a (.virt 101)) := by
  have c1077 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1078 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1079 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1080 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1081 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1082 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_31_13 := arithEq_of_rows h (i := 13) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_13
  simp only [← c1077, ← c1078, ← c1079] at e_31_13
  have e_31_14 := arithEq_of_rows h (i := 14) leafCircuit_row31 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_31_14
  simp only [← c1080, ← c1081, ← c1082] at e_31_14
  have hr := e_31_14
  simp only [e_31_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f175 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 36 7) = bselect (a (.virt 294)) (a (.wire 31 59)) (a (.wire 31 51)) := by
  have c1083 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1084 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1085 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1086 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1087 := (leafCircuit_copies33 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1088 := (leafCircuit_copies34 a h).1
  have e_36_0 := arithEq_of_rows h (i := 0) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_0
  simp only [← c1083, ← c1084, ← c1085] at e_36_0
  have e_36_1 := arithEq_of_rows h (i := 1) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_1
  simp only [← c1086, ← c1087, ← c1088] at e_36_1
  have hr := e_36_1
  simp only [e_36_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f176 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 36 7) = a (.wire 31 19) := by
  have c1089 := (leafCircuit_copies34 a h).2.1
  exact c1089

theorem leafCircuit_f177 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 36 15) = bselect (a (.virt 293)) (a (.virt 98)) (a (.virt 94)) := by
  have c1090 := (leafCircuit_copies34 a h).2.2.1
  have c1091 := (leafCircuit_copies34 a h).2.2.2.1
  have c1092 := (leafCircuit_copies34 a h).2.2.2.2.1
  have c1093 := (leafCircuit_copies34 a h).2.2.2.2.2.1
  have c1094 := (leafCircuit_copies34 a h).2.2.2.2.2.2.1
  have c1095 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.1
  have e_36_2 := arithEq_of_rows h (i := 2) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_2
  simp only [← c1090, ← c1091, ← c1092] at e_36_2
  have e_36_3 := arithEq_of_rows h (i := 3) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_3
  simp only [← c1093, ← c1094, ← c1095] at e_36_3
  have hr := e_36_3
  simp only [e_36_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f178 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 36 23) = bselect (a (.virt 293)) (a (.virt 106)) (a (.virt 102)) := by
  have c1096 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.1
  have c1097 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.1
  have c1098 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1099 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1100 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1101 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_36_4 := arithEq_of_rows h (i := 4) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_4
  simp only [← c1096, ← c1097, ← c1098] at e_36_4
  have e_36_5 := arithEq_of_rows h (i := 5) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_5
  simp only [← c1099, ← c1100, ← c1101] at e_36_5
  have hr := e_36_5
  simp only [e_36_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f179 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 36 31) = bselect (a (.virt 294)) (a (.wire 36 23)) (a (.wire 36 15)) := by
  have c1102 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1103 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1104 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1105 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1106 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1107 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_36_6 := arithEq_of_rows h (i := 6) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_6
  simp only [← c1102, ← c1103, ← c1104] at e_36_6
  have e_36_7 := arithEq_of_rows h (i := 7) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_7
  simp only [← c1105, ← c1106, ← c1107] at e_36_7
  have hr := e_36_7
  simp only [e_36_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f180 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 36 31) = a (.wire 31 27) := by
  have c1108 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c1108

theorem leafCircuit_f181 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 36 39) = bselect (a (.virt 293)) (a (.virt 99)) (a (.virt 95)) := by
  have c1109 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1110 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1111 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1112 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1113 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1114 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_36_8 := arithEq_of_rows h (i := 8) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_8
  simp only [← c1109, ← c1110, ← c1111] at e_36_8
  have e_36_9 := arithEq_of_rows h (i := 9) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_9
  simp only [← c1112, ← c1113, ← c1114] at e_36_9
  have hr := e_36_9
  simp only [e_36_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f182 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 36 47) = bselect (a (.virt 293)) (a (.virt 107)) (a (.virt 103)) := by
  have c1115 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1116 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1117 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1118 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1119 := (leafCircuit_copies34 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1120 := (leafCircuit_copies35 a h).1
  have e_36_10 := arithEq_of_rows h (i := 10) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_10
  simp only [← c1115, ← c1116, ← c1117] at e_36_10
  have e_36_11 := arithEq_of_rows h (i := 11) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_11
  simp only [← c1118, ← c1119, ← c1120] at e_36_11
  have hr := e_36_11
  simp only [e_36_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f183 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 36 55) = bselect (a (.virt 294)) (a (.wire 36 47)) (a (.wire 36 39)) := by
  have c1121 := (leafCircuit_copies35 a h).2.1
  have c1122 := (leafCircuit_copies35 a h).2.2.1
  have c1123 := (leafCircuit_copies35 a h).2.2.2.1
  have c1124 := (leafCircuit_copies35 a h).2.2.2.2.1
  have c1125 := (leafCircuit_copies35 a h).2.2.2.2.2.1
  have c1126 := (leafCircuit_copies35 a h).2.2.2.2.2.2.1
  have e_36_12 := arithEq_of_rows h (i := 12) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_12
  simp only [← c1121, ← c1122, ← c1123] at e_36_12
  have e_36_13 := arithEq_of_rows h (i := 13) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_13
  simp only [← c1124, ← c1125, ← c1126] at e_36_13
  have hr := e_36_13
  simp only [e_36_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f184 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 36 55) = a (.wire 31 35) := by
  have c1127 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.1
  exact c1127

theorem leafCircuit_f185 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 37 3) = bselect (a (.virt 293)) (a (.virt 100)) (a (.virt 96)) := by
  have c1128 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.1
  have c1129 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.1
  have c1130 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1131 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1132 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1133 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_36_14 := arithEq_of_rows h (i := 14) leafCircuit_row36 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_36_14
  simp only [← c1128, ← c1129, ← c1130] at e_36_14
  have e_37_0 := arithEq_of_rows h (i := 0) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_0
  simp only [← c1131, ← c1132, ← c1133] at e_37_0
  have hr := e_37_0
  simp only [e_36_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f186 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 37 11) = bselect (a (.virt 293)) (a (.virt 108)) (a (.virt 104)) := by
  have c1134 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1135 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1136 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1137 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1138 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1139 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_37_1 := arithEq_of_rows h (i := 1) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_1
  simp only [← c1134, ← c1135, ← c1136] at e_37_1
  have e_37_2 := arithEq_of_rows h (i := 2) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_2
  simp only [← c1137, ← c1138, ← c1139] at e_37_2
  have hr := e_37_2
  simp only [e_37_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f187 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 37 19) = bselect (a (.virt 294)) (a (.wire 37 11)) (a (.wire 37 3)) := by
  have c1140 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1141 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1142 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1143 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1144 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1145 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_37_3 := arithEq_of_rows h (i := 3) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_3
  simp only [← c1140, ← c1141, ← c1142] at e_37_3
  have e_37_4 := arithEq_of_rows h (i := 4) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_4
  simp only [← c1143, ← c1144, ← c1145] at e_37_4
  have hr := e_37_4
  simp only [e_37_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f188 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 37 19) = a (.wire 31 43) := by
  have c1146 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c1146

theorem leafCircuit_f189 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 41 12) = spongeHash perm [a (.virt 93), a (.virt 94), a (.virt 95), a (.virt 96), a (.virt 97), a (.virt 98), a (.virt 99), a (.virt 100), a (.virt 101), a (.virt 102), a (.virt 103), a (.virt 104), a (.virt 105), a (.virt 106), a (.virt 107), a (.virt 108)] 0 ∧ a (.wire 41 13) = spongeHash perm [a (.virt 93), a (.virt 94), a (.virt 95), a (.virt 96), a (.virt 97), a (.virt 98), a (.virt 99), a (.virt 100), a (.virt 101), a (.virt 102), a (.virt 103), a (.virt 104), a (.virt 105), a (.virt 106), a (.virt 107), a (.virt 108)] 1 ∧ a (.wire 41 14) = spongeHash perm [a (.virt 93), a (.virt 94), a (.virt 95), a (.virt 96), a (.virt 97), a (.virt 98), a (.virt 99), a (.virt 100), a (.virt 101), a (.virt 102), a (.virt 103), a (.virt 104), a (.virt 105), a (.virt 106), a (.virt 107), a (.virt 108)] 2 ∧ a (.wire 41 15) = spongeHash perm [a (.virt 93), a (.virt 94), a (.virt 95), a (.virt 96), a (.virt 97), a (.virt 98), a (.virt 99), a (.virt 100), a (.virt 101), a (.virt 102), a (.virt 103), a (.virt 104), a (.virt 105), a (.virt 106), a (.virt 107), a (.virt 108)] 3) := by
  have c1147 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1148 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1149 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1150 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1151 := (leafCircuit_copies35 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1152 := (leafCircuit_copies36 a h).1
  have c1153 := (leafCircuit_copies36 a h).2.1
  have c1154 := (leafCircuit_copies36 a h).2.2.1
  have c1155 := (leafCircuit_copies36 a h).2.2.2.1
  have c1156 := (leafCircuit_copies36 a h).2.2.2.2.1
  have c1157 := (leafCircuit_copies36 a h).2.2.2.2.2.1
  have c1158 := (leafCircuit_copies36 a h).2.2.2.2.2.2.1
  have c1159 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.1
  have c1160 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.1
  have c1161 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.1
  have c1162 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1163 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1164 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1165 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1166 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1167 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1168 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1169 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1170 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1171 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1172 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1173 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1174 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1175 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1176 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1177 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1178 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1179 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1180 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1181 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1182 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1183 := (leafCircuit_copies36 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1184 := (leafCircuit_copies37 a h).1
  have c1185 := (leafCircuit_copies37 a h).2.1
  have c1186 := (leafCircuit_copies37 a h).2.2.1
  have c1187 := (leafCircuit_copies37 a h).2.2.2.1
  have c1188 := (leafCircuit_copies37 a h).2.2.2.2.1
  have c1189 := (leafCircuit_copies37 a h).2.2.2.2.2.1
  have c1190 := (leafCircuit_copies37 a h).2.2.2.2.2.2.1
  have c1191 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.1
  have c1192 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.1
  have c1193 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.1
  have c1194 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1195 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1196 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1197 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1198 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1199 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1200 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1201 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1202 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1203 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1204 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1205 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1206 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1207 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1208 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1209 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_33_7 := arithEq_of_rows h (i := 7) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_7
  simp only [← c1159, ← c1160, k3, ← c1161] at e_33_7
  have e_33_8 := arithEq_of_rows h (i := 8) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_8
  simp only [← c1162, ← c1163, k3, ← c1164] at e_33_8
  have e_33_9 := arithEq_of_rows h (i := 9) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_9
  simp only [← c1165, ← c1166, k3, ← c1167] at e_33_9
  have e_33_10 := arithEq_of_rows h (i := 10) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_10
  simp only [← c1168, ← c1169, k3, ← c1170] at e_33_10
  have e_33_11 := arithEq_of_rows h (i := 11) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_11
  simp only [← c1171, ← c1172, k3, ← c1173] at e_33_11
  have e_33_12 := arithEq_of_rows h (i := 12) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_12
  simp only [← c1174, ← c1175, k3, ← c1176] at e_33_12
  have e_33_13 := arithEq_of_rows h (i := 13) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_13
  simp only [← c1177, ← c1178, k3, ← c1179] at e_33_13
  have e_33_14 := arithEq_of_rows h (i := 14) leafCircuit_row33 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_33_14
  simp only [← c1180, ← c1181, k3, ← c1182] at e_33_14
  have e_40_0 := arithEq_of_rows h (i := 0) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_0
  simp only [← c1195, ← c1196, k3, ← c1197, k3] at e_40_0
  have hin0 : poseidon2In a 38 = addBlock (fun _ => 0) [a (.virt 93), a (.virt 94), a (.virt 95), a (.virt 96), a (.virt 97), a (.virt 98), a (.virt 99), a (.virt 100)] :=
    poseidon2In_first c1147.symm c1148.symm c1149.symm c1150.symm c1151.symm c1152.symm c1153.symm c1154.symm (c1155.symm.trans k0) (c1156.symm.trans k0) (c1157.symm.trans k0) (c1158.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 38) rfl rfl hin0
  have hin1 : poseidon2In a 39 = addBlock (poseidon2Out a 38) [a (.virt 101), a (.virt 102), a (.virt 103), a (.virt 104), a (.virt 105), a (.virt 106), a (.virt 107), a (.virt 108)] :=
    poseidon2In_chain (by linear_combination -c1183 + e_33_7) (by linear_combination -c1184 + e_33_8) (by linear_combination -c1185 + e_33_9) (by linear_combination -c1186 + e_33_10) (by linear_combination -c1187 + e_33_11) (by linear_combination -c1188 + e_33_12) (by linear_combination -c1189 + e_33_13) (by linear_combination -c1190 + e_33_14) c1191.symm c1192.symm c1193.symm c1194.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 39) rfl rfl hin1
  have hin2 : poseidon2In a 41 = addBlock (poseidon2Out a 39) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c1198 + e_40_0) (c1199.symm.trans (add_zero _).symm) (c1200.symm.trans (add_zero _).symm) (c1201.symm.trans (add_zero _).symm) (c1202.symm.trans (add_zero _).symm) (c1203.symm.trans (add_zero _).symm) (c1204.symm.trans (add_zero _).symm) (c1205.symm.trans (add_zero _).symm) c1206.symm c1207.symm c1208.symm c1209.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 41) rfl rfl hin2
  have hpad : pad10 [a (.virt 93), a (.virt 94), a (.virt 95), a (.virt 96), a (.virt 97), a (.virt 98), a (.virt 99), a (.virt 100), a (.virt 101), a (.virt 102), a (.virt 103), a (.virt 104), a (.virt 105), a (.virt 106), a (.virt 107), a (.virt 108)] =
      [a (.virt 93), a (.virt 94), a (.virt 95), a (.virt 96), a (.virt 97), a (.virt 98), a (.virt 99), a (.virt 100)] ++ ([a (.virt 101), a (.virt 102), a (.virt 103), a (.virt 104), a (.virt 105), a (.virt 106), a (.virt 107), a (.virt 108)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f190 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 37 27) = bselect (a (.virt 17)) (a (.wire 41 12)) (a (.wire 31 19)) := by
  have c1210 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1211 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1212 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1213 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1214 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1215 := (leafCircuit_copies37 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_37_5 := arithEq_of_rows h (i := 5) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_5
  simp only [← c1210, ← c1211, ← c1212] at e_37_5
  have e_37_6 := arithEq_of_rows h (i := 6) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_6
  simp only [← c1213, ← c1214, ← c1215] at e_37_6
  have hr := e_37_6
  simp only [e_37_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f191 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 37 35) = bselect (a (.virt 17)) (a (.wire 41 13)) (a (.wire 31 27)) := by
  have c1216 := (leafCircuit_copies38 a h).1
  have c1217 := (leafCircuit_copies38 a h).2.1
  have c1218 := (leafCircuit_copies38 a h).2.2.1
  have c1219 := (leafCircuit_copies38 a h).2.2.2.1
  have c1220 := (leafCircuit_copies38 a h).2.2.2.2.1
  have c1221 := (leafCircuit_copies38 a h).2.2.2.2.2.1
  have e_37_7 := arithEq_of_rows h (i := 7) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_7
  simp only [← c1216, ← c1217, ← c1218] at e_37_7
  have e_37_8 := arithEq_of_rows h (i := 8) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_8
  simp only [← c1219, ← c1220, ← c1221] at e_37_8
  have hr := e_37_8
  simp only [e_37_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f192 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 37 43) = bselect (a (.virt 17)) (a (.wire 41 14)) (a (.wire 31 35)) := by
  have c1222 := (leafCircuit_copies38 a h).2.2.2.2.2.2.1
  have c1223 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.1
  have c1224 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.1
  have c1225 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.1
  have c1226 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1227 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_37_9 := arithEq_of_rows h (i := 9) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_9
  simp only [← c1222, ← c1223, ← c1224] at e_37_9
  have e_37_10 := arithEq_of_rows h (i := 10) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_10
  simp only [← c1225, ← c1226, ← c1227] at e_37_10
  have hr := e_37_10
  simp only [e_37_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f193 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 37 51) = bselect (a (.virt 17)) (a (.wire 41 15)) (a (.wire 31 43)) := by
  have c1228 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1229 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1230 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1231 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1232 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1233 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_37_11 := arithEq_of_rows h (i := 11) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_11
  simp only [← c1228, ← c1229, ← c1230] at e_37_11
  have e_37_12 := arithEq_of_rows h (i := 12) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_12
  simp only [← c1231, ← c1232, ← c1233] at e_37_12
  have hr := e_37_12
  simp only [e_37_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f194 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 37 59) = bselect (a (.virt 295)) (a (.virt 113)) (a (.virt 109)) := by
  have c1234 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1235 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1236 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1237 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1238 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1239 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_37_13 := arithEq_of_rows h (i := 13) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_13
  simp only [← c1234, ← c1235, ← c1236] at e_37_13
  have e_37_14 := arithEq_of_rows h (i := 14) leafCircuit_row37 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_37_14
  simp only [← c1237, ← c1238, ← c1239] at e_37_14
  have hr := e_37_14
  simp only [e_37_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f195 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 42 7) = bselect (a (.virt 295)) (a (.virt 121)) (a (.virt 117)) := by
  have c1240 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1241 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1242 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1243 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1244 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1245 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_42_0 := arithEq_of_rows h (i := 0) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_0
  simp only [← c1240, ← c1241, ← c1242] at e_42_0
  have e_42_1 := arithEq_of_rows h (i := 1) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_1
  simp only [← c1243, ← c1244, ← c1245] at e_42_1
  have hr := e_42_1
  simp only [e_42_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f196 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 42 15) = bselect (a (.virt 296)) (a (.wire 42 7)) (a (.wire 37 59)) := by
  have c1246 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1247 := (leafCircuit_copies38 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1248 := (leafCircuit_copies39 a h).1
  have c1249 := (leafCircuit_copies39 a h).2.1
  have c1250 := (leafCircuit_copies39 a h).2.2.1
  have c1251 := (leafCircuit_copies39 a h).2.2.2.1
  have e_42_2 := arithEq_of_rows h (i := 2) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_2
  simp only [← c1246, ← c1247, ← c1248] at e_42_2
  have e_42_3 := arithEq_of_rows h (i := 3) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_3
  simp only [← c1249, ← c1250, ← c1251] at e_42_3
  have hr := e_42_3
  simp only [e_42_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f197 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 42 15) = a (.wire 37 27) := by
  have c1252 := (leafCircuit_copies39 a h).2.2.2.2.1
  exact c1252

theorem leafCircuit_f198 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 42 23) = bselect (a (.virt 295)) (a (.virt 114)) (a (.virt 110)) := by
  have c1253 := (leafCircuit_copies39 a h).2.2.2.2.2.1
  have c1254 := (leafCircuit_copies39 a h).2.2.2.2.2.2.1
  have c1255 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.1
  have c1256 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.1
  have c1257 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.1
  have c1258 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_42_4 := arithEq_of_rows h (i := 4) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_4
  simp only [← c1253, ← c1254, ← c1255] at e_42_4
  have e_42_5 := arithEq_of_rows h (i := 5) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_5
  simp only [← c1256, ← c1257, ← c1258] at e_42_5
  have hr := e_42_5
  simp only [e_42_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f199 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 42 31) = bselect (a (.virt 295)) (a (.virt 122)) (a (.virt 118)) := by
  have c1259 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1260 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1261 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1262 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1263 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1264 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_42_6 := arithEq_of_rows h (i := 6) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_6
  simp only [← c1259, ← c1260, ← c1261] at e_42_6
  have e_42_7 := arithEq_of_rows h (i := 7) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_7
  simp only [← c1262, ← c1263, ← c1264] at e_42_7
  have hr := e_42_7
  simp only [e_42_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f200 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 42 39) = bselect (a (.virt 296)) (a (.wire 42 31)) (a (.wire 42 23)) := by
  have c1265 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1266 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1267 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1268 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1269 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1270 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_42_8 := arithEq_of_rows h (i := 8) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_8
  simp only [← c1265, ← c1266, ← c1267] at e_42_8
  have e_42_9 := arithEq_of_rows h (i := 9) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_9
  simp only [← c1268, ← c1269, ← c1270] at e_42_9
  have hr := e_42_9
  simp only [e_42_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f201 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 42 39) = a (.wire 37 35) := by
  have c1271 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c1271

theorem leafCircuit_f202 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 42 47) = bselect (a (.virt 295)) (a (.virt 115)) (a (.virt 111)) := by
  have c1272 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1273 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1274 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1275 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1276 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1277 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_42_10 := arithEq_of_rows h (i := 10) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_10
  simp only [← c1272, ← c1273, ← c1274] at e_42_10
  have e_42_11 := arithEq_of_rows h (i := 11) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_11
  simp only [← c1275, ← c1276, ← c1277] at e_42_11
  have hr := e_42_11
  simp only [e_42_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f203 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 42 55) = bselect (a (.virt 295)) (a (.virt 123)) (a (.virt 119)) := by
  have c1278 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1279 := (leafCircuit_copies39 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1280 := (leafCircuit_copies40 a h).1
  have c1281 := (leafCircuit_copies40 a h).2.1
  have c1282 := (leafCircuit_copies40 a h).2.2.1
  have c1283 := (leafCircuit_copies40 a h).2.2.2.1
  have e_42_12 := arithEq_of_rows h (i := 12) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_12
  simp only [← c1278, ← c1279, ← c1280] at e_42_12
  have e_42_13 := arithEq_of_rows h (i := 13) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_13
  simp only [← c1281, ← c1282, ← c1283] at e_42_13
  have hr := e_42_13
  simp only [e_42_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f204 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 43 3) = bselect (a (.virt 296)) (a (.wire 42 55)) (a (.wire 42 47)) := by
  have c1284 := (leafCircuit_copies40 a h).2.2.2.2.1
  have c1285 := (leafCircuit_copies40 a h).2.2.2.2.2.1
  have c1286 := (leafCircuit_copies40 a h).2.2.2.2.2.2.1
  have c1287 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.1
  have c1288 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.1
  have c1289 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.1
  have e_42_14 := arithEq_of_rows h (i := 14) leafCircuit_row42 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_42_14
  simp only [← c1284, ← c1285, ← c1286] at e_42_14
  have e_43_0 := arithEq_of_rows h (i := 0) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_0
  simp only [← c1287, ← c1288, ← c1289] at e_43_0
  have hr := e_43_0
  simp only [e_42_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f205 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 43 3) = a (.wire 37 43) := by
  have c1290 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c1290

theorem leafCircuit_f206 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 43 11) = bselect (a (.virt 295)) (a (.virt 116)) (a (.virt 112)) := by
  have c1291 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1292 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1293 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1294 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1295 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1296 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_43_1 := arithEq_of_rows h (i := 1) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_1
  simp only [← c1291, ← c1292, ← c1293] at e_43_1
  have e_43_2 := arithEq_of_rows h (i := 2) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_2
  simp only [← c1294, ← c1295, ← c1296] at e_43_2
  have hr := e_43_2
  simp only [e_43_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f207 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 43 19) = bselect (a (.virt 295)) (a (.virt 124)) (a (.virt 120)) := by
  have c1297 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1298 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1299 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1300 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1301 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1302 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_43_3 := arithEq_of_rows h (i := 3) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_3
  simp only [← c1297, ← c1298, ← c1299] at e_43_3
  have e_43_4 := arithEq_of_rows h (i := 4) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_4
  simp only [← c1300, ← c1301, ← c1302] at e_43_4
  have hr := e_43_4
  simp only [e_43_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f208 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 43 27) = bselect (a (.virt 296)) (a (.wire 43 19)) (a (.wire 43 11)) := by
  have c1303 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1304 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1305 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1306 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1307 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1308 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_43_5 := arithEq_of_rows h (i := 5) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_5
  simp only [← c1303, ← c1304, ← c1305] at e_43_5
  have e_43_6 := arithEq_of_rows h (i := 6) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_6
  simp only [← c1306, ← c1307, ← c1308] at e_43_6
  have hr := e_43_6
  simp only [e_43_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f209 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 43 27) = a (.wire 37 51) := by
  have c1309 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c1309

theorem leafCircuit_f210 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 46 12) = spongeHash perm [a (.virt 109), a (.virt 110), a (.virt 111), a (.virt 112), a (.virt 113), a (.virt 114), a (.virt 115), a (.virt 116), a (.virt 117), a (.virt 118), a (.virt 119), a (.virt 120), a (.virt 121), a (.virt 122), a (.virt 123), a (.virt 124)] 0 ∧ a (.wire 46 13) = spongeHash perm [a (.virt 109), a (.virt 110), a (.virt 111), a (.virt 112), a (.virt 113), a (.virt 114), a (.virt 115), a (.virt 116), a (.virt 117), a (.virt 118), a (.virt 119), a (.virt 120), a (.virt 121), a (.virt 122), a (.virt 123), a (.virt 124)] 1 ∧ a (.wire 46 14) = spongeHash perm [a (.virt 109), a (.virt 110), a (.virt 111), a (.virt 112), a (.virt 113), a (.virt 114), a (.virt 115), a (.virt 116), a (.virt 117), a (.virt 118), a (.virt 119), a (.virt 120), a (.virt 121), a (.virt 122), a (.virt 123), a (.virt 124)] 2 ∧ a (.wire 46 15) = spongeHash perm [a (.virt 109), a (.virt 110), a (.virt 111), a (.virt 112), a (.virt 113), a (.virt 114), a (.virt 115), a (.virt 116), a (.virt 117), a (.virt 118), a (.virt 119), a (.virt 120), a (.virt 121), a (.virt 122), a (.virt 123), a (.virt 124)] 3) := by
  have c1310 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1311 := (leafCircuit_copies40 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1312 := (leafCircuit_copies41 a h).1
  have c1313 := (leafCircuit_copies41 a h).2.1
  have c1314 := (leafCircuit_copies41 a h).2.2.1
  have c1315 := (leafCircuit_copies41 a h).2.2.2.1
  have c1316 := (leafCircuit_copies41 a h).2.2.2.2.1
  have c1317 := (leafCircuit_copies41 a h).2.2.2.2.2.1
  have c1318 := (leafCircuit_copies41 a h).2.2.2.2.2.2.1
  have c1319 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.1
  have c1320 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.1
  have c1321 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.1
  have c1322 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1323 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1324 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1325 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1326 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1327 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1328 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1329 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1330 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1331 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1332 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1333 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1334 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1335 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1336 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1337 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1338 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1339 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1340 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1341 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1342 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1343 := (leafCircuit_copies41 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1344 := (leafCircuit_copies42 a h).1
  have c1345 := (leafCircuit_copies42 a h).2.1
  have c1346 := (leafCircuit_copies42 a h).2.2.1
  have c1347 := (leafCircuit_copies42 a h).2.2.2.1
  have c1348 := (leafCircuit_copies42 a h).2.2.2.2.1
  have c1349 := (leafCircuit_copies42 a h).2.2.2.2.2.1
  have c1350 := (leafCircuit_copies42 a h).2.2.2.2.2.2.1
  have c1351 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.1
  have c1352 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.1
  have c1353 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.1
  have c1354 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1355 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1356 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1357 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1358 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1359 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1360 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1361 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1362 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1363 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1364 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1365 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1366 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1367 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1368 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1369 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1370 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1371 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1372 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_40_1 := arithEq_of_rows h (i := 1) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_1
  simp only [← c1322, ← c1323, k3, ← c1324] at e_40_1
  have e_40_2 := arithEq_of_rows h (i := 2) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_2
  simp only [← c1325, ← c1326, k3, ← c1327] at e_40_2
  have e_40_3 := arithEq_of_rows h (i := 3) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_3
  simp only [← c1328, ← c1329, k3, ← c1330] at e_40_3
  have e_40_4 := arithEq_of_rows h (i := 4) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_4
  simp only [← c1331, ← c1332, k3, ← c1333] at e_40_4
  have e_40_5 := arithEq_of_rows h (i := 5) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_5
  simp only [← c1334, ← c1335, k3, ← c1336] at e_40_5
  have e_40_6 := arithEq_of_rows h (i := 6) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_6
  simp only [← c1337, ← c1338, k3, ← c1339] at e_40_6
  have e_40_7 := arithEq_of_rows h (i := 7) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_7
  simp only [← c1340, ← c1341, k3, ← c1342] at e_40_7
  have e_40_8 := arithEq_of_rows h (i := 8) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_8
  simp only [← c1343, ← c1344, k3, ← c1345] at e_40_8
  have e_40_9 := arithEq_of_rows h (i := 9) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_9
  simp only [← c1358, ← c1359, k3, ← c1360, k3] at e_40_9
  have hin0 : poseidon2In a 44 = addBlock (fun _ => 0) [a (.virt 109), a (.virt 110), a (.virt 111), a (.virt 112), a (.virt 113), a (.virt 114), a (.virt 115), a (.virt 116)] :=
    poseidon2In_first c1310.symm c1311.symm c1312.symm c1313.symm c1314.symm c1315.symm c1316.symm c1317.symm (c1318.symm.trans k0) (c1319.symm.trans k0) (c1320.symm.trans k0) (c1321.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 44) rfl rfl hin0
  have hin1 : poseidon2In a 45 = addBlock (poseidon2Out a 44) [a (.virt 117), a (.virt 118), a (.virt 119), a (.virt 120), a (.virt 121), a (.virt 122), a (.virt 123), a (.virt 124)] :=
    poseidon2In_chain (by linear_combination -c1346 + e_40_1) (by linear_combination -c1347 + e_40_2) (by linear_combination -c1348 + e_40_3) (by linear_combination -c1349 + e_40_4) (by linear_combination -c1350 + e_40_5) (by linear_combination -c1351 + e_40_6) (by linear_combination -c1352 + e_40_7) (by linear_combination -c1353 + e_40_8) c1354.symm c1355.symm c1356.symm c1357.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 45) rfl rfl hin1
  have hin2 : poseidon2In a 46 = addBlock (poseidon2Out a 45) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c1361 + e_40_9) (c1362.symm.trans (add_zero _).symm) (c1363.symm.trans (add_zero _).symm) (c1364.symm.trans (add_zero _).symm) (c1365.symm.trans (add_zero _).symm) (c1366.symm.trans (add_zero _).symm) (c1367.symm.trans (add_zero _).symm) (c1368.symm.trans (add_zero _).symm) c1369.symm c1370.symm c1371.symm c1372.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 46) rfl rfl hin2
  have hpad : pad10 [a (.virt 109), a (.virt 110), a (.virt 111), a (.virt 112), a (.virt 113), a (.virt 114), a (.virt 115), a (.virt 116), a (.virt 117), a (.virt 118), a (.virt 119), a (.virt 120), a (.virt 121), a (.virt 122), a (.virt 123), a (.virt 124)] =
      [a (.virt 109), a (.virt 110), a (.virt 111), a (.virt 112), a (.virt 113), a (.virt 114), a (.virt 115), a (.virt 116)] ++ ([a (.virt 117), a (.virt 118), a (.virt 119), a (.virt 120), a (.virt 121), a (.virt 122), a (.virt 123), a (.virt 124)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f211 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 43 35) = bselect (a (.virt 18)) (a (.wire 46 12)) (a (.wire 37 27)) := by
  have c1373 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1374 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1375 := (leafCircuit_copies42 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1376 := (leafCircuit_copies43 a h).1
  have c1377 := (leafCircuit_copies43 a h).2.1
  have c1378 := (leafCircuit_copies43 a h).2.2.1
  have e_43_7 := arithEq_of_rows h (i := 7) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_7
  simp only [← c1373, ← c1374, ← c1375] at e_43_7
  have e_43_8 := arithEq_of_rows h (i := 8) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_8
  simp only [← c1376, ← c1377, ← c1378] at e_43_8
  have hr := e_43_8
  simp only [e_43_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f212 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 43 43) = bselect (a (.virt 18)) (a (.wire 46 13)) (a (.wire 37 35)) := by
  have c1379 := (leafCircuit_copies43 a h).2.2.2.1
  have c1380 := (leafCircuit_copies43 a h).2.2.2.2.1
  have c1381 := (leafCircuit_copies43 a h).2.2.2.2.2.1
  have c1382 := (leafCircuit_copies43 a h).2.2.2.2.2.2.1
  have c1383 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.1
  have c1384 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.1
  have e_43_9 := arithEq_of_rows h (i := 9) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_9
  simp only [← c1379, ← c1380, ← c1381] at e_43_9
  have e_43_10 := arithEq_of_rows h (i := 10) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_10
  simp only [← c1382, ← c1383, ← c1384] at e_43_10
  have hr := e_43_10
  simp only [e_43_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f213 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 43 51) = bselect (a (.virt 18)) (a (.wire 46 14)) (a (.wire 37 43)) := by
  have c1385 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.1
  have c1386 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1387 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1388 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1389 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1390 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_43_11 := arithEq_of_rows h (i := 11) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_11
  simp only [← c1385, ← c1386, ← c1387] at e_43_11
  have e_43_12 := arithEq_of_rows h (i := 12) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_12
  simp only [← c1388, ← c1389, ← c1390] at e_43_12
  have hr := e_43_12
  simp only [e_43_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f214 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 43 59) = bselect (a (.virt 18)) (a (.wire 46 15)) (a (.wire 37 51)) := by
  have c1391 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1392 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1393 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1394 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1395 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1396 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_43_13 := arithEq_of_rows h (i := 13) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_13
  simp only [← c1391, ← c1392, ← c1393] at e_43_13
  have e_43_14 := arithEq_of_rows h (i := 14) leafCircuit_row43 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_43_14
  simp only [← c1394, ← c1395, ← c1396] at e_43_14
  have hr := e_43_14
  simp only [e_43_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f215 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 47 7) = bselect (a (.virt 297)) (a (.virt 129)) (a (.virt 125)) := by
  have c1397 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1398 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1399 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1400 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1401 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1402 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_47_0 := arithEq_of_rows h (i := 0) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_0
  simp only [← c1397, ← c1398, ← c1399] at e_47_0
  have e_47_1 := arithEq_of_rows h (i := 1) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_1
  simp only [← c1400, ← c1401, ← c1402] at e_47_1
  have hr := e_47_1
  simp only [e_47_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f216 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 47 15) = bselect (a (.virt 297)) (a (.virt 137)) (a (.virt 133)) := by
  have c1403 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1404 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1405 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1406 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1407 := (leafCircuit_copies43 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1408 := (leafCircuit_copies44 a h).1
  have e_47_2 := arithEq_of_rows h (i := 2) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_2
  simp only [← c1403, ← c1404, ← c1405] at e_47_2
  have e_47_3 := arithEq_of_rows h (i := 3) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_3
  simp only [← c1406, ← c1407, ← c1408] at e_47_3
  have hr := e_47_3
  simp only [e_47_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f217 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 47 23) = bselect (a (.virt 298)) (a (.wire 47 15)) (a (.wire 47 7)) := by
  have c1409 := (leafCircuit_copies44 a h).2.1
  have c1410 := (leafCircuit_copies44 a h).2.2.1
  have c1411 := (leafCircuit_copies44 a h).2.2.2.1
  have c1412 := (leafCircuit_copies44 a h).2.2.2.2.1
  have c1413 := (leafCircuit_copies44 a h).2.2.2.2.2.1
  have c1414 := (leafCircuit_copies44 a h).2.2.2.2.2.2.1
  have e_47_4 := arithEq_of_rows h (i := 4) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_4
  simp only [← c1409, ← c1410, ← c1411] at e_47_4
  have e_47_5 := arithEq_of_rows h (i := 5) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_5
  simp only [← c1412, ← c1413, ← c1414] at e_47_5
  have hr := e_47_5
  simp only [e_47_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f218 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 47 23) = a (.wire 43 35) := by
  have c1415 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.1
  exact c1415

theorem leafCircuit_f219 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 47 31) = bselect (a (.virt 297)) (a (.virt 130)) (a (.virt 126)) := by
  have c1416 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.1
  have c1417 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.1
  have c1418 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1419 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1420 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1421 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_47_6 := arithEq_of_rows h (i := 6) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_6
  simp only [← c1416, ← c1417, ← c1418] at e_47_6
  have e_47_7 := arithEq_of_rows h (i := 7) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_7
  simp only [← c1419, ← c1420, ← c1421] at e_47_7
  have hr := e_47_7
  simp only [e_47_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f220 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 47 39) = bselect (a (.virt 297)) (a (.virt 138)) (a (.virt 134)) := by
  have c1422 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1423 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1424 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1425 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1426 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1427 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_47_8 := arithEq_of_rows h (i := 8) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_8
  simp only [← c1422, ← c1423, ← c1424] at e_47_8
  have e_47_9 := arithEq_of_rows h (i := 9) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_9
  simp only [← c1425, ← c1426, ← c1427] at e_47_9
  have hr := e_47_9
  simp only [e_47_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f221 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 47 47) = bselect (a (.virt 298)) (a (.wire 47 39)) (a (.wire 47 31)) := by
  have c1428 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1429 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1430 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1431 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1432 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1433 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_47_10 := arithEq_of_rows h (i := 10) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_10
  simp only [← c1428, ← c1429, ← c1430] at e_47_10
  have e_47_11 := arithEq_of_rows h (i := 11) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_11
  simp only [← c1431, ← c1432, ← c1433] at e_47_11
  have hr := e_47_11
  simp only [e_47_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f222 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 47 47) = a (.wire 43 43) := by
  have c1434 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c1434

theorem leafCircuit_f223 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 47 55) = bselect (a (.virt 297)) (a (.virt 131)) (a (.virt 127)) := by
  have c1435 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1436 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1437 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1438 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1439 := (leafCircuit_copies44 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1440 := (leafCircuit_copies45 a h).1
  have e_47_12 := arithEq_of_rows h (i := 12) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_12
  simp only [← c1435, ← c1436, ← c1437] at e_47_12
  have e_47_13 := arithEq_of_rows h (i := 13) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_13
  simp only [← c1438, ← c1439, ← c1440] at e_47_13
  have hr := e_47_13
  simp only [e_47_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f224 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 48 3) = bselect (a (.virt 297)) (a (.virt 139)) (a (.virt 135)) := by
  have c1441 := (leafCircuit_copies45 a h).2.1
  have c1442 := (leafCircuit_copies45 a h).2.2.1
  have c1443 := (leafCircuit_copies45 a h).2.2.2.1
  have c1444 := (leafCircuit_copies45 a h).2.2.2.2.1
  have c1445 := (leafCircuit_copies45 a h).2.2.2.2.2.1
  have c1446 := (leafCircuit_copies45 a h).2.2.2.2.2.2.1
  have e_47_14 := arithEq_of_rows h (i := 14) leafCircuit_row47 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_47_14
  simp only [← c1441, ← c1442, ← c1443] at e_47_14
  have e_48_0 := arithEq_of_rows h (i := 0) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_0
  simp only [← c1444, ← c1445, ← c1446] at e_48_0
  have hr := e_48_0
  simp only [e_47_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f225 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 48 11) = bselect (a (.virt 298)) (a (.wire 48 3)) (a (.wire 47 55)) := by
  have c1447 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.1
  have c1448 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.1
  have c1449 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.1
  have c1450 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1451 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1452 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_48_1 := arithEq_of_rows h (i := 1) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_1
  simp only [← c1447, ← c1448, ← c1449] at e_48_1
  have e_48_2 := arithEq_of_rows h (i := 2) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_2
  simp only [← c1450, ← c1451, ← c1452] at e_48_2
  have hr := e_48_2
  simp only [e_48_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f226 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 48 11) = a (.wire 43 51) := by
  have c1453 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c1453

theorem leafCircuit_f227 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 48 19) = bselect (a (.virt 297)) (a (.virt 132)) (a (.virt 128)) := by
  have c1454 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1455 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1456 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1457 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1458 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1459 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_48_3 := arithEq_of_rows h (i := 3) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_3
  simp only [← c1454, ← c1455, ← c1456] at e_48_3
  have e_48_4 := arithEq_of_rows h (i := 4) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_4
  simp only [← c1457, ← c1458, ← c1459] at e_48_4
  have hr := e_48_4
  simp only [e_48_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f228 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 48 27) = bselect (a (.virt 297)) (a (.virt 140)) (a (.virt 136)) := by
  have c1460 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1461 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1462 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1463 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1464 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1465 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_48_5 := arithEq_of_rows h (i := 5) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_5
  simp only [← c1460, ← c1461, ← c1462] at e_48_5
  have e_48_6 := arithEq_of_rows h (i := 6) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_6
  simp only [← c1463, ← c1464, ← c1465] at e_48_6
  have hr := e_48_6
  simp only [e_48_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f229 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 48 35) = bselect (a (.virt 298)) (a (.wire 48 27)) (a (.wire 48 19)) := by
  have c1466 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1467 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1468 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1469 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1470 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1471 := (leafCircuit_copies45 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_48_7 := arithEq_of_rows h (i := 7) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_7
  simp only [← c1466, ← c1467, ← c1468] at e_48_7
  have e_48_8 := arithEq_of_rows h (i := 8) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_8
  simp only [← c1469, ← c1470, ← c1471] at e_48_8
  have hr := e_48_8
  simp only [e_48_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f230 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 48 35) = a (.wire 43 59) := by
  have c1472 := (leafCircuit_copies46 a h).1
  exact c1472

theorem leafCircuit_f231 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 52 12) = spongeHash perm [a (.virt 125), a (.virt 126), a (.virt 127), a (.virt 128), a (.virt 129), a (.virt 130), a (.virt 131), a (.virt 132), a (.virt 133), a (.virt 134), a (.virt 135), a (.virt 136), a (.virt 137), a (.virt 138), a (.virt 139), a (.virt 140)] 0 ∧ a (.wire 52 13) = spongeHash perm [a (.virt 125), a (.virt 126), a (.virt 127), a (.virt 128), a (.virt 129), a (.virt 130), a (.virt 131), a (.virt 132), a (.virt 133), a (.virt 134), a (.virt 135), a (.virt 136), a (.virt 137), a (.virt 138), a (.virt 139), a (.virt 140)] 1 ∧ a (.wire 52 14) = spongeHash perm [a (.virt 125), a (.virt 126), a (.virt 127), a (.virt 128), a (.virt 129), a (.virt 130), a (.virt 131), a (.virt 132), a (.virt 133), a (.virt 134), a (.virt 135), a (.virt 136), a (.virt 137), a (.virt 138), a (.virt 139), a (.virt 140)] 2 ∧ a (.wire 52 15) = spongeHash perm [a (.virt 125), a (.virt 126), a (.virt 127), a (.virt 128), a (.virt 129), a (.virt 130), a (.virt 131), a (.virt 132), a (.virt 133), a (.virt 134), a (.virt 135), a (.virt 136), a (.virt 137), a (.virt 138), a (.virt 139), a (.virt 140)] 3) := by
  have c1473 := (leafCircuit_copies46 a h).2.1
  have c1474 := (leafCircuit_copies46 a h).2.2.1
  have c1475 := (leafCircuit_copies46 a h).2.2.2.1
  have c1476 := (leafCircuit_copies46 a h).2.2.2.2.1
  have c1477 := (leafCircuit_copies46 a h).2.2.2.2.2.1
  have c1478 := (leafCircuit_copies46 a h).2.2.2.2.2.2.1
  have c1479 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.1
  have c1480 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.1
  have c1481 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.1
  have c1482 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1483 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1484 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1485 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1486 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1487 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1488 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1489 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1490 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1491 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1492 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1493 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1494 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1495 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1496 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1497 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1498 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1499 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1500 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1501 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1502 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1503 := (leafCircuit_copies46 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1504 := (leafCircuit_copies47 a h).1
  have c1505 := (leafCircuit_copies47 a h).2.1
  have c1506 := (leafCircuit_copies47 a h).2.2.1
  have c1507 := (leafCircuit_copies47 a h).2.2.2.1
  have c1508 := (leafCircuit_copies47 a h).2.2.2.2.1
  have c1509 := (leafCircuit_copies47 a h).2.2.2.2.2.1
  have c1510 := (leafCircuit_copies47 a h).2.2.2.2.2.2.1
  have c1511 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.1
  have c1512 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.1
  have c1513 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.1
  have c1514 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1515 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1516 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1517 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1518 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1519 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1520 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1521 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1522 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1523 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1524 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1525 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1526 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1527 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1528 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1529 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1530 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1531 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1532 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1533 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1534 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1535 := (leafCircuit_copies47 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_40_10 := arithEq_of_rows h (i := 10) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_10
  simp only [← c1485, ← c1486, k3, ← c1487] at e_40_10
  have e_40_11 := arithEq_of_rows h (i := 11) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_11
  simp only [← c1488, ← c1489, k3, ← c1490] at e_40_11
  have e_40_12 := arithEq_of_rows h (i := 12) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_12
  simp only [← c1491, ← c1492, k3, ← c1493] at e_40_12
  have e_40_13 := arithEq_of_rows h (i := 13) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_13
  simp only [← c1494, ← c1495, k3, ← c1496] at e_40_13
  have e_40_14 := arithEq_of_rows h (i := 14) leafCircuit_row40 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_40_14
  simp only [← c1497, ← c1498, k3, ← c1499] at e_40_14
  have e_50_0 := arithEq_of_rows h (i := 0) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_0
  simp only [← c1500, ← c1501, k3, ← c1502] at e_50_0
  have e_50_1 := arithEq_of_rows h (i := 1) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_1
  simp only [← c1503, ← c1504, k3, ← c1505] at e_50_1
  have e_50_2 := arithEq_of_rows h (i := 2) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_2
  simp only [← c1506, ← c1507, k3, ← c1508] at e_50_2
  have e_50_3 := arithEq_of_rows h (i := 3) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_3
  simp only [← c1521, ← c1522, k3, ← c1523, k3] at e_50_3
  have hin0 : poseidon2In a 49 = addBlock (fun _ => 0) [a (.virt 125), a (.virt 126), a (.virt 127), a (.virt 128), a (.virt 129), a (.virt 130), a (.virt 131), a (.virt 132)] :=
    poseidon2In_first c1473.symm c1474.symm c1475.symm c1476.symm c1477.symm c1478.symm c1479.symm c1480.symm (c1481.symm.trans k0) (c1482.symm.trans k0) (c1483.symm.trans k0) (c1484.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 49) rfl rfl hin0
  have hin1 : poseidon2In a 51 = addBlock (poseidon2Out a 49) [a (.virt 133), a (.virt 134), a (.virt 135), a (.virt 136), a (.virt 137), a (.virt 138), a (.virt 139), a (.virt 140)] :=
    poseidon2In_chain (by linear_combination -c1509 + e_40_10) (by linear_combination -c1510 + e_40_11) (by linear_combination -c1511 + e_40_12) (by linear_combination -c1512 + e_40_13) (by linear_combination -c1513 + e_40_14) (by linear_combination -c1514 + e_50_0) (by linear_combination -c1515 + e_50_1) (by linear_combination -c1516 + e_50_2) c1517.symm c1518.symm c1519.symm c1520.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 51) rfl rfl hin1
  have hin2 : poseidon2In a 52 = addBlock (poseidon2Out a 51) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c1524 + e_50_3) (c1525.symm.trans (add_zero _).symm) (c1526.symm.trans (add_zero _).symm) (c1527.symm.trans (add_zero _).symm) (c1528.symm.trans (add_zero _).symm) (c1529.symm.trans (add_zero _).symm) (c1530.symm.trans (add_zero _).symm) (c1531.symm.trans (add_zero _).symm) c1532.symm c1533.symm c1534.symm c1535.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 52) rfl rfl hin2
  have hpad : pad10 [a (.virt 125), a (.virt 126), a (.virt 127), a (.virt 128), a (.virt 129), a (.virt 130), a (.virt 131), a (.virt 132), a (.virt 133), a (.virt 134), a (.virt 135), a (.virt 136), a (.virt 137), a (.virt 138), a (.virt 139), a (.virt 140)] =
      [a (.virt 125), a (.virt 126), a (.virt 127), a (.virt 128), a (.virt 129), a (.virt 130), a (.virt 131), a (.virt 132)] ++ ([a (.virt 133), a (.virt 134), a (.virt 135), a (.virt 136), a (.virt 137), a (.virt 138), a (.virt 139), a (.virt 140)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f232 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 48 43) = bselect (a (.virt 19)) (a (.wire 52 12)) (a (.wire 43 35)) := by
  have c1536 := (leafCircuit_copies48 a h).1
  have c1537 := (leafCircuit_copies48 a h).2.1
  have c1538 := (leafCircuit_copies48 a h).2.2.1
  have c1539 := (leafCircuit_copies48 a h).2.2.2.1
  have c1540 := (leafCircuit_copies48 a h).2.2.2.2.1
  have c1541 := (leafCircuit_copies48 a h).2.2.2.2.2.1
  have e_48_9 := arithEq_of_rows h (i := 9) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_9
  simp only [← c1536, ← c1537, ← c1538] at e_48_9
  have e_48_10 := arithEq_of_rows h (i := 10) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_10
  simp only [← c1539, ← c1540, ← c1541] at e_48_10
  have hr := e_48_10
  simp only [e_48_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f233 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 48 51) = bselect (a (.virt 19)) (a (.wire 52 13)) (a (.wire 43 43)) := by
  have c1542 := (leafCircuit_copies48 a h).2.2.2.2.2.2.1
  have c1543 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.1
  have c1544 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.1
  have c1545 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.1
  have c1546 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1547 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_48_11 := arithEq_of_rows h (i := 11) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_11
  simp only [← c1542, ← c1543, ← c1544] at e_48_11
  have e_48_12 := arithEq_of_rows h (i := 12) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_12
  simp only [← c1545, ← c1546, ← c1547] at e_48_12
  have hr := e_48_12
  simp only [e_48_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f234 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 48 59) = bselect (a (.virt 19)) (a (.wire 52 14)) (a (.wire 43 51)) := by
  have c1548 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1549 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1550 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1551 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1552 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1553 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_48_13 := arithEq_of_rows h (i := 13) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_13
  simp only [← c1548, ← c1549, ← c1550] at e_48_13
  have e_48_14 := arithEq_of_rows h (i := 14) leafCircuit_row48 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_48_14
  simp only [← c1551, ← c1552, ← c1553] at e_48_14
  have hr := e_48_14
  simp only [e_48_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f235 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 53 7) = bselect (a (.virt 19)) (a (.wire 52 15)) (a (.wire 43 59)) := by
  have c1554 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1555 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1556 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1557 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1558 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1559 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_53_0 := arithEq_of_rows h (i := 0) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_0
  simp only [← c1554, ← c1555, ← c1556] at e_53_0
  have e_53_1 := arithEq_of_rows h (i := 1) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_1
  simp only [← c1557, ← c1558, ← c1559] at e_53_1
  have hr := e_53_1
  simp only [e_53_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f236 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 53 15) = bselect (a (.virt 299)) (a (.virt 145)) (a (.virt 141)) := by
  have c1560 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1561 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1562 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1563 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1564 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1565 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_53_2 := arithEq_of_rows h (i := 2) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_2
  simp only [← c1560, ← c1561, ← c1562] at e_53_2
  have e_53_3 := arithEq_of_rows h (i := 3) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_3
  simp only [← c1563, ← c1564, ← c1565] at e_53_3
  have hr := e_53_3
  simp only [e_53_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f237 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 53 23) = bselect (a (.virt 299)) (a (.virt 153)) (a (.virt 149)) := by
  have c1566 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1567 := (leafCircuit_copies48 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1568 := (leafCircuit_copies49 a h).1
  have c1569 := (leafCircuit_copies49 a h).2.1
  have c1570 := (leafCircuit_copies49 a h).2.2.1
  have c1571 := (leafCircuit_copies49 a h).2.2.2.1
  have e_53_4 := arithEq_of_rows h (i := 4) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_4
  simp only [← c1566, ← c1567, ← c1568] at e_53_4
  have e_53_5 := arithEq_of_rows h (i := 5) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_5
  simp only [← c1569, ← c1570, ← c1571] at e_53_5
  have hr := e_53_5
  simp only [e_53_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f238 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 53 31) = bselect (a (.virt 300)) (a (.wire 53 23)) (a (.wire 53 15)) := by
  have c1572 := (leafCircuit_copies49 a h).2.2.2.2.1
  have c1573 := (leafCircuit_copies49 a h).2.2.2.2.2.1
  have c1574 := (leafCircuit_copies49 a h).2.2.2.2.2.2.1
  have c1575 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.1
  have c1576 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.1
  have c1577 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.1
  have e_53_6 := arithEq_of_rows h (i := 6) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_6
  simp only [← c1572, ← c1573, ← c1574] at e_53_6
  have e_53_7 := arithEq_of_rows h (i := 7) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_7
  simp only [← c1575, ← c1576, ← c1577] at e_53_7
  have hr := e_53_7
  simp only [e_53_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f239 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 53 31) = a (.wire 48 43) := by
  have c1578 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c1578

theorem leafCircuit_f240 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 53 39) = bselect (a (.virt 299)) (a (.virt 146)) (a (.virt 142)) := by
  have c1579 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1580 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1581 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1582 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1583 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1584 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_53_8 := arithEq_of_rows h (i := 8) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_8
  simp only [← c1579, ← c1580, ← c1581] at e_53_8
  have e_53_9 := arithEq_of_rows h (i := 9) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_9
  simp only [← c1582, ← c1583, ← c1584] at e_53_9
  have hr := e_53_9
  simp only [e_53_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f241 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 53 47) = bselect (a (.virt 299)) (a (.virt 154)) (a (.virt 150)) := by
  have c1585 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1586 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1587 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1588 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1589 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1590 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_53_10 := arithEq_of_rows h (i := 10) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_10
  simp only [← c1585, ← c1586, ← c1587] at e_53_10
  have e_53_11 := arithEq_of_rows h (i := 11) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_11
  simp only [← c1588, ← c1589, ← c1590] at e_53_11
  have hr := e_53_11
  simp only [e_53_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f242 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 53 55) = bselect (a (.virt 300)) (a (.wire 53 47)) (a (.wire 53 39)) := by
  have c1591 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1592 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1593 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1594 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1595 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1596 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_53_12 := arithEq_of_rows h (i := 12) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_12
  simp only [← c1591, ← c1592, ← c1593] at e_53_12
  have e_53_13 := arithEq_of_rows h (i := 13) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_13
  simp only [← c1594, ← c1595, ← c1596] at e_53_13
  have hr := e_53_13
  simp only [e_53_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f243 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 53 55) = a (.wire 48 51) := by
  have c1597 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c1597

theorem leafCircuit_f244 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 54 3) = bselect (a (.virt 299)) (a (.virt 147)) (a (.virt 143)) := by
  have c1598 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1599 := (leafCircuit_copies49 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1600 := (leafCircuit_copies50 a h).1
  have c1601 := (leafCircuit_copies50 a h).2.1
  have c1602 := (leafCircuit_copies50 a h).2.2.1
  have c1603 := (leafCircuit_copies50 a h).2.2.2.1
  have e_53_14 := arithEq_of_rows h (i := 14) leafCircuit_row53 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_53_14
  simp only [← c1598, ← c1599, ← c1600] at e_53_14
  have e_54_0 := arithEq_of_rows h (i := 0) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_0
  simp only [← c1601, ← c1602, ← c1603] at e_54_0
  have hr := e_54_0
  simp only [e_53_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f245 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 54 11) = bselect (a (.virt 299)) (a (.virt 155)) (a (.virt 151)) := by
  have c1604 := (leafCircuit_copies50 a h).2.2.2.2.1
  have c1605 := (leafCircuit_copies50 a h).2.2.2.2.2.1
  have c1606 := (leafCircuit_copies50 a h).2.2.2.2.2.2.1
  have c1607 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.1
  have c1608 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.1
  have c1609 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.1
  have e_54_1 := arithEq_of_rows h (i := 1) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_1
  simp only [← c1604, ← c1605, ← c1606] at e_54_1
  have e_54_2 := arithEq_of_rows h (i := 2) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_2
  simp only [← c1607, ← c1608, ← c1609] at e_54_2
  have hr := e_54_2
  simp only [e_54_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f246 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 54 19) = bselect (a (.virt 300)) (a (.wire 54 11)) (a (.wire 54 3)) := by
  have c1610 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1611 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1612 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1613 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1614 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1615 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_54_3 := arithEq_of_rows h (i := 3) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_3
  simp only [← c1610, ← c1611, ← c1612] at e_54_3
  have e_54_4 := arithEq_of_rows h (i := 4) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_4
  simp only [← c1613, ← c1614, ← c1615] at e_54_4
  have hr := e_54_4
  simp only [e_54_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f247 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 54 19) = a (.wire 48 59) := by
  have c1616 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c1616

theorem leafCircuit_f248 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 54 27) = bselect (a (.virt 299)) (a (.virt 148)) (a (.virt 144)) := by
  have c1617 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1618 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1619 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1620 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1621 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1622 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_54_5 := arithEq_of_rows h (i := 5) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_5
  simp only [← c1617, ← c1618, ← c1619] at e_54_5
  have e_54_6 := arithEq_of_rows h (i := 6) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_6
  simp only [← c1620, ← c1621, ← c1622] at e_54_6
  have hr := e_54_6
  simp only [e_54_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f249 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 54 35) = bselect (a (.virt 299)) (a (.virt 156)) (a (.virt 152)) := by
  have c1623 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1624 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1625 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1626 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1627 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1628 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_54_7 := arithEq_of_rows h (i := 7) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_7
  simp only [← c1623, ← c1624, ← c1625] at e_54_7
  have e_54_8 := arithEq_of_rows h (i := 8) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_8
  simp only [← c1626, ← c1627, ← c1628] at e_54_8
  have hr := e_54_8
  simp only [e_54_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f250 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 54 43) = bselect (a (.virt 300)) (a (.wire 54 35)) (a (.wire 54 27)) := by
  have c1629 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1630 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1631 := (leafCircuit_copies50 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1632 := (leafCircuit_copies51 a h).1
  have c1633 := (leafCircuit_copies51 a h).2.1
  have c1634 := (leafCircuit_copies51 a h).2.2.1
  have e_54_9 := arithEq_of_rows h (i := 9) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_9
  simp only [← c1629, ← c1630, ← c1631] at e_54_9
  have e_54_10 := arithEq_of_rows h (i := 10) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_10
  simp only [← c1632, ← c1633, ← c1634] at e_54_10
  have hr := e_54_10
  simp only [e_54_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f251 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 54 43) = a (.wire 53 7) := by
  have c1635 := (leafCircuit_copies51 a h).2.2.2.1
  exact c1635

theorem leafCircuit_f252 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 57 12) = spongeHash perm [a (.virt 141), a (.virt 142), a (.virt 143), a (.virt 144), a (.virt 145), a (.virt 146), a (.virt 147), a (.virt 148), a (.virt 149), a (.virt 150), a (.virt 151), a (.virt 152), a (.virt 153), a (.virt 154), a (.virt 155), a (.virt 156)] 0 ∧ a (.wire 57 13) = spongeHash perm [a (.virt 141), a (.virt 142), a (.virt 143), a (.virt 144), a (.virt 145), a (.virt 146), a (.virt 147), a (.virt 148), a (.virt 149), a (.virt 150), a (.virt 151), a (.virt 152), a (.virt 153), a (.virt 154), a (.virt 155), a (.virt 156)] 1 ∧ a (.wire 57 14) = spongeHash perm [a (.virt 141), a (.virt 142), a (.virt 143), a (.virt 144), a (.virt 145), a (.virt 146), a (.virt 147), a (.virt 148), a (.virt 149), a (.virt 150), a (.virt 151), a (.virt 152), a (.virt 153), a (.virt 154), a (.virt 155), a (.virt 156)] 2 ∧ a (.wire 57 15) = spongeHash perm [a (.virt 141), a (.virt 142), a (.virt 143), a (.virt 144), a (.virt 145), a (.virt 146), a (.virt 147), a (.virt 148), a (.virt 149), a (.virt 150), a (.virt 151), a (.virt 152), a (.virt 153), a (.virt 154), a (.virt 155), a (.virt 156)] 3) := by
  have c1636 := (leafCircuit_copies51 a h).2.2.2.2.1
  have c1637 := (leafCircuit_copies51 a h).2.2.2.2.2.1
  have c1638 := (leafCircuit_copies51 a h).2.2.2.2.2.2.1
  have c1639 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.1
  have c1640 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.1
  have c1641 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.1
  have c1642 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1643 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1644 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1645 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1646 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1647 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1648 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1649 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1650 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1651 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1652 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1653 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1654 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1655 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1656 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1657 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1658 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1659 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1660 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1661 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1662 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1663 := (leafCircuit_copies51 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1664 := (leafCircuit_copies52 a h).1
  have c1665 := (leafCircuit_copies52 a h).2.1
  have c1666 := (leafCircuit_copies52 a h).2.2.1
  have c1667 := (leafCircuit_copies52 a h).2.2.2.1
  have c1668 := (leafCircuit_copies52 a h).2.2.2.2.1
  have c1669 := (leafCircuit_copies52 a h).2.2.2.2.2.1
  have c1670 := (leafCircuit_copies52 a h).2.2.2.2.2.2.1
  have c1671 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.1
  have c1672 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.1
  have c1673 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.1
  have c1674 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1675 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1676 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1677 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1678 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1679 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1680 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1681 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1682 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1683 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1684 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1685 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1686 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1687 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1688 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1689 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1690 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1691 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1692 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1693 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1694 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1695 := (leafCircuit_copies52 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1696 := (leafCircuit_copies53 a h).1
  have c1697 := (leafCircuit_copies53 a h).2.1
  have c1698 := (leafCircuit_copies53 a h).2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_50_4 := arithEq_of_rows h (i := 4) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_4
  simp only [← c1648, ← c1649, k3, ← c1650] at e_50_4
  have e_50_5 := arithEq_of_rows h (i := 5) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_5
  simp only [← c1651, ← c1652, k3, ← c1653] at e_50_5
  have e_50_6 := arithEq_of_rows h (i := 6) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_6
  simp only [← c1654, ← c1655, k3, ← c1656] at e_50_6
  have e_50_7 := arithEq_of_rows h (i := 7) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_7
  simp only [← c1657, ← c1658, k3, ← c1659] at e_50_7
  have e_50_8 := arithEq_of_rows h (i := 8) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_8
  simp only [← c1660, ← c1661, k3, ← c1662] at e_50_8
  have e_50_9 := arithEq_of_rows h (i := 9) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_9
  simp only [← c1663, ← c1664, k3, ← c1665] at e_50_9
  have e_50_10 := arithEq_of_rows h (i := 10) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_10
  simp only [← c1666, ← c1667, k3, ← c1668] at e_50_10
  have e_50_11 := arithEq_of_rows h (i := 11) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_11
  simp only [← c1669, ← c1670, k3, ← c1671] at e_50_11
  have e_50_12 := arithEq_of_rows h (i := 12) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_12
  simp only [← c1684, ← c1685, k3, ← c1686, k3] at e_50_12
  have hin0 : poseidon2In a 55 = addBlock (fun _ => 0) [a (.virt 141), a (.virt 142), a (.virt 143), a (.virt 144), a (.virt 145), a (.virt 146), a (.virt 147), a (.virt 148)] :=
    poseidon2In_first c1636.symm c1637.symm c1638.symm c1639.symm c1640.symm c1641.symm c1642.symm c1643.symm (c1644.symm.trans k0) (c1645.symm.trans k0) (c1646.symm.trans k0) (c1647.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 55) rfl rfl hin0
  have hin1 : poseidon2In a 56 = addBlock (poseidon2Out a 55) [a (.virt 149), a (.virt 150), a (.virt 151), a (.virt 152), a (.virt 153), a (.virt 154), a (.virt 155), a (.virt 156)] :=
    poseidon2In_chain (by linear_combination -c1672 + e_50_4) (by linear_combination -c1673 + e_50_5) (by linear_combination -c1674 + e_50_6) (by linear_combination -c1675 + e_50_7) (by linear_combination -c1676 + e_50_8) (by linear_combination -c1677 + e_50_9) (by linear_combination -c1678 + e_50_10) (by linear_combination -c1679 + e_50_11) c1680.symm c1681.symm c1682.symm c1683.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 56) rfl rfl hin1
  have hin2 : poseidon2In a 57 = addBlock (poseidon2Out a 56) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c1687 + e_50_12) (c1688.symm.trans (add_zero _).symm) (c1689.symm.trans (add_zero _).symm) (c1690.symm.trans (add_zero _).symm) (c1691.symm.trans (add_zero _).symm) (c1692.symm.trans (add_zero _).symm) (c1693.symm.trans (add_zero _).symm) (c1694.symm.trans (add_zero _).symm) c1695.symm c1696.symm c1697.symm c1698.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 57) rfl rfl hin2
  have hpad : pad10 [a (.virt 141), a (.virt 142), a (.virt 143), a (.virt 144), a (.virt 145), a (.virt 146), a (.virt 147), a (.virt 148), a (.virt 149), a (.virt 150), a (.virt 151), a (.virt 152), a (.virt 153), a (.virt 154), a (.virt 155), a (.virt 156)] =
      [a (.virt 141), a (.virt 142), a (.virt 143), a (.virt 144), a (.virt 145), a (.virt 146), a (.virt 147), a (.virt 148)] ++ ([a (.virt 149), a (.virt 150), a (.virt 151), a (.virt 152), a (.virt 153), a (.virt 154), a (.virt 155), a (.virt 156)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f253 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 54 51) = bselect (a (.virt 20)) (a (.wire 57 12)) (a (.wire 48 43)) := by
  have c1699 := (leafCircuit_copies53 a h).2.2.2.1
  have c1700 := (leafCircuit_copies53 a h).2.2.2.2.1
  have c1701 := (leafCircuit_copies53 a h).2.2.2.2.2.1
  have c1702 := (leafCircuit_copies53 a h).2.2.2.2.2.2.1
  have c1703 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.1
  have c1704 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.1
  have e_54_11 := arithEq_of_rows h (i := 11) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_11
  simp only [← c1699, ← c1700, ← c1701] at e_54_11
  have e_54_12 := arithEq_of_rows h (i := 12) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_12
  simp only [← c1702, ← c1703, ← c1704] at e_54_12
  have hr := e_54_12
  simp only [e_54_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f254 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 54 59) = bselect (a (.virt 20)) (a (.wire 57 13)) (a (.wire 48 51)) := by
  have c1705 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.1
  have c1706 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1707 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1708 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1709 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1710 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_54_13 := arithEq_of_rows h (i := 13) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_13
  simp only [← c1705, ← c1706, ← c1707] at e_54_13
  have e_54_14 := arithEq_of_rows h (i := 14) leafCircuit_row54 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_54_14
  simp only [← c1708, ← c1709, ← c1710] at e_54_14
  have hr := e_54_14
  simp only [e_54_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f255 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 58 7) = bselect (a (.virt 20)) (a (.wire 57 14)) (a (.wire 48 59)) := by
  have c1711 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1712 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1713 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1714 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1715 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1716 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_58_0 := arithEq_of_rows h (i := 0) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_0
  simp only [← c1711, ← c1712, ← c1713] at e_58_0
  have e_58_1 := arithEq_of_rows h (i := 1) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_1
  simp only [← c1714, ← c1715, ← c1716] at e_58_1
  have hr := e_58_1
  simp only [e_58_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f256 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 58 15) = bselect (a (.virt 20)) (a (.wire 57 15)) (a (.wire 53 7)) := by
  have c1717 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1718 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1719 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1720 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1721 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1722 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_58_2 := arithEq_of_rows h (i := 2) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_2
  simp only [← c1717, ← c1718, ← c1719] at e_58_2
  have e_58_3 := arithEq_of_rows h (i := 3) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_3
  simp only [← c1720, ← c1721, ← c1722] at e_58_3
  have hr := e_58_3
  simp only [e_58_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f257 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 58 23) = bselect (a (.virt 301)) (a (.virt 161)) (a (.virt 157)) := by
  have c1723 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1724 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1725 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1726 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1727 := (leafCircuit_copies53 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1728 := (leafCircuit_copies54 a h).1
  have e_58_4 := arithEq_of_rows h (i := 4) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_4
  simp only [← c1723, ← c1724, ← c1725] at e_58_4
  have e_58_5 := arithEq_of_rows h (i := 5) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_5
  simp only [← c1726, ← c1727, ← c1728] at e_58_5
  have hr := e_58_5
  simp only [e_58_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f258 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 58 31) = bselect (a (.virt 301)) (a (.virt 169)) (a (.virt 165)) := by
  have c1729 := (leafCircuit_copies54 a h).2.1
  have c1730 := (leafCircuit_copies54 a h).2.2.1
  have c1731 := (leafCircuit_copies54 a h).2.2.2.1
  have c1732 := (leafCircuit_copies54 a h).2.2.2.2.1
  have c1733 := (leafCircuit_copies54 a h).2.2.2.2.2.1
  have c1734 := (leafCircuit_copies54 a h).2.2.2.2.2.2.1
  have e_58_6 := arithEq_of_rows h (i := 6) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_6
  simp only [← c1729, ← c1730, ← c1731] at e_58_6
  have e_58_7 := arithEq_of_rows h (i := 7) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_7
  simp only [← c1732, ← c1733, ← c1734] at e_58_7
  have hr := e_58_7
  simp only [e_58_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f259 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 58 39) = bselect (a (.virt 302)) (a (.wire 58 31)) (a (.wire 58 23)) := by
  have c1735 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.1
  have c1736 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.1
  have c1737 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.1
  have c1738 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1739 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1740 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_58_8 := arithEq_of_rows h (i := 8) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_8
  simp only [← c1735, ← c1736, ← c1737] at e_58_8
  have e_58_9 := arithEq_of_rows h (i := 9) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_9
  simp only [← c1738, ← c1739, ← c1740] at e_58_9
  have hr := e_58_9
  simp only [e_58_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f260 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 58 39) = a (.wire 54 51) := by
  have c1741 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c1741

theorem leafCircuit_f261 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 58 47) = bselect (a (.virt 301)) (a (.virt 162)) (a (.virt 158)) := by
  have c1742 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1743 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1744 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1745 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1746 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1747 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_58_10 := arithEq_of_rows h (i := 10) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_10
  simp only [← c1742, ← c1743, ← c1744] at e_58_10
  have e_58_11 := arithEq_of_rows h (i := 11) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_11
  simp only [← c1745, ← c1746, ← c1747] at e_58_11
  have hr := e_58_11
  simp only [e_58_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f262 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 58 55) = bselect (a (.virt 301)) (a (.virt 170)) (a (.virt 166)) := by
  have c1748 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1749 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1750 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1751 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1752 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1753 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_58_12 := arithEq_of_rows h (i := 12) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_12
  simp only [← c1748, ← c1749, ← c1750] at e_58_12
  have e_58_13 := arithEq_of_rows h (i := 13) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_13
  simp only [← c1751, ← c1752, ← c1753] at e_58_13
  have hr := e_58_13
  simp only [e_58_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f263 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 59 3) = bselect (a (.virt 302)) (a (.wire 58 55)) (a (.wire 58 47)) := by
  have c1754 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1755 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1756 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1757 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1758 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1759 := (leafCircuit_copies54 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_58_14 := arithEq_of_rows h (i := 14) leafCircuit_row58 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_58_14
  simp only [← c1754, ← c1755, ← c1756] at e_58_14
  have e_59_0 := arithEq_of_rows h (i := 0) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_0
  simp only [← c1757, ← c1758, ← c1759] at e_59_0
  have hr := e_59_0
  simp only [e_58_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f264 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 59 3) = a (.wire 54 59) := by
  have c1760 := (leafCircuit_copies55 a h).1
  exact c1760

theorem leafCircuit_f265 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 59 11) = bselect (a (.virt 301)) (a (.virt 163)) (a (.virt 159)) := by
  have c1761 := (leafCircuit_copies55 a h).2.1
  have c1762 := (leafCircuit_copies55 a h).2.2.1
  have c1763 := (leafCircuit_copies55 a h).2.2.2.1
  have c1764 := (leafCircuit_copies55 a h).2.2.2.2.1
  have c1765 := (leafCircuit_copies55 a h).2.2.2.2.2.1
  have c1766 := (leafCircuit_copies55 a h).2.2.2.2.2.2.1
  have e_59_1 := arithEq_of_rows h (i := 1) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_1
  simp only [← c1761, ← c1762, ← c1763] at e_59_1
  have e_59_2 := arithEq_of_rows h (i := 2) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_2
  simp only [← c1764, ← c1765, ← c1766] at e_59_2
  have hr := e_59_2
  simp only [e_59_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f266 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 59 19) = bselect (a (.virt 301)) (a (.virt 171)) (a (.virt 167)) := by
  have c1767 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.1
  have c1768 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.1
  have c1769 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.1
  have c1770 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1771 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1772 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_59_3 := arithEq_of_rows h (i := 3) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_3
  simp only [← c1767, ← c1768, ← c1769] at e_59_3
  have e_59_4 := arithEq_of_rows h (i := 4) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_4
  simp only [← c1770, ← c1771, ← c1772] at e_59_4
  have hr := e_59_4
  simp only [e_59_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f267 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 59 27) = bselect (a (.virt 302)) (a (.wire 59 19)) (a (.wire 59 11)) := by
  have c1773 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1774 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1775 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1776 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1777 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1778 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_59_5 := arithEq_of_rows h (i := 5) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_5
  simp only [← c1773, ← c1774, ← c1775] at e_59_5
  have e_59_6 := arithEq_of_rows h (i := 6) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_6
  simp only [← c1776, ← c1777, ← c1778] at e_59_6
  have hr := e_59_6
  simp only [e_59_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f268 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 59 27) = a (.wire 58 7) := by
  have c1779 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c1779

theorem leafCircuit_f269 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 59 35) = bselect (a (.virt 301)) (a (.virt 164)) (a (.virt 160)) := by
  have c1780 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1781 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1782 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1783 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1784 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1785 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_59_7 := arithEq_of_rows h (i := 7) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_7
  simp only [← c1780, ← c1781, ← c1782] at e_59_7
  have e_59_8 := arithEq_of_rows h (i := 8) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_8
  simp only [← c1783, ← c1784, ← c1785] at e_59_8
  have hr := e_59_8
  simp only [e_59_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f270 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 59 43) = bselect (a (.virt 301)) (a (.virt 172)) (a (.virt 168)) := by
  have c1786 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1787 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1788 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1789 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1790 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1791 := (leafCircuit_copies55 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_59_9 := arithEq_of_rows h (i := 9) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_9
  simp only [← c1786, ← c1787, ← c1788] at e_59_9
  have e_59_10 := arithEq_of_rows h (i := 10) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_10
  simp only [← c1789, ← c1790, ← c1791] at e_59_10
  have hr := e_59_10
  simp only [e_59_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f271 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 59 51) = bselect (a (.virt 302)) (a (.wire 59 43)) (a (.wire 59 35)) := by
  have c1792 := (leafCircuit_copies56 a h).1
  have c1793 := (leafCircuit_copies56 a h).2.1
  have c1794 := (leafCircuit_copies56 a h).2.2.1
  have c1795 := (leafCircuit_copies56 a h).2.2.2.1
  have c1796 := (leafCircuit_copies56 a h).2.2.2.2.1
  have c1797 := (leafCircuit_copies56 a h).2.2.2.2.2.1
  have e_59_11 := arithEq_of_rows h (i := 11) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_11
  simp only [← c1792, ← c1793, ← c1794] at e_59_11
  have e_59_12 := arithEq_of_rows h (i := 12) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_12
  simp only [← c1795, ← c1796, ← c1797] at e_59_12
  have hr := e_59_12
  simp only [e_59_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f272 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 59 51) = a (.wire 58 15) := by
  have c1798 := (leafCircuit_copies56 a h).2.2.2.2.2.2.1
  exact c1798

theorem leafCircuit_f273 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 63 12) = spongeHash perm [a (.virt 157), a (.virt 158), a (.virt 159), a (.virt 160), a (.virt 161), a (.virt 162), a (.virt 163), a (.virt 164), a (.virt 165), a (.virt 166), a (.virt 167), a (.virt 168), a (.virt 169), a (.virt 170), a (.virt 171), a (.virt 172)] 0 ∧ a (.wire 63 13) = spongeHash perm [a (.virt 157), a (.virt 158), a (.virt 159), a (.virt 160), a (.virt 161), a (.virt 162), a (.virt 163), a (.virt 164), a (.virt 165), a (.virt 166), a (.virt 167), a (.virt 168), a (.virt 169), a (.virt 170), a (.virt 171), a (.virt 172)] 1 ∧ a (.wire 63 14) = spongeHash perm [a (.virt 157), a (.virt 158), a (.virt 159), a (.virt 160), a (.virt 161), a (.virt 162), a (.virt 163), a (.virt 164), a (.virt 165), a (.virt 166), a (.virt 167), a (.virt 168), a (.virt 169), a (.virt 170), a (.virt 171), a (.virt 172)] 2 ∧ a (.wire 63 15) = spongeHash perm [a (.virt 157), a (.virt 158), a (.virt 159), a (.virt 160), a (.virt 161), a (.virt 162), a (.virt 163), a (.virt 164), a (.virt 165), a (.virt 166), a (.virt 167), a (.virt 168), a (.virt 169), a (.virt 170), a (.virt 171), a (.virt 172)] 3) := by
  have c1799 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.1
  have c1800 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.1
  have c1801 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.1
  have c1802 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1803 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1804 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1805 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1806 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1807 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1808 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1809 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1810 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1811 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1812 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1813 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1814 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1815 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1816 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1817 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1818 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1819 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1820 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1821 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1822 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1823 := (leafCircuit_copies56 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1824 := (leafCircuit_copies57 a h).1
  have c1825 := (leafCircuit_copies57 a h).2.1
  have c1826 := (leafCircuit_copies57 a h).2.2.1
  have c1827 := (leafCircuit_copies57 a h).2.2.2.1
  have c1828 := (leafCircuit_copies57 a h).2.2.2.2.1
  have c1829 := (leafCircuit_copies57 a h).2.2.2.2.2.1
  have c1830 := (leafCircuit_copies57 a h).2.2.2.2.2.2.1
  have c1831 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.1
  have c1832 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.1
  have c1833 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.1
  have c1834 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1835 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1836 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1837 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1838 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1839 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1840 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1841 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1842 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1843 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1844 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1845 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1846 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1847 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1848 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1849 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1850 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1851 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1852 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1853 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1854 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1855 := (leafCircuit_copies57 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1856 := (leafCircuit_copies58 a h).1
  have c1857 := (leafCircuit_copies58 a h).2.1
  have c1858 := (leafCircuit_copies58 a h).2.2.1
  have c1859 := (leafCircuit_copies58 a h).2.2.2.1
  have c1860 := (leafCircuit_copies58 a h).2.2.2.2.1
  have c1861 := (leafCircuit_copies58 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_50_13 := arithEq_of_rows h (i := 13) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_13
  simp only [← c1811, ← c1812, k3, ← c1813] at e_50_13
  have e_50_14 := arithEq_of_rows h (i := 14) leafCircuit_row50 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_50_14
  simp only [← c1814, ← c1815, k3, ← c1816] at e_50_14
  have e_61_0 := arithEq_of_rows h (i := 0) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_0
  simp only [← c1817, ← c1818, k3, ← c1819] at e_61_0
  have e_61_1 := arithEq_of_rows h (i := 1) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_1
  simp only [← c1820, ← c1821, k3, ← c1822] at e_61_1
  have e_61_2 := arithEq_of_rows h (i := 2) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_2
  simp only [← c1823, ← c1824, k3, ← c1825] at e_61_2
  have e_61_3 := arithEq_of_rows h (i := 3) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_3
  simp only [← c1826, ← c1827, k3, ← c1828] at e_61_3
  have e_61_4 := arithEq_of_rows h (i := 4) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_4
  simp only [← c1829, ← c1830, k3, ← c1831] at e_61_4
  have e_61_5 := arithEq_of_rows h (i := 5) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_5
  simp only [← c1832, ← c1833, k3, ← c1834] at e_61_5
  have e_61_6 := arithEq_of_rows h (i := 6) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_6
  simp only [← c1847, ← c1848, k3, ← c1849, k3] at e_61_6
  have hin0 : poseidon2In a 60 = addBlock (fun _ => 0) [a (.virt 157), a (.virt 158), a (.virt 159), a (.virt 160), a (.virt 161), a (.virt 162), a (.virt 163), a (.virt 164)] :=
    poseidon2In_first c1799.symm c1800.symm c1801.symm c1802.symm c1803.symm c1804.symm c1805.symm c1806.symm (c1807.symm.trans k0) (c1808.symm.trans k0) (c1809.symm.trans k0) (c1810.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 60) rfl rfl hin0
  have hin1 : poseidon2In a 62 = addBlock (poseidon2Out a 60) [a (.virt 165), a (.virt 166), a (.virt 167), a (.virt 168), a (.virt 169), a (.virt 170), a (.virt 171), a (.virt 172)] :=
    poseidon2In_chain (by linear_combination -c1835 + e_50_13) (by linear_combination -c1836 + e_50_14) (by linear_combination -c1837 + e_61_0) (by linear_combination -c1838 + e_61_1) (by linear_combination -c1839 + e_61_2) (by linear_combination -c1840 + e_61_3) (by linear_combination -c1841 + e_61_4) (by linear_combination -c1842 + e_61_5) c1843.symm c1844.symm c1845.symm c1846.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 62) rfl rfl hin1
  have hin2 : poseidon2In a 63 = addBlock (poseidon2Out a 62) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c1850 + e_61_6) (c1851.symm.trans (add_zero _).symm) (c1852.symm.trans (add_zero _).symm) (c1853.symm.trans (add_zero _).symm) (c1854.symm.trans (add_zero _).symm) (c1855.symm.trans (add_zero _).symm) (c1856.symm.trans (add_zero _).symm) (c1857.symm.trans (add_zero _).symm) c1858.symm c1859.symm c1860.symm c1861.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 63) rfl rfl hin2
  have hpad : pad10 [a (.virt 157), a (.virt 158), a (.virt 159), a (.virt 160), a (.virt 161), a (.virt 162), a (.virt 163), a (.virt 164), a (.virt 165), a (.virt 166), a (.virt 167), a (.virt 168), a (.virt 169), a (.virt 170), a (.virt 171), a (.virt 172)] =
      [a (.virt 157), a (.virt 158), a (.virt 159), a (.virt 160), a (.virt 161), a (.virt 162), a (.virt 163), a (.virt 164)] ++ ([a (.virt 165), a (.virt 166), a (.virt 167), a (.virt 168), a (.virt 169), a (.virt 170), a (.virt 171), a (.virt 172)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f274 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 59 59) = bselect (a (.virt 21)) (a (.wire 63 12)) (a (.wire 54 51)) := by
  have c1862 := (leafCircuit_copies58 a h).2.2.2.2.2.2.1
  have c1863 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.1
  have c1864 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.1
  have c1865 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.1
  have c1866 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1867 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_59_13 := arithEq_of_rows h (i := 13) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_13
  simp only [← c1862, ← c1863, ← c1864] at e_59_13
  have e_59_14 := arithEq_of_rows h (i := 14) leafCircuit_row59 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_59_14
  simp only [← c1865, ← c1866, ← c1867] at e_59_14
  have hr := e_59_14
  simp only [e_59_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f275 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 64 7) = bselect (a (.virt 21)) (a (.wire 63 13)) (a (.wire 54 59)) := by
  have c1868 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1869 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1870 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1871 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1872 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1873 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_64_0 := arithEq_of_rows h (i := 0) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_0
  simp only [← c1868, ← c1869, ← c1870] at e_64_0
  have e_64_1 := arithEq_of_rows h (i := 1) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_1
  simp only [← c1871, ← c1872, ← c1873] at e_64_1
  have hr := e_64_1
  simp only [e_64_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f276 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 64 15) = bselect (a (.virt 21)) (a (.wire 63 14)) (a (.wire 58 7)) := by
  have c1874 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1875 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1876 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1877 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1878 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1879 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_64_2 := arithEq_of_rows h (i := 2) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_2
  simp only [← c1874, ← c1875, ← c1876] at e_64_2
  have e_64_3 := arithEq_of_rows h (i := 3) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_3
  simp only [← c1877, ← c1878, ← c1879] at e_64_3
  have hr := e_64_3
  simp only [e_64_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f277 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 64 23) = bselect (a (.virt 21)) (a (.wire 63 15)) (a (.wire 58 15)) := by
  have c1880 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1881 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1882 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1883 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1884 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1885 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_64_4 := arithEq_of_rows h (i := 4) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_4
  simp only [← c1880, ← c1881, ← c1882] at e_64_4
  have e_64_5 := arithEq_of_rows h (i := 5) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_5
  simp only [← c1883, ← c1884, ← c1885] at e_64_5
  have hr := e_64_5
  simp only [e_64_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f278 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 64 31) = bselect (a (.virt 303)) (a (.virt 177)) (a (.virt 173)) := by
  have c1886 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1887 := (leafCircuit_copies58 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1888 := (leafCircuit_copies59 a h).1
  have c1889 := (leafCircuit_copies59 a h).2.1
  have c1890 := (leafCircuit_copies59 a h).2.2.1
  have c1891 := (leafCircuit_copies59 a h).2.2.2.1
  have e_64_6 := arithEq_of_rows h (i := 6) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_6
  simp only [← c1886, ← c1887, ← c1888] at e_64_6
  have e_64_7 := arithEq_of_rows h (i := 7) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_7
  simp only [← c1889, ← c1890, ← c1891] at e_64_7
  have hr := e_64_7
  simp only [e_64_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f279 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 64 39) = bselect (a (.virt 303)) (a (.virt 185)) (a (.virt 181)) := by
  have c1892 := (leafCircuit_copies59 a h).2.2.2.2.1
  have c1893 := (leafCircuit_copies59 a h).2.2.2.2.2.1
  have c1894 := (leafCircuit_copies59 a h).2.2.2.2.2.2.1
  have c1895 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.1
  have c1896 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.1
  have c1897 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.1
  have e_64_8 := arithEq_of_rows h (i := 8) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_8
  simp only [← c1892, ← c1893, ← c1894] at e_64_8
  have e_64_9 := arithEq_of_rows h (i := 9) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_9
  simp only [← c1895, ← c1896, ← c1897] at e_64_9
  have hr := e_64_9
  simp only [e_64_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f280 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 64 47) = bselect (a (.virt 304)) (a (.wire 64 39)) (a (.wire 64 31)) := by
  have c1898 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1899 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1900 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1901 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1902 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1903 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_64_10 := arithEq_of_rows h (i := 10) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_10
  simp only [← c1898, ← c1899, ← c1900] at e_64_10
  have e_64_11 := arithEq_of_rows h (i := 11) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_11
  simp only [← c1901, ← c1902, ← c1903] at e_64_11
  have hr := e_64_11
  simp only [e_64_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f281 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 64 47) = a (.wire 59 59) := by
  have c1904 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c1904

theorem leafCircuit_f282 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 64 55) = bselect (a (.virt 303)) (a (.virt 178)) (a (.virt 174)) := by
  have c1905 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1906 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1907 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1908 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1909 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1910 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_64_12 := arithEq_of_rows h (i := 12) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_12
  simp only [← c1905, ← c1906, ← c1907] at e_64_12
  have e_64_13 := arithEq_of_rows h (i := 13) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_13
  simp only [← c1908, ← c1909, ← c1910] at e_64_13
  have hr := e_64_13
  simp only [e_64_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f283 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 65 3) = bselect (a (.virt 303)) (a (.virt 186)) (a (.virt 182)) := by
  have c1911 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1912 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1913 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1914 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1915 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1916 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_64_14 := arithEq_of_rows h (i := 14) leafCircuit_row64 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_64_14
  simp only [← c1911, ← c1912, ← c1913] at e_64_14
  have e_65_0 := arithEq_of_rows h (i := 0) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_0
  simp only [← c1914, ← c1915, ← c1916] at e_65_0
  have hr := e_65_0
  simp only [e_64_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f284 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 65 11) = bselect (a (.virt 304)) (a (.wire 65 3)) (a (.wire 64 55)) := by
  have c1917 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1918 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1919 := (leafCircuit_copies59 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1920 := (leafCircuit_copies60 a h).1
  have c1921 := (leafCircuit_copies60 a h).2.1
  have c1922 := (leafCircuit_copies60 a h).2.2.1
  have e_65_1 := arithEq_of_rows h (i := 1) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_1
  simp only [← c1917, ← c1918, ← c1919] at e_65_1
  have e_65_2 := arithEq_of_rows h (i := 2) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_2
  simp only [← c1920, ← c1921, ← c1922] at e_65_2
  have hr := e_65_2
  simp only [e_65_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f285 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 65 11) = a (.wire 64 7) := by
  have c1923 := (leafCircuit_copies60 a h).2.2.2.1
  exact c1923

theorem leafCircuit_f286 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 65 19) = bselect (a (.virt 303)) (a (.virt 179)) (a (.virt 175)) := by
  have c1924 := (leafCircuit_copies60 a h).2.2.2.2.1
  have c1925 := (leafCircuit_copies60 a h).2.2.2.2.2.1
  have c1926 := (leafCircuit_copies60 a h).2.2.2.2.2.2.1
  have c1927 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.1
  have c1928 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.1
  have c1929 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.1
  have e_65_3 := arithEq_of_rows h (i := 3) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_3
  simp only [← c1924, ← c1925, ← c1926] at e_65_3
  have e_65_4 := arithEq_of_rows h (i := 4) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_4
  simp only [← c1927, ← c1928, ← c1929] at e_65_4
  have hr := e_65_4
  simp only [e_65_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f287 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 65 27) = bselect (a (.virt 303)) (a (.virt 187)) (a (.virt 183)) := by
  have c1930 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1931 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1932 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1933 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1934 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1935 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_65_5 := arithEq_of_rows h (i := 5) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_5
  simp only [← c1930, ← c1931, ← c1932] at e_65_5
  have e_65_6 := arithEq_of_rows h (i := 6) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_6
  simp only [← c1933, ← c1934, ← c1935] at e_65_6
  have hr := e_65_6
  simp only [e_65_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f288 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 65 35) = bselect (a (.virt 304)) (a (.wire 65 27)) (a (.wire 65 19)) := by
  have c1936 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1937 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1938 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1939 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1940 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1941 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_65_7 := arithEq_of_rows h (i := 7) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_7
  simp only [← c1936, ← c1937, ← c1938] at e_65_7
  have e_65_8 := arithEq_of_rows h (i := 8) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_8
  simp only [← c1939, ← c1940, ← c1941] at e_65_8
  have hr := e_65_8
  simp only [e_65_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f289 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 65 35) = a (.wire 64 15) := by
  have c1942 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c1942

theorem leafCircuit_f290 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 65 43) = bselect (a (.virt 303)) (a (.virt 180)) (a (.virt 176)) := by
  have c1943 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1944 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1945 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1946 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1947 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1948 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_65_9 := arithEq_of_rows h (i := 9) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_9
  simp only [← c1943, ← c1944, ← c1945] at e_65_9
  have e_65_10 := arithEq_of_rows h (i := 10) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_10
  simp only [← c1946, ← c1947, ← c1948] at e_65_10
  have hr := e_65_10
  simp only [e_65_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f291 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 65 51) = bselect (a (.virt 303)) (a (.virt 188)) (a (.virt 184)) := by
  have c1949 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1950 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1951 := (leafCircuit_copies60 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1952 := (leafCircuit_copies61 a h).1
  have c1953 := (leafCircuit_copies61 a h).2.1
  have c1954 := (leafCircuit_copies61 a h).2.2.1
  have e_65_11 := arithEq_of_rows h (i := 11) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_11
  simp only [← c1949, ← c1950, ← c1951] at e_65_11
  have e_65_12 := arithEq_of_rows h (i := 12) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_12
  simp only [← c1952, ← c1953, ← c1954] at e_65_12
  have hr := e_65_12
  simp only [e_65_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f292 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 65 59) = bselect (a (.virt 304)) (a (.wire 65 51)) (a (.wire 65 43)) := by
  have c1955 := (leafCircuit_copies61 a h).2.2.2.1
  have c1956 := (leafCircuit_copies61 a h).2.2.2.2.1
  have c1957 := (leafCircuit_copies61 a h).2.2.2.2.2.1
  have c1958 := (leafCircuit_copies61 a h).2.2.2.2.2.2.1
  have c1959 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.1
  have c1960 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.1
  have e_65_13 := arithEq_of_rows h (i := 13) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_13
  simp only [← c1955, ← c1956, ← c1957] at e_65_13
  have e_65_14 := arithEq_of_rows h (i := 14) leafCircuit_row65 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_65_14
  simp only [← c1958, ← c1959, ← c1960] at e_65_14
  have hr := e_65_14
  simp only [e_65_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f293 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 65 59) = a (.wire 64 23) := by
  have c1961 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.1
  exact c1961

theorem leafCircuit_f294 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 69 12) = spongeHash perm [a (.virt 173), a (.virt 174), a (.virt 175), a (.virt 176), a (.virt 177), a (.virt 178), a (.virt 179), a (.virt 180), a (.virt 181), a (.virt 182), a (.virt 183), a (.virt 184), a (.virt 185), a (.virt 186), a (.virt 187), a (.virt 188)] 0 ∧ a (.wire 69 13) = spongeHash perm [a (.virt 173), a (.virt 174), a (.virt 175), a (.virt 176), a (.virt 177), a (.virt 178), a (.virt 179), a (.virt 180), a (.virt 181), a (.virt 182), a (.virt 183), a (.virt 184), a (.virt 185), a (.virt 186), a (.virt 187), a (.virt 188)] 1 ∧ a (.wire 69 14) = spongeHash perm [a (.virt 173), a (.virt 174), a (.virt 175), a (.virt 176), a (.virt 177), a (.virt 178), a (.virt 179), a (.virt 180), a (.virt 181), a (.virt 182), a (.virt 183), a (.virt 184), a (.virt 185), a (.virt 186), a (.virt 187), a (.virt 188)] 2 ∧ a (.wire 69 15) = spongeHash perm [a (.virt 173), a (.virt 174), a (.virt 175), a (.virt 176), a (.virt 177), a (.virt 178), a (.virt 179), a (.virt 180), a (.virt 181), a (.virt 182), a (.virt 183), a (.virt 184), a (.virt 185), a (.virt 186), a (.virt 187), a (.virt 188)] 3) := by
  have c1962 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1963 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1964 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1965 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1966 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1967 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1968 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1969 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1970 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1971 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1972 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1973 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1974 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1975 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1976 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1977 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1978 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1979 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1980 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1981 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1982 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1983 := (leafCircuit_copies61 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c1984 := (leafCircuit_copies62 a h).1
  have c1985 := (leafCircuit_copies62 a h).2.1
  have c1986 := (leafCircuit_copies62 a h).2.2.1
  have c1987 := (leafCircuit_copies62 a h).2.2.2.1
  have c1988 := (leafCircuit_copies62 a h).2.2.2.2.1
  have c1989 := (leafCircuit_copies62 a h).2.2.2.2.2.1
  have c1990 := (leafCircuit_copies62 a h).2.2.2.2.2.2.1
  have c1991 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.1
  have c1992 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.1
  have c1993 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.1
  have c1994 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.1
  have c1995 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c1996 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1997 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1998 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c1999 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2000 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2001 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2002 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2003 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2004 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2005 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2006 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2007 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2008 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2009 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2010 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2011 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2012 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2013 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2014 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2015 := (leafCircuit_copies62 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2016 := (leafCircuit_copies63 a h).1
  have c2017 := (leafCircuit_copies63 a h).2.1
  have c2018 := (leafCircuit_copies63 a h).2.2.1
  have c2019 := (leafCircuit_copies63 a h).2.2.2.1
  have c2020 := (leafCircuit_copies63 a h).2.2.2.2.1
  have c2021 := (leafCircuit_copies63 a h).2.2.2.2.2.1
  have c2022 := (leafCircuit_copies63 a h).2.2.2.2.2.2.1
  have c2023 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.1
  have c2024 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_61_7 := arithEq_of_rows h (i := 7) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_7
  simp only [← c1974, ← c1975, k3, ← c1976] at e_61_7
  have e_61_8 := arithEq_of_rows h (i := 8) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_8
  simp only [← c1977, ← c1978, k3, ← c1979] at e_61_8
  have e_61_9 := arithEq_of_rows h (i := 9) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_9
  simp only [← c1980, ← c1981, k3, ← c1982] at e_61_9
  have e_61_10 := arithEq_of_rows h (i := 10) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_10
  simp only [← c1983, ← c1984, k3, ← c1985] at e_61_10
  have e_61_11 := arithEq_of_rows h (i := 11) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_11
  simp only [← c1986, ← c1987, k3, ← c1988] at e_61_11
  have e_61_12 := arithEq_of_rows h (i := 12) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_12
  simp only [← c1989, ← c1990, k3, ← c1991] at e_61_12
  have e_61_13 := arithEq_of_rows h (i := 13) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_13
  simp only [← c1992, ← c1993, k3, ← c1994] at e_61_13
  have e_61_14 := arithEq_of_rows h (i := 14) leafCircuit_row61 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_61_14
  simp only [← c1995, ← c1996, k3, ← c1997] at e_61_14
  have e_68_0 := arithEq_of_rows h (i := 0) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_0
  simp only [← c2010, ← c2011, k3, ← c2012, k3] at e_68_0
  have hin0 : poseidon2In a 66 = addBlock (fun _ => 0) [a (.virt 173), a (.virt 174), a (.virt 175), a (.virt 176), a (.virt 177), a (.virt 178), a (.virt 179), a (.virt 180)] :=
    poseidon2In_first c1962.symm c1963.symm c1964.symm c1965.symm c1966.symm c1967.symm c1968.symm c1969.symm (c1970.symm.trans k0) (c1971.symm.trans k0) (c1972.symm.trans k0) (c1973.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 66) rfl rfl hin0
  have hin1 : poseidon2In a 67 = addBlock (poseidon2Out a 66) [a (.virt 181), a (.virt 182), a (.virt 183), a (.virt 184), a (.virt 185), a (.virt 186), a (.virt 187), a (.virt 188)] :=
    poseidon2In_chain (by linear_combination -c1998 + e_61_7) (by linear_combination -c1999 + e_61_8) (by linear_combination -c2000 + e_61_9) (by linear_combination -c2001 + e_61_10) (by linear_combination -c2002 + e_61_11) (by linear_combination -c2003 + e_61_12) (by linear_combination -c2004 + e_61_13) (by linear_combination -c2005 + e_61_14) c2006.symm c2007.symm c2008.symm c2009.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 67) rfl rfl hin1
  have hin2 : poseidon2In a 69 = addBlock (poseidon2Out a 67) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c2013 + e_68_0) (c2014.symm.trans (add_zero _).symm) (c2015.symm.trans (add_zero _).symm) (c2016.symm.trans (add_zero _).symm) (c2017.symm.trans (add_zero _).symm) (c2018.symm.trans (add_zero _).symm) (c2019.symm.trans (add_zero _).symm) (c2020.symm.trans (add_zero _).symm) c2021.symm c2022.symm c2023.symm c2024.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 69) rfl rfl hin2
  have hpad : pad10 [a (.virt 173), a (.virt 174), a (.virt 175), a (.virt 176), a (.virt 177), a (.virt 178), a (.virt 179), a (.virt 180), a (.virt 181), a (.virt 182), a (.virt 183), a (.virt 184), a (.virt 185), a (.virt 186), a (.virt 187), a (.virt 188)] =
      [a (.virt 173), a (.virt 174), a (.virt 175), a (.virt 176), a (.virt 177), a (.virt 178), a (.virt 179), a (.virt 180)] ++ ([a (.virt 181), a (.virt 182), a (.virt 183), a (.virt 184), a (.virt 185), a (.virt 186), a (.virt 187), a (.virt 188)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f295 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 70 7) = bselect (a (.virt 22)) (a (.wire 69 12)) (a (.wire 59 59)) := by
  have c2025 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.1
  have c2026 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2027 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2028 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2029 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2030 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_70_0 := arithEq_of_rows h (i := 0) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_0
  simp only [← c2025, ← c2026, ← c2027] at e_70_0
  have e_70_1 := arithEq_of_rows h (i := 1) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_1
  simp only [← c2028, ← c2029, ← c2030] at e_70_1
  have hr := e_70_1
  simp only [e_70_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f296 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 70 15) = bselect (a (.virt 22)) (a (.wire 69 13)) (a (.wire 64 7)) := by
  have c2031 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2032 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2033 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2034 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2035 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2036 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_70_2 := arithEq_of_rows h (i := 2) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_2
  simp only [← c2031, ← c2032, ← c2033] at e_70_2
  have e_70_3 := arithEq_of_rows h (i := 3) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_3
  simp only [← c2034, ← c2035, ← c2036] at e_70_3
  have hr := e_70_3
  simp only [e_70_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f297 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 70 23) = bselect (a (.virt 22)) (a (.wire 69 14)) (a (.wire 64 15)) := by
  have c2037 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2038 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2039 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2040 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2041 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2042 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_70_4 := arithEq_of_rows h (i := 4) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_4
  simp only [← c2037, ← c2038, ← c2039] at e_70_4
  have e_70_5 := arithEq_of_rows h (i := 5) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_5
  simp only [← c2040, ← c2041, ← c2042] at e_70_5
  have hr := e_70_5
  simp only [e_70_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f298 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 70 31) = bselect (a (.virt 22)) (a (.wire 69 15)) (a (.wire 64 23)) := by
  have c2043 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2044 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2045 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2046 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2047 := (leafCircuit_copies63 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2048 := (leafCircuit_copies64 a h).1
  have e_70_6 := arithEq_of_rows h (i := 6) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_6
  simp only [← c2043, ← c2044, ← c2045] at e_70_6
  have e_70_7 := arithEq_of_rows h (i := 7) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_7
  simp only [← c2046, ← c2047, ← c2048] at e_70_7
  have hr := e_70_7
  simp only [e_70_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f299 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 70 39) = bselect (a (.virt 305)) (a (.virt 193)) (a (.virt 189)) := by
  have c2049 := (leafCircuit_copies64 a h).2.1
  have c2050 := (leafCircuit_copies64 a h).2.2.1
  have c2051 := (leafCircuit_copies64 a h).2.2.2.1
  have c2052 := (leafCircuit_copies64 a h).2.2.2.2.1
  have c2053 := (leafCircuit_copies64 a h).2.2.2.2.2.1
  have c2054 := (leafCircuit_copies64 a h).2.2.2.2.2.2.1
  have e_70_8 := arithEq_of_rows h (i := 8) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_8
  simp only [← c2049, ← c2050, ← c2051] at e_70_8
  have e_70_9 := arithEq_of_rows h (i := 9) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_9
  simp only [← c2052, ← c2053, ← c2054] at e_70_9
  have hr := e_70_9
  simp only [e_70_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f300 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 70 47) = bselect (a (.virt 305)) (a (.virt 201)) (a (.virt 197)) := by
  have c2055 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.1
  have c2056 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.1
  have c2057 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.1
  have c2058 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2059 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2060 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_70_10 := arithEq_of_rows h (i := 10) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_10
  simp only [← c2055, ← c2056, ← c2057] at e_70_10
  have e_70_11 := arithEq_of_rows h (i := 11) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_11
  simp only [← c2058, ← c2059, ← c2060] at e_70_11
  have hr := e_70_11
  simp only [e_70_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f301 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 70 55) = bselect (a (.virt 306)) (a (.wire 70 47)) (a (.wire 70 39)) := by
  have c2061 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2062 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2063 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2064 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2065 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2066 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_70_12 := arithEq_of_rows h (i := 12) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_12
  simp only [← c2061, ← c2062, ← c2063] at e_70_12
  have e_70_13 := arithEq_of_rows h (i := 13) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_13
  simp only [← c2064, ← c2065, ← c2066] at e_70_13
  have hr := e_70_13
  simp only [e_70_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f302 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 70 55) = a (.wire 70 7) := by
  have c2067 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2067

theorem leafCircuit_f303 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 71 3) = bselect (a (.virt 305)) (a (.virt 194)) (a (.virt 190)) := by
  have c2068 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2069 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2070 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2071 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2072 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2073 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_70_14 := arithEq_of_rows h (i := 14) leafCircuit_row70 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_70_14
  simp only [← c2068, ← c2069, ← c2070] at e_70_14
  have e_71_0 := arithEq_of_rows h (i := 0) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_0
  simp only [← c2071, ← c2072, ← c2073] at e_71_0
  have hr := e_71_0
  simp only [e_70_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f304 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 71 11) = bselect (a (.virt 305)) (a (.virt 202)) (a (.virt 198)) := by
  have c2074 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2075 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2076 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2077 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2078 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2079 := (leafCircuit_copies64 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_71_1 := arithEq_of_rows h (i := 1) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_1
  simp only [← c2074, ← c2075, ← c2076] at e_71_1
  have e_71_2 := arithEq_of_rows h (i := 2) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_2
  simp only [← c2077, ← c2078, ← c2079] at e_71_2
  have hr := e_71_2
  simp only [e_71_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f305 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 71 19) = bselect (a (.virt 306)) (a (.wire 71 11)) (a (.wire 71 3)) := by
  have c2080 := (leafCircuit_copies65 a h).1
  have c2081 := (leafCircuit_copies65 a h).2.1
  have c2082 := (leafCircuit_copies65 a h).2.2.1
  have c2083 := (leafCircuit_copies65 a h).2.2.2.1
  have c2084 := (leafCircuit_copies65 a h).2.2.2.2.1
  have c2085 := (leafCircuit_copies65 a h).2.2.2.2.2.1
  have e_71_3 := arithEq_of_rows h (i := 3) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_3
  simp only [← c2080, ← c2081, ← c2082] at e_71_3
  have e_71_4 := arithEq_of_rows h (i := 4) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_4
  simp only [← c2083, ← c2084, ← c2085] at e_71_4
  have hr := e_71_4
  simp only [e_71_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f306 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 71 19) = a (.wire 70 15) := by
  have c2086 := (leafCircuit_copies65 a h).2.2.2.2.2.2.1
  exact c2086

theorem leafCircuit_f307 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 71 27) = bselect (a (.virt 305)) (a (.virt 195)) (a (.virt 191)) := by
  have c2087 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.1
  have c2088 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.1
  have c2089 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.1
  have c2090 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2091 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2092 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_71_5 := arithEq_of_rows h (i := 5) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_5
  simp only [← c2087, ← c2088, ← c2089] at e_71_5
  have e_71_6 := arithEq_of_rows h (i := 6) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_6
  simp only [← c2090, ← c2091, ← c2092] at e_71_6
  have hr := e_71_6
  simp only [e_71_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f308 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 71 35) = bselect (a (.virt 305)) (a (.virt 203)) (a (.virt 199)) := by
  have c2093 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2094 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2095 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2096 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2097 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2098 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_71_7 := arithEq_of_rows h (i := 7) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_7
  simp only [← c2093, ← c2094, ← c2095] at e_71_7
  have e_71_8 := arithEq_of_rows h (i := 8) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_8
  simp only [← c2096, ← c2097, ← c2098] at e_71_8
  have hr := e_71_8
  simp only [e_71_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f309 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 71 43) = bselect (a (.virt 306)) (a (.wire 71 35)) (a (.wire 71 27)) := by
  have c2099 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2100 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2101 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2102 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2103 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2104 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_71_9 := arithEq_of_rows h (i := 9) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_9
  simp only [← c2099, ← c2100, ← c2101] at e_71_9
  have e_71_10 := arithEq_of_rows h (i := 10) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_10
  simp only [← c2102, ← c2103, ← c2104] at e_71_10
  have hr := e_71_10
  simp only [e_71_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f310 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 71 43) = a (.wire 70 23) := by
  have c2105 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2105

theorem leafCircuit_f311 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 71 51) = bselect (a (.virt 305)) (a (.virt 196)) (a (.virt 192)) := by
  have c2106 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2107 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2108 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2109 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2110 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2111 := (leafCircuit_copies65 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_71_11 := arithEq_of_rows h (i := 11) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_11
  simp only [← c2106, ← c2107, ← c2108] at e_71_11
  have e_71_12 := arithEq_of_rows h (i := 12) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_12
  simp only [← c2109, ← c2110, ← c2111] at e_71_12
  have hr := e_71_12
  simp only [e_71_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f312 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 71 59) = bselect (a (.virt 305)) (a (.virt 204)) (a (.virt 200)) := by
  have c2112 := (leafCircuit_copies66 a h).1
  have c2113 := (leafCircuit_copies66 a h).2.1
  have c2114 := (leafCircuit_copies66 a h).2.2.1
  have c2115 := (leafCircuit_copies66 a h).2.2.2.1
  have c2116 := (leafCircuit_copies66 a h).2.2.2.2.1
  have c2117 := (leafCircuit_copies66 a h).2.2.2.2.2.1
  have e_71_13 := arithEq_of_rows h (i := 13) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_13
  simp only [← c2112, ← c2113, ← c2114] at e_71_13
  have e_71_14 := arithEq_of_rows h (i := 14) leafCircuit_row71 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_71_14
  simp only [← c2115, ← c2116, ← c2117] at e_71_14
  have hr := e_71_14
  simp only [e_71_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f313 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 72 7) = bselect (a (.virt 306)) (a (.wire 71 59)) (a (.wire 71 51)) := by
  have c2118 := (leafCircuit_copies66 a h).2.2.2.2.2.2.1
  have c2119 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.1
  have c2120 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.1
  have c2121 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.1
  have c2122 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2123 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_72_0 := arithEq_of_rows h (i := 0) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_0
  simp only [← c2118, ← c2119, ← c2120] at e_72_0
  have e_72_1 := arithEq_of_rows h (i := 1) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_1
  simp only [← c2121, ← c2122, ← c2123] at e_72_1
  have hr := e_72_1
  simp only [e_72_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f314 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 72 7) = a (.wire 70 31) := by
  have c2124 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2124

theorem leafCircuit_f315 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 75 12) = spongeHash perm [a (.virt 189), a (.virt 190), a (.virt 191), a (.virt 192), a (.virt 193), a (.virt 194), a (.virt 195), a (.virt 196), a (.virt 197), a (.virt 198), a (.virt 199), a (.virt 200), a (.virt 201), a (.virt 202), a (.virt 203), a (.virt 204)] 0 ∧ a (.wire 75 13) = spongeHash perm [a (.virt 189), a (.virt 190), a (.virt 191), a (.virt 192), a (.virt 193), a (.virt 194), a (.virt 195), a (.virt 196), a (.virt 197), a (.virt 198), a (.virt 199), a (.virt 200), a (.virt 201), a (.virt 202), a (.virt 203), a (.virt 204)] 1 ∧ a (.wire 75 14) = spongeHash perm [a (.virt 189), a (.virt 190), a (.virt 191), a (.virt 192), a (.virt 193), a (.virt 194), a (.virt 195), a (.virt 196), a (.virt 197), a (.virt 198), a (.virt 199), a (.virt 200), a (.virt 201), a (.virt 202), a (.virt 203), a (.virt 204)] 2 ∧ a (.wire 75 15) = spongeHash perm [a (.virt 189), a (.virt 190), a (.virt 191), a (.virt 192), a (.virt 193), a (.virt 194), a (.virt 195), a (.virt 196), a (.virt 197), a (.virt 198), a (.virt 199), a (.virt 200), a (.virt 201), a (.virt 202), a (.virt 203), a (.virt 204)] 3) := by
  have c2125 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2126 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2127 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2128 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2129 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2130 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2131 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2132 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2133 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2134 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2135 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2136 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2137 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2138 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2139 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2140 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2141 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2142 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2143 := (leafCircuit_copies66 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2144 := (leafCircuit_copies67 a h).1
  have c2145 := (leafCircuit_copies67 a h).2.1
  have c2146 := (leafCircuit_copies67 a h).2.2.1
  have c2147 := (leafCircuit_copies67 a h).2.2.2.1
  have c2148 := (leafCircuit_copies67 a h).2.2.2.2.1
  have c2149 := (leafCircuit_copies67 a h).2.2.2.2.2.1
  have c2150 := (leafCircuit_copies67 a h).2.2.2.2.2.2.1
  have c2151 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.1
  have c2152 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.1
  have c2153 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.1
  have c2154 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2155 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2156 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2157 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2158 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2159 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2160 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2161 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2162 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2163 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2164 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2165 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2166 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2167 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2168 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2169 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2170 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2171 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2172 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2173 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2174 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2175 := (leafCircuit_copies67 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2176 := (leafCircuit_copies68 a h).1
  have c2177 := (leafCircuit_copies68 a h).2.1
  have c2178 := (leafCircuit_copies68 a h).2.2.1
  have c2179 := (leafCircuit_copies68 a h).2.2.2.1
  have c2180 := (leafCircuit_copies68 a h).2.2.2.2.1
  have c2181 := (leafCircuit_copies68 a h).2.2.2.2.2.1
  have c2182 := (leafCircuit_copies68 a h).2.2.2.2.2.2.1
  have c2183 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.1
  have c2184 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.1
  have c2185 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.1
  have c2186 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2187 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_68_1 := arithEq_of_rows h (i := 1) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_1
  simp only [← c2137, ← c2138, k3, ← c2139] at e_68_1
  have e_68_2 := arithEq_of_rows h (i := 2) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_2
  simp only [← c2140, ← c2141, k3, ← c2142] at e_68_2
  have e_68_3 := arithEq_of_rows h (i := 3) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_3
  simp only [← c2143, ← c2144, k3, ← c2145] at e_68_3
  have e_68_4 := arithEq_of_rows h (i := 4) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_4
  simp only [← c2146, ← c2147, k3, ← c2148] at e_68_4
  have e_68_5 := arithEq_of_rows h (i := 5) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_5
  simp only [← c2149, ← c2150, k3, ← c2151] at e_68_5
  have e_68_6 := arithEq_of_rows h (i := 6) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_6
  simp only [← c2152, ← c2153, k3, ← c2154] at e_68_6
  have e_68_7 := arithEq_of_rows h (i := 7) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_7
  simp only [← c2155, ← c2156, k3, ← c2157] at e_68_7
  have e_68_8 := arithEq_of_rows h (i := 8) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_8
  simp only [← c2158, ← c2159, k3, ← c2160] at e_68_8
  have e_68_9 := arithEq_of_rows h (i := 9) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_9
  simp only [← c2173, ← c2174, k3, ← c2175, k3] at e_68_9
  have hin0 : poseidon2In a 73 = addBlock (fun _ => 0) [a (.virt 189), a (.virt 190), a (.virt 191), a (.virt 192), a (.virt 193), a (.virt 194), a (.virt 195), a (.virt 196)] :=
    poseidon2In_first c2125.symm c2126.symm c2127.symm c2128.symm c2129.symm c2130.symm c2131.symm c2132.symm (c2133.symm.trans k0) (c2134.symm.trans k0) (c2135.symm.trans k0) (c2136.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 73) rfl rfl hin0
  have hin1 : poseidon2In a 74 = addBlock (poseidon2Out a 73) [a (.virt 197), a (.virt 198), a (.virt 199), a (.virt 200), a (.virt 201), a (.virt 202), a (.virt 203), a (.virt 204)] :=
    poseidon2In_chain (by linear_combination -c2161 + e_68_1) (by linear_combination -c2162 + e_68_2) (by linear_combination -c2163 + e_68_3) (by linear_combination -c2164 + e_68_4) (by linear_combination -c2165 + e_68_5) (by linear_combination -c2166 + e_68_6) (by linear_combination -c2167 + e_68_7) (by linear_combination -c2168 + e_68_8) c2169.symm c2170.symm c2171.symm c2172.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 74) rfl rfl hin1
  have hin2 : poseidon2In a 75 = addBlock (poseidon2Out a 74) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c2176 + e_68_9) (c2177.symm.trans (add_zero _).symm) (c2178.symm.trans (add_zero _).symm) (c2179.symm.trans (add_zero _).symm) (c2180.symm.trans (add_zero _).symm) (c2181.symm.trans (add_zero _).symm) (c2182.symm.trans (add_zero _).symm) (c2183.symm.trans (add_zero _).symm) c2184.symm c2185.symm c2186.symm c2187.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 75) rfl rfl hin2
  have hpad : pad10 [a (.virt 189), a (.virt 190), a (.virt 191), a (.virt 192), a (.virt 193), a (.virt 194), a (.virt 195), a (.virt 196), a (.virt 197), a (.virt 198), a (.virt 199), a (.virt 200), a (.virt 201), a (.virt 202), a (.virt 203), a (.virt 204)] =
      [a (.virt 189), a (.virt 190), a (.virt 191), a (.virt 192), a (.virt 193), a (.virt 194), a (.virt 195), a (.virt 196)] ++ ([a (.virt 197), a (.virt 198), a (.virt 199), a (.virt 200), a (.virt 201), a (.virt 202), a (.virt 203), a (.virt 204)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f316 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 72 15) = bselect (a (.virt 23)) (a (.wire 75 12)) (a (.wire 70 7)) := by
  have c2188 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2189 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2190 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2191 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2192 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2193 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_72_2 := arithEq_of_rows h (i := 2) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_2
  simp only [← c2188, ← c2189, ← c2190] at e_72_2
  have e_72_3 := arithEq_of_rows h (i := 3) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_3
  simp only [← c2191, ← c2192, ← c2193] at e_72_3
  have hr := e_72_3
  simp only [e_72_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f317 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 72 23) = bselect (a (.virt 23)) (a (.wire 75 13)) (a (.wire 70 15)) := by
  have c2194 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2195 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2196 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2197 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2198 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2199 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_72_4 := arithEq_of_rows h (i := 4) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_4
  simp only [← c2194, ← c2195, ← c2196] at e_72_4
  have e_72_5 := arithEq_of_rows h (i := 5) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_5
  simp only [← c2197, ← c2198, ← c2199] at e_72_5
  have hr := e_72_5
  simp only [e_72_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f318 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 72 31) = bselect (a (.virt 23)) (a (.wire 75 14)) (a (.wire 70 23)) := by
  have c2200 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2201 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2202 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2203 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2204 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2205 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_72_6 := arithEq_of_rows h (i := 6) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_6
  simp only [← c2200, ← c2201, ← c2202] at e_72_6
  have e_72_7 := arithEq_of_rows h (i := 7) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_7
  simp only [← c2203, ← c2204, ← c2205] at e_72_7
  have hr := e_72_7
  simp only [e_72_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f319 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 72 39) = bselect (a (.virt 23)) (a (.wire 75 15)) (a (.wire 70 31)) := by
  have c2206 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2207 := (leafCircuit_copies68 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2208 := (leafCircuit_copies69 a h).1
  have c2209 := (leafCircuit_copies69 a h).2.1
  have c2210 := (leafCircuit_copies69 a h).2.2.1
  have c2211 := (leafCircuit_copies69 a h).2.2.2.1
  have e_72_8 := arithEq_of_rows h (i := 8) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_8
  simp only [← c2206, ← c2207, ← c2208] at e_72_8
  have e_72_9 := arithEq_of_rows h (i := 9) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_9
  simp only [← c2209, ← c2210, ← c2211] at e_72_9
  have hr := e_72_9
  simp only [e_72_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f320 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 72 47) = bselect (a (.virt 307)) (a (.virt 209)) (a (.virt 205)) := by
  have c2212 := (leafCircuit_copies69 a h).2.2.2.2.1
  have c2213 := (leafCircuit_copies69 a h).2.2.2.2.2.1
  have c2214 := (leafCircuit_copies69 a h).2.2.2.2.2.2.1
  have c2215 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.1
  have c2216 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.1
  have c2217 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.1
  have e_72_10 := arithEq_of_rows h (i := 10) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_10
  simp only [← c2212, ← c2213, ← c2214] at e_72_10
  have e_72_11 := arithEq_of_rows h (i := 11) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_11
  simp only [← c2215, ← c2216, ← c2217] at e_72_11
  have hr := e_72_11
  simp only [e_72_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f321 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 72 55) = bselect (a (.virt 307)) (a (.virt 217)) (a (.virt 213)) := by
  have c2218 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2219 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2220 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2221 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2222 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2223 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_72_12 := arithEq_of_rows h (i := 12) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_12
  simp only [← c2218, ← c2219, ← c2220] at e_72_12
  have e_72_13 := arithEq_of_rows h (i := 13) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_13
  simp only [← c2221, ← c2222, ← c2223] at e_72_13
  have hr := e_72_13
  simp only [e_72_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f322 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 76 3) = bselect (a (.virt 308)) (a (.wire 72 55)) (a (.wire 72 47)) := by
  have c2224 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2225 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2226 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2227 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2228 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2229 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_72_14 := arithEq_of_rows h (i := 14) leafCircuit_row72 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_72_14
  simp only [← c2224, ← c2225, ← c2226] at e_72_14
  have e_76_0 := arithEq_of_rows h (i := 0) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_0
  simp only [← c2227, ← c2228, ← c2229] at e_76_0
  have hr := e_76_0
  simp only [e_72_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f323 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 76 3) = a (.wire 72 15) := by
  have c2230 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2230

theorem leafCircuit_f324 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 76 11) = bselect (a (.virt 307)) (a (.virt 210)) (a (.virt 206)) := by
  have c2231 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2232 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2233 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2234 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2235 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2236 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_76_1 := arithEq_of_rows h (i := 1) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_1
  simp only [← c2231, ← c2232, ← c2233] at e_76_1
  have e_76_2 := arithEq_of_rows h (i := 2) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_2
  simp only [← c2234, ← c2235, ← c2236] at e_76_2
  have hr := e_76_2
  simp only [e_76_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f325 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 76 19) = bselect (a (.virt 307)) (a (.virt 218)) (a (.virt 214)) := by
  have c2237 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2238 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2239 := (leafCircuit_copies69 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2240 := (leafCircuit_copies70 a h).1
  have c2241 := (leafCircuit_copies70 a h).2.1
  have c2242 := (leafCircuit_copies70 a h).2.2.1
  have e_76_3 := arithEq_of_rows h (i := 3) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_3
  simp only [← c2237, ← c2238, ← c2239] at e_76_3
  have e_76_4 := arithEq_of_rows h (i := 4) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_4
  simp only [← c2240, ← c2241, ← c2242] at e_76_4
  have hr := e_76_4
  simp only [e_76_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f326 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 76 27) = bselect (a (.virt 308)) (a (.wire 76 19)) (a (.wire 76 11)) := by
  have c2243 := (leafCircuit_copies70 a h).2.2.2.1
  have c2244 := (leafCircuit_copies70 a h).2.2.2.2.1
  have c2245 := (leafCircuit_copies70 a h).2.2.2.2.2.1
  have c2246 := (leafCircuit_copies70 a h).2.2.2.2.2.2.1
  have c2247 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.1
  have c2248 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.1
  have e_76_5 := arithEq_of_rows h (i := 5) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_5
  simp only [← c2243, ← c2244, ← c2245] at e_76_5
  have e_76_6 := arithEq_of_rows h (i := 6) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_6
  simp only [← c2246, ← c2247, ← c2248] at e_76_6
  have hr := e_76_6
  simp only [e_76_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f327 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 76 27) = a (.wire 72 23) := by
  have c2249 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.1
  exact c2249

theorem leafCircuit_f328 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 76 35) = bselect (a (.virt 307)) (a (.virt 211)) (a (.virt 207)) := by
  have c2250 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2251 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2252 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2253 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2254 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2255 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_76_7 := arithEq_of_rows h (i := 7) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_7
  simp only [← c2250, ← c2251, ← c2252] at e_76_7
  have e_76_8 := arithEq_of_rows h (i := 8) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_8
  simp only [← c2253, ← c2254, ← c2255] at e_76_8
  have hr := e_76_8
  simp only [e_76_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f329 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 76 43) = bselect (a (.virt 307)) (a (.virt 219)) (a (.virt 215)) := by
  have c2256 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2257 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2258 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2259 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2260 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2261 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_76_9 := arithEq_of_rows h (i := 9) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_9
  simp only [← c2256, ← c2257, ← c2258] at e_76_9
  have e_76_10 := arithEq_of_rows h (i := 10) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_10
  simp only [← c2259, ← c2260, ← c2261] at e_76_10
  have hr := e_76_10
  simp only [e_76_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f330 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 76 51) = bselect (a (.virt 308)) (a (.wire 76 43)) (a (.wire 76 35)) := by
  have c2262 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2263 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2264 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2265 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2266 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2267 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_76_11 := arithEq_of_rows h (i := 11) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_11
  simp only [← c2262, ← c2263, ← c2264] at e_76_11
  have e_76_12 := arithEq_of_rows h (i := 12) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_12
  simp only [← c2265, ← c2266, ← c2267] at e_76_12
  have hr := e_76_12
  simp only [e_76_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f331 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 76 51) = a (.wire 72 31) := by
  have c2268 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2268

theorem leafCircuit_f332 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 76 59) = bselect (a (.virt 307)) (a (.virt 212)) (a (.virt 208)) := by
  have c2269 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2270 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2271 := (leafCircuit_copies70 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2272 := (leafCircuit_copies71 a h).1
  have c2273 := (leafCircuit_copies71 a h).2.1
  have c2274 := (leafCircuit_copies71 a h).2.2.1
  have e_76_13 := arithEq_of_rows h (i := 13) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_13
  simp only [← c2269, ← c2270, ← c2271] at e_76_13
  have e_76_14 := arithEq_of_rows h (i := 14) leafCircuit_row76 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_76_14
  simp only [← c2272, ← c2273, ← c2274] at e_76_14
  have hr := e_76_14
  simp only [e_76_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f333 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 77 7) = bselect (a (.virt 307)) (a (.virt 220)) (a (.virt 216)) := by
  have c2275 := (leafCircuit_copies71 a h).2.2.2.1
  have c2276 := (leafCircuit_copies71 a h).2.2.2.2.1
  have c2277 := (leafCircuit_copies71 a h).2.2.2.2.2.1
  have c2278 := (leafCircuit_copies71 a h).2.2.2.2.2.2.1
  have c2279 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.1
  have c2280 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.1
  have e_77_0 := arithEq_of_rows h (i := 0) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_0
  simp only [← c2275, ← c2276, ← c2277] at e_77_0
  have e_77_1 := arithEq_of_rows h (i := 1) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_1
  simp only [← c2278, ← c2279, ← c2280] at e_77_1
  have hr := e_77_1
  simp only [e_77_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f334 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 77 15) = bselect (a (.virt 308)) (a (.wire 77 7)) (a (.wire 76 59)) := by
  have c2281 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.1
  have c2282 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2283 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2284 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2285 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2286 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_77_2 := arithEq_of_rows h (i := 2) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_2
  simp only [← c2281, ← c2282, ← c2283] at e_77_2
  have e_77_3 := arithEq_of_rows h (i := 3) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_3
  simp only [← c2284, ← c2285, ← c2286] at e_77_3
  have hr := e_77_3
  simp only [e_77_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f335 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 77 15) = a (.wire 72 39) := by
  have c2287 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2287

theorem leafCircuit_f336 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 81 12) = spongeHash perm [a (.virt 205), a (.virt 206), a (.virt 207), a (.virt 208), a (.virt 209), a (.virt 210), a (.virt 211), a (.virt 212), a (.virt 213), a (.virt 214), a (.virt 215), a (.virt 216), a (.virt 217), a (.virt 218), a (.virt 219), a (.virt 220)] 0 ∧ a (.wire 81 13) = spongeHash perm [a (.virt 205), a (.virt 206), a (.virt 207), a (.virt 208), a (.virt 209), a (.virt 210), a (.virt 211), a (.virt 212), a (.virt 213), a (.virt 214), a (.virt 215), a (.virt 216), a (.virt 217), a (.virt 218), a (.virt 219), a (.virt 220)] 1 ∧ a (.wire 81 14) = spongeHash perm [a (.virt 205), a (.virt 206), a (.virt 207), a (.virt 208), a (.virt 209), a (.virt 210), a (.virt 211), a (.virt 212), a (.virt 213), a (.virt 214), a (.virt 215), a (.virt 216), a (.virt 217), a (.virt 218), a (.virt 219), a (.virt 220)] 2 ∧ a (.wire 81 15) = spongeHash perm [a (.virt 205), a (.virt 206), a (.virt 207), a (.virt 208), a (.virt 209), a (.virt 210), a (.virt 211), a (.virt 212), a (.virt 213), a (.virt 214), a (.virt 215), a (.virt 216), a (.virt 217), a (.virt 218), a (.virt 219), a (.virt 220)] 3) := by
  have c2288 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2289 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2290 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2291 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2292 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2293 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2294 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2295 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2296 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2297 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2298 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2299 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2300 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2301 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2302 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2303 := (leafCircuit_copies71 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2304 := (leafCircuit_copies72 a h).1
  have c2305 := (leafCircuit_copies72 a h).2.1
  have c2306 := (leafCircuit_copies72 a h).2.2.1
  have c2307 := (leafCircuit_copies72 a h).2.2.2.1
  have c2308 := (leafCircuit_copies72 a h).2.2.2.2.1
  have c2309 := (leafCircuit_copies72 a h).2.2.2.2.2.1
  have c2310 := (leafCircuit_copies72 a h).2.2.2.2.2.2.1
  have c2311 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.1
  have c2312 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.1
  have c2313 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.1
  have c2314 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2315 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2316 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2317 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2318 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2319 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2320 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2321 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2322 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2323 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2324 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2325 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2326 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2327 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2328 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2329 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2330 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2331 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2332 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2333 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2334 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2335 := (leafCircuit_copies72 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2336 := (leafCircuit_copies73 a h).1
  have c2337 := (leafCircuit_copies73 a h).2.1
  have c2338 := (leafCircuit_copies73 a h).2.2.1
  have c2339 := (leafCircuit_copies73 a h).2.2.2.1
  have c2340 := (leafCircuit_copies73 a h).2.2.2.2.1
  have c2341 := (leafCircuit_copies73 a h).2.2.2.2.2.1
  have c2342 := (leafCircuit_copies73 a h).2.2.2.2.2.2.1
  have c2343 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.1
  have c2344 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.1
  have c2345 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.1
  have c2346 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2347 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2348 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2349 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2350 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_68_10 := arithEq_of_rows h (i := 10) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_10
  simp only [← c2300, ← c2301, k3, ← c2302] at e_68_10
  have e_68_11 := arithEq_of_rows h (i := 11) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_11
  simp only [← c2303, ← c2304, k3, ← c2305] at e_68_11
  have e_68_12 := arithEq_of_rows h (i := 12) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_12
  simp only [← c2306, ← c2307, k3, ← c2308] at e_68_12
  have e_68_13 := arithEq_of_rows h (i := 13) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_13
  simp only [← c2309, ← c2310, k3, ← c2311] at e_68_13
  have e_68_14 := arithEq_of_rows h (i := 14) leafCircuit_row68 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_68_14
  simp only [← c2312, ← c2313, k3, ← c2314] at e_68_14
  have e_79_0 := arithEq_of_rows h (i := 0) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_0
  simp only [← c2315, ← c2316, k3, ← c2317] at e_79_0
  have e_79_1 := arithEq_of_rows h (i := 1) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_1
  simp only [← c2318, ← c2319, k3, ← c2320] at e_79_1
  have e_79_2 := arithEq_of_rows h (i := 2) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_2
  simp only [← c2321, ← c2322, k3, ← c2323] at e_79_2
  have e_79_3 := arithEq_of_rows h (i := 3) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_3
  simp only [← c2336, ← c2337, k3, ← c2338, k3] at e_79_3
  have hin0 : poseidon2In a 78 = addBlock (fun _ => 0) [a (.virt 205), a (.virt 206), a (.virt 207), a (.virt 208), a (.virt 209), a (.virt 210), a (.virt 211), a (.virt 212)] :=
    poseidon2In_first c2288.symm c2289.symm c2290.symm c2291.symm c2292.symm c2293.symm c2294.symm c2295.symm (c2296.symm.trans k0) (c2297.symm.trans k0) (c2298.symm.trans k0) (c2299.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 78) rfl rfl hin0
  have hin1 : poseidon2In a 80 = addBlock (poseidon2Out a 78) [a (.virt 213), a (.virt 214), a (.virt 215), a (.virt 216), a (.virt 217), a (.virt 218), a (.virt 219), a (.virt 220)] :=
    poseidon2In_chain (by linear_combination -c2324 + e_68_10) (by linear_combination -c2325 + e_68_11) (by linear_combination -c2326 + e_68_12) (by linear_combination -c2327 + e_68_13) (by linear_combination -c2328 + e_68_14) (by linear_combination -c2329 + e_79_0) (by linear_combination -c2330 + e_79_1) (by linear_combination -c2331 + e_79_2) c2332.symm c2333.symm c2334.symm c2335.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 80) rfl rfl hin1
  have hin2 : poseidon2In a 81 = addBlock (poseidon2Out a 80) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c2339 + e_79_3) (c2340.symm.trans (add_zero _).symm) (c2341.symm.trans (add_zero _).symm) (c2342.symm.trans (add_zero _).symm) (c2343.symm.trans (add_zero _).symm) (c2344.symm.trans (add_zero _).symm) (c2345.symm.trans (add_zero _).symm) (c2346.symm.trans (add_zero _).symm) c2347.symm c2348.symm c2349.symm c2350.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 81) rfl rfl hin2
  have hpad : pad10 [a (.virt 205), a (.virt 206), a (.virt 207), a (.virt 208), a (.virt 209), a (.virt 210), a (.virt 211), a (.virt 212), a (.virt 213), a (.virt 214), a (.virt 215), a (.virt 216), a (.virt 217), a (.virt 218), a (.virt 219), a (.virt 220)] =
      [a (.virt 205), a (.virt 206), a (.virt 207), a (.virt 208), a (.virt 209), a (.virt 210), a (.virt 211), a (.virt 212)] ++ ([a (.virt 213), a (.virt 214), a (.virt 215), a (.virt 216), a (.virt 217), a (.virt 218), a (.virt 219), a (.virt 220)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f337 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 77 23) = bselect (a (.virt 24)) (a (.wire 81 12)) (a (.wire 72 15)) := by
  have c2351 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2352 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2353 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2354 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2355 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2356 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_77_4 := arithEq_of_rows h (i := 4) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_4
  simp only [← c2351, ← c2352, ← c2353] at e_77_4
  have e_77_5 := arithEq_of_rows h (i := 5) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_5
  simp only [← c2354, ← c2355, ← c2356] at e_77_5
  have hr := e_77_5
  simp only [e_77_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f338 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 77 31) = bselect (a (.virt 24)) (a (.wire 81 13)) (a (.wire 72 23)) := by
  have c2357 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2358 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2359 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2360 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2361 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2362 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_77_6 := arithEq_of_rows h (i := 6) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_6
  simp only [← c2357, ← c2358, ← c2359] at e_77_6
  have e_77_7 := arithEq_of_rows h (i := 7) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_7
  simp only [← c2360, ← c2361, ← c2362] at e_77_7
  have hr := e_77_7
  simp only [e_77_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f339 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 77 39) = bselect (a (.virt 24)) (a (.wire 81 14)) (a (.wire 72 31)) := by
  have c2363 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2364 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2365 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2366 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2367 := (leafCircuit_copies73 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2368 := (leafCircuit_copies74 a h).1
  have e_77_8 := arithEq_of_rows h (i := 8) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_8
  simp only [← c2363, ← c2364, ← c2365] at e_77_8
  have e_77_9 := arithEq_of_rows h (i := 9) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_9
  simp only [← c2366, ← c2367, ← c2368] at e_77_9
  have hr := e_77_9
  simp only [e_77_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f340 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 77 47) = bselect (a (.virt 24)) (a (.wire 81 15)) (a (.wire 72 39)) := by
  have c2369 := (leafCircuit_copies74 a h).2.1
  have c2370 := (leafCircuit_copies74 a h).2.2.1
  have c2371 := (leafCircuit_copies74 a h).2.2.2.1
  have c2372 := (leafCircuit_copies74 a h).2.2.2.2.1
  have c2373 := (leafCircuit_copies74 a h).2.2.2.2.2.1
  have c2374 := (leafCircuit_copies74 a h).2.2.2.2.2.2.1
  have e_77_10 := arithEq_of_rows h (i := 10) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_10
  simp only [← c2369, ← c2370, ← c2371] at e_77_10
  have e_77_11 := arithEq_of_rows h (i := 11) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_11
  simp only [← c2372, ← c2373, ← c2374] at e_77_11
  have hr := e_77_11
  simp only [e_77_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f341 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 77 55) = bselect (a (.virt 309)) (a (.virt 225)) (a (.virt 221)) := by
  have c2375 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.1
  have c2376 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.1
  have c2377 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.1
  have c2378 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2379 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2380 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_77_12 := arithEq_of_rows h (i := 12) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_12
  simp only [← c2375, ← c2376, ← c2377] at e_77_12
  have e_77_13 := arithEq_of_rows h (i := 13) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_13
  simp only [← c2378, ← c2379, ← c2380] at e_77_13
  have hr := e_77_13
  simp only [e_77_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f342 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 82 3) = bselect (a (.virt 309)) (a (.virt 233)) (a (.virt 229)) := by
  have c2381 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2382 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2383 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2384 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2385 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2386 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_77_14 := arithEq_of_rows h (i := 14) leafCircuit_row77 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_77_14
  simp only [← c2381, ← c2382, ← c2383] at e_77_14
  have e_82_0 := arithEq_of_rows h (i := 0) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_0
  simp only [← c2384, ← c2385, ← c2386] at e_82_0
  have hr := e_82_0
  simp only [e_77_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f343 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 82 11) = bselect (a (.virt 310)) (a (.wire 82 3)) (a (.wire 77 55)) := by
  have c2387 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2388 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2389 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2390 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2391 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2392 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_82_1 := arithEq_of_rows h (i := 1) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_1
  simp only [← c2387, ← c2388, ← c2389] at e_82_1
  have e_82_2 := arithEq_of_rows h (i := 2) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_2
  simp only [← c2390, ← c2391, ← c2392] at e_82_2
  have hr := e_82_2
  simp only [e_82_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f344 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 82 11) = a (.wire 77 23) := by
  have c2393 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2393

theorem leafCircuit_f345 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 82 19) = bselect (a (.virt 309)) (a (.virt 226)) (a (.virt 222)) := by
  have c2394 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2395 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2396 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2397 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2398 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2399 := (leafCircuit_copies74 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_82_3 := arithEq_of_rows h (i := 3) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_3
  simp only [← c2394, ← c2395, ← c2396] at e_82_3
  have e_82_4 := arithEq_of_rows h (i := 4) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_4
  simp only [← c2397, ← c2398, ← c2399] at e_82_4
  have hr := e_82_4
  simp only [e_82_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f346 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 82 27) = bselect (a (.virt 309)) (a (.virt 234)) (a (.virt 230)) := by
  have c2400 := (leafCircuit_copies75 a h).1
  have c2401 := (leafCircuit_copies75 a h).2.1
  have c2402 := (leafCircuit_copies75 a h).2.2.1
  have c2403 := (leafCircuit_copies75 a h).2.2.2.1
  have c2404 := (leafCircuit_copies75 a h).2.2.2.2.1
  have c2405 := (leafCircuit_copies75 a h).2.2.2.2.2.1
  have e_82_5 := arithEq_of_rows h (i := 5) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_5
  simp only [← c2400, ← c2401, ← c2402] at e_82_5
  have e_82_6 := arithEq_of_rows h (i := 6) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_6
  simp only [← c2403, ← c2404, ← c2405] at e_82_6
  have hr := e_82_6
  simp only [e_82_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f347 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 82 35) = bselect (a (.virt 310)) (a (.wire 82 27)) (a (.wire 82 19)) := by
  have c2406 := (leafCircuit_copies75 a h).2.2.2.2.2.2.1
  have c2407 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.1
  have c2408 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.1
  have c2409 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.1
  have c2410 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2411 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_82_7 := arithEq_of_rows h (i := 7) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_7
  simp only [← c2406, ← c2407, ← c2408] at e_82_7
  have e_82_8 := arithEq_of_rows h (i := 8) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_8
  simp only [← c2409, ← c2410, ← c2411] at e_82_8
  have hr := e_82_8
  simp only [e_82_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f348 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 82 35) = a (.wire 77 31) := by
  have c2412 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2412

theorem leafCircuit_f349 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 82 43) = bselect (a (.virt 309)) (a (.virt 227)) (a (.virt 223)) := by
  have c2413 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2414 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2415 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2416 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2417 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2418 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_82_9 := arithEq_of_rows h (i := 9) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_9
  simp only [← c2413, ← c2414, ← c2415] at e_82_9
  have e_82_10 := arithEq_of_rows h (i := 10) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_10
  simp only [← c2416, ← c2417, ← c2418] at e_82_10
  have hr := e_82_10
  simp only [e_82_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f350 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 82 51) = bselect (a (.virt 309)) (a (.virt 235)) (a (.virt 231)) := by
  have c2419 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2420 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2421 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2422 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2423 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2424 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_82_11 := arithEq_of_rows h (i := 11) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_11
  simp only [← c2419, ← c2420, ← c2421] at e_82_11
  have e_82_12 := arithEq_of_rows h (i := 12) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_12
  simp only [← c2422, ← c2423, ← c2424] at e_82_12
  have hr := e_82_12
  simp only [e_82_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f351 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 82 59) = bselect (a (.virt 310)) (a (.wire 82 51)) (a (.wire 82 43)) := by
  have c2425 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2426 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2427 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2428 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2429 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2430 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_82_13 := arithEq_of_rows h (i := 13) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_13
  simp only [← c2425, ← c2426, ← c2427] at e_82_13
  have e_82_14 := arithEq_of_rows h (i := 14) leafCircuit_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_14
  simp only [← c2428, ← c2429, ← c2430] at e_82_14
  have hr := e_82_14
  simp only [e_82_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f352 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 82 59) = a (.wire 77 39) := by
  have c2431 := (leafCircuit_copies75 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c2431

theorem leafCircuit_f353 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 83 7) = bselect (a (.virt 309)) (a (.virt 228)) (a (.virt 224)) := by
  have c2432 := (leafCircuit_copies76 a h).1
  have c2433 := (leafCircuit_copies76 a h).2.1
  have c2434 := (leafCircuit_copies76 a h).2.2.1
  have c2435 := (leafCircuit_copies76 a h).2.2.2.1
  have c2436 := (leafCircuit_copies76 a h).2.2.2.2.1
  have c2437 := (leafCircuit_copies76 a h).2.2.2.2.2.1
  have e_83_0 := arithEq_of_rows h (i := 0) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_0
  simp only [← c2432, ← c2433, ← c2434] at e_83_0
  have e_83_1 := arithEq_of_rows h (i := 1) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_1
  simp only [← c2435, ← c2436, ← c2437] at e_83_1
  have hr := e_83_1
  simp only [e_83_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f354 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 83 15) = bselect (a (.virt 309)) (a (.virt 236)) (a (.virt 232)) := by
  have c2438 := (leafCircuit_copies76 a h).2.2.2.2.2.2.1
  have c2439 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.1
  have c2440 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.1
  have c2441 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.1
  have c2442 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2443 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_83_2 := arithEq_of_rows h (i := 2) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_2
  simp only [← c2438, ← c2439, ← c2440] at e_83_2
  have e_83_3 := arithEq_of_rows h (i := 3) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_3
  simp only [← c2441, ← c2442, ← c2443] at e_83_3
  have hr := e_83_3
  simp only [e_83_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f355 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 83 23) = bselect (a (.virt 310)) (a (.wire 83 15)) (a (.wire 83 7)) := by
  have c2444 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2445 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2446 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2447 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2448 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2449 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_83_4 := arithEq_of_rows h (i := 4) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_4
  simp only [← c2444, ← c2445, ← c2446] at e_83_4
  have e_83_5 := arithEq_of_rows h (i := 5) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_5
  simp only [← c2447, ← c2448, ← c2449] at e_83_5
  have hr := e_83_5
  simp only [e_83_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f356 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 83 23) = a (.wire 77 47) := by
  have c2450 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2450

theorem leafCircuit_f357 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 86 12) = spongeHash perm [a (.virt 221), a (.virt 222), a (.virt 223), a (.virt 224), a (.virt 225), a (.virt 226), a (.virt 227), a (.virt 228), a (.virt 229), a (.virt 230), a (.virt 231), a (.virt 232), a (.virt 233), a (.virt 234), a (.virt 235), a (.virt 236)] 0 ∧ a (.wire 86 13) = spongeHash perm [a (.virt 221), a (.virt 222), a (.virt 223), a (.virt 224), a (.virt 225), a (.virt 226), a (.virt 227), a (.virt 228), a (.virt 229), a (.virt 230), a (.virt 231), a (.virt 232), a (.virt 233), a (.virt 234), a (.virt 235), a (.virt 236)] 1 ∧ a (.wire 86 14) = spongeHash perm [a (.virt 221), a (.virt 222), a (.virt 223), a (.virt 224), a (.virt 225), a (.virt 226), a (.virt 227), a (.virt 228), a (.virt 229), a (.virt 230), a (.virt 231), a (.virt 232), a (.virt 233), a (.virt 234), a (.virt 235), a (.virt 236)] 2 ∧ a (.wire 86 15) = spongeHash perm [a (.virt 221), a (.virt 222), a (.virt 223), a (.virt 224), a (.virt 225), a (.virt 226), a (.virt 227), a (.virt 228), a (.virt 229), a (.virt 230), a (.virt 231), a (.virt 232), a (.virt 233), a (.virt 234), a (.virt 235), a (.virt 236)] 3) := by
  have c2451 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2452 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2453 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2454 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2455 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2456 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2457 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2458 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2459 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2460 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2461 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2462 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2463 := (leafCircuit_copies76 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2464 := (leafCircuit_copies77 a h).1
  have c2465 := (leafCircuit_copies77 a h).2.1
  have c2466 := (leafCircuit_copies77 a h).2.2.1
  have c2467 := (leafCircuit_copies77 a h).2.2.2.1
  have c2468 := (leafCircuit_copies77 a h).2.2.2.2.1
  have c2469 := (leafCircuit_copies77 a h).2.2.2.2.2.1
  have c2470 := (leafCircuit_copies77 a h).2.2.2.2.2.2.1
  have c2471 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.1
  have c2472 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.1
  have c2473 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.1
  have c2474 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2475 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2476 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2477 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2478 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2479 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2480 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2481 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2482 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2483 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2484 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2485 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2486 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2487 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2488 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2489 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2490 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2491 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2492 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2493 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2494 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2495 := (leafCircuit_copies77 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2496 := (leafCircuit_copies78 a h).1
  have c2497 := (leafCircuit_copies78 a h).2.1
  have c2498 := (leafCircuit_copies78 a h).2.2.1
  have c2499 := (leafCircuit_copies78 a h).2.2.2.1
  have c2500 := (leafCircuit_copies78 a h).2.2.2.2.1
  have c2501 := (leafCircuit_copies78 a h).2.2.2.2.2.1
  have c2502 := (leafCircuit_copies78 a h).2.2.2.2.2.2.1
  have c2503 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.1
  have c2504 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.1
  have c2505 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.1
  have c2506 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2507 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2508 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2509 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2510 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2511 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2512 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2513 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_79_4 := arithEq_of_rows h (i := 4) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_4
  simp only [← c2463, ← c2464, k3, ← c2465] at e_79_4
  have e_79_5 := arithEq_of_rows h (i := 5) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_5
  simp only [← c2466, ← c2467, k3, ← c2468] at e_79_5
  have e_79_6 := arithEq_of_rows h (i := 6) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_6
  simp only [← c2469, ← c2470, k3, ← c2471] at e_79_6
  have e_79_7 := arithEq_of_rows h (i := 7) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_7
  simp only [← c2472, ← c2473, k3, ← c2474] at e_79_7
  have e_79_8 := arithEq_of_rows h (i := 8) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_8
  simp only [← c2475, ← c2476, k3, ← c2477] at e_79_8
  have e_79_9 := arithEq_of_rows h (i := 9) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_9
  simp only [← c2478, ← c2479, k3, ← c2480] at e_79_9
  have e_79_10 := arithEq_of_rows h (i := 10) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_10
  simp only [← c2481, ← c2482, k3, ← c2483] at e_79_10
  have e_79_11 := arithEq_of_rows h (i := 11) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_11
  simp only [← c2484, ← c2485, k3, ← c2486] at e_79_11
  have e_79_12 := arithEq_of_rows h (i := 12) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_12
  simp only [← c2499, ← c2500, k3, ← c2501, k3] at e_79_12
  have hin0 : poseidon2In a 84 = addBlock (fun _ => 0) [a (.virt 221), a (.virt 222), a (.virt 223), a (.virt 224), a (.virt 225), a (.virt 226), a (.virt 227), a (.virt 228)] :=
    poseidon2In_first c2451.symm c2452.symm c2453.symm c2454.symm c2455.symm c2456.symm c2457.symm c2458.symm (c2459.symm.trans k0) (c2460.symm.trans k0) (c2461.symm.trans k0) (c2462.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 84) rfl rfl hin0
  have hin1 : poseidon2In a 85 = addBlock (poseidon2Out a 84) [a (.virt 229), a (.virt 230), a (.virt 231), a (.virt 232), a (.virt 233), a (.virt 234), a (.virt 235), a (.virt 236)] :=
    poseidon2In_chain (by linear_combination -c2487 + e_79_4) (by linear_combination -c2488 + e_79_5) (by linear_combination -c2489 + e_79_6) (by linear_combination -c2490 + e_79_7) (by linear_combination -c2491 + e_79_8) (by linear_combination -c2492 + e_79_9) (by linear_combination -c2493 + e_79_10) (by linear_combination -c2494 + e_79_11) c2495.symm c2496.symm c2497.symm c2498.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 85) rfl rfl hin1
  have hin2 : poseidon2In a 86 = addBlock (poseidon2Out a 85) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c2502 + e_79_12) (c2503.symm.trans (add_zero _).symm) (c2504.symm.trans (add_zero _).symm) (c2505.symm.trans (add_zero _).symm) (c2506.symm.trans (add_zero _).symm) (c2507.symm.trans (add_zero _).symm) (c2508.symm.trans (add_zero _).symm) (c2509.symm.trans (add_zero _).symm) c2510.symm c2511.symm c2512.symm c2513.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 86) rfl rfl hin2
  have hpad : pad10 [a (.virt 221), a (.virt 222), a (.virt 223), a (.virt 224), a (.virt 225), a (.virt 226), a (.virt 227), a (.virt 228), a (.virt 229), a (.virt 230), a (.virt 231), a (.virt 232), a (.virt 233), a (.virt 234), a (.virt 235), a (.virt 236)] =
      [a (.virt 221), a (.virt 222), a (.virt 223), a (.virt 224), a (.virt 225), a (.virt 226), a (.virt 227), a (.virt 228)] ++ ([a (.virt 229), a (.virt 230), a (.virt 231), a (.virt 232), a (.virt 233), a (.virt 234), a (.virt 235), a (.virt 236)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f358 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 83 31) = bselect (a (.virt 25)) (a (.wire 86 12)) (a (.wire 77 23)) := by
  have c2514 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2515 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2516 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2517 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2518 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2519 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_83_6 := arithEq_of_rows h (i := 6) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_6
  simp only [← c2514, ← c2515, ← c2516] at e_83_6
  have e_83_7 := arithEq_of_rows h (i := 7) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_7
  simp only [← c2517, ← c2518, ← c2519] at e_83_7
  have hr := e_83_7
  simp only [e_83_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f359 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 83 39) = bselect (a (.virt 25)) (a (.wire 86 13)) (a (.wire 77 31)) := by
  have c2520 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2521 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2522 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2523 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2524 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2525 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_83_8 := arithEq_of_rows h (i := 8) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_8
  simp only [← c2520, ← c2521, ← c2522] at e_83_8
  have e_83_9 := arithEq_of_rows h (i := 9) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_9
  simp only [← c2523, ← c2524, ← c2525] at e_83_9
  have hr := e_83_9
  simp only [e_83_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f360 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 83 47) = bselect (a (.virt 25)) (a (.wire 86 14)) (a (.wire 77 39)) := by
  have c2526 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2527 := (leafCircuit_copies78 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2528 := (leafCircuit_copies79 a h).1
  have c2529 := (leafCircuit_copies79 a h).2.1
  have c2530 := (leafCircuit_copies79 a h).2.2.1
  have c2531 := (leafCircuit_copies79 a h).2.2.2.1
  have e_83_10 := arithEq_of_rows h (i := 10) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_10
  simp only [← c2526, ← c2527, ← c2528] at e_83_10
  have e_83_11 := arithEq_of_rows h (i := 11) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_11
  simp only [← c2529, ← c2530, ← c2531] at e_83_11
  have hr := e_83_11
  simp only [e_83_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f361 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 83 55) = bselect (a (.virt 25)) (a (.wire 86 15)) (a (.wire 77 47)) := by
  have c2532 := (leafCircuit_copies79 a h).2.2.2.2.1
  have c2533 := (leafCircuit_copies79 a h).2.2.2.2.2.1
  have c2534 := (leafCircuit_copies79 a h).2.2.2.2.2.2.1
  have c2535 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.1
  have c2536 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.1
  have c2537 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.1
  have e_83_12 := arithEq_of_rows h (i := 12) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_12
  simp only [← c2532, ← c2533, ← c2534] at e_83_12
  have e_83_13 := arithEq_of_rows h (i := 13) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_13
  simp only [← c2535, ← c2536, ← c2537] at e_83_13
  have hr := e_83_13
  simp only [e_83_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f362 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 87 3) = bselect (a (.virt 311)) (a (.virt 241)) (a (.virt 237)) := by
  have c2538 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2539 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2540 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2541 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2542 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2543 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_83_14 := arithEq_of_rows h (i := 14) leafCircuit_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_14
  simp only [← c2538, ← c2539, ← c2540] at e_83_14
  have e_87_0 := arithEq_of_rows h (i := 0) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_0
  simp only [← c2541, ← c2542, ← c2543] at e_87_0
  have hr := e_87_0
  simp only [e_83_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f363 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 87 11) = bselect (a (.virt 311)) (a (.virt 249)) (a (.virt 245)) := by
  have c2544 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2545 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2546 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2547 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2548 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2549 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_1 := arithEq_of_rows h (i := 1) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_1
  simp only [← c2544, ← c2545, ← c2546] at e_87_1
  have e_87_2 := arithEq_of_rows h (i := 2) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_2
  simp only [← c2547, ← c2548, ← c2549] at e_87_2
  have hr := e_87_2
  simp only [e_87_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f364 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 87 19) = bselect (a (.virt 312)) (a (.wire 87 11)) (a (.wire 87 3)) := by
  have c2550 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2551 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2552 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2553 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2554 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2555 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_3 := arithEq_of_rows h (i := 3) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_3
  simp only [← c2550, ← c2551, ← c2552] at e_87_3
  have e_87_4 := arithEq_of_rows h (i := 4) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_4
  simp only [← c2553, ← c2554, ← c2555] at e_87_4
  have hr := e_87_4
  simp only [e_87_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f365 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 87 19) = a (.wire 83 31) := by
  have c2556 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2556

theorem leafCircuit_f366 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 87 27) = bselect (a (.virt 311)) (a (.virt 242)) (a (.virt 238)) := by
  have c2557 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2558 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2559 := (leafCircuit_copies79 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2560 := (leafCircuit_copies80 a h).1
  have c2561 := (leafCircuit_copies80 a h).2.1
  have c2562 := (leafCircuit_copies80 a h).2.2.1
  have e_87_5 := arithEq_of_rows h (i := 5) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_5
  simp only [← c2557, ← c2558, ← c2559] at e_87_5
  have e_87_6 := arithEq_of_rows h (i := 6) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_6
  simp only [← c2560, ← c2561, ← c2562] at e_87_6
  have hr := e_87_6
  simp only [e_87_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f367 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 87 35) = bselect (a (.virt 311)) (a (.virt 250)) (a (.virt 246)) := by
  have c2563 := (leafCircuit_copies80 a h).2.2.2.1
  have c2564 := (leafCircuit_copies80 a h).2.2.2.2.1
  have c2565 := (leafCircuit_copies80 a h).2.2.2.2.2.1
  have c2566 := (leafCircuit_copies80 a h).2.2.2.2.2.2.1
  have c2567 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.1
  have c2568 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.1
  have e_87_7 := arithEq_of_rows h (i := 7) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_7
  simp only [← c2563, ← c2564, ← c2565] at e_87_7
  have e_87_8 := arithEq_of_rows h (i := 8) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_8
  simp only [← c2566, ← c2567, ← c2568] at e_87_8
  have hr := e_87_8
  simp only [e_87_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f368 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 87 43) = bselect (a (.virt 312)) (a (.wire 87 35)) (a (.wire 87 27)) := by
  have c2569 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.1
  have c2570 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2571 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2572 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2573 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2574 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_9 := arithEq_of_rows h (i := 9) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_9
  simp only [← c2569, ← c2570, ← c2571] at e_87_9
  have e_87_10 := arithEq_of_rows h (i := 10) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_10
  simp only [← c2572, ← c2573, ← c2574] at e_87_10
  have hr := e_87_10
  simp only [e_87_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f369 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 87 43) = a (.wire 83 39) := by
  have c2575 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2575

theorem leafCircuit_f370 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 87 51) = bselect (a (.virt 311)) (a (.virt 243)) (a (.virt 239)) := by
  have c2576 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2577 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2578 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2579 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2580 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2581 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_11 := arithEq_of_rows h (i := 11) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_11
  simp only [← c2576, ← c2577, ← c2578] at e_87_11
  have e_87_12 := arithEq_of_rows h (i := 12) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_12
  simp only [← c2579, ← c2580, ← c2581] at e_87_12
  have hr := e_87_12
  simp only [e_87_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f371 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 87 59) = bselect (a (.virt 311)) (a (.virt 251)) (a (.virt 247)) := by
  have c2582 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2583 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2584 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2585 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2586 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2587 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_13 := arithEq_of_rows h (i := 13) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_13
  simp only [← c2582, ← c2583, ← c2584] at e_87_13
  have e_87_14 := arithEq_of_rows h (i := 14) leafCircuit_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_14
  simp only [← c2585, ← c2586, ← c2587] at e_87_14
  have hr := e_87_14
  simp only [e_87_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f372 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 88 7) = bselect (a (.virt 312)) (a (.wire 87 59)) (a (.wire 87 51)) := by
  have c2588 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2589 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2590 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2591 := (leafCircuit_copies80 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2592 := (leafCircuit_copies81 a h).1
  have c2593 := (leafCircuit_copies81 a h).2.1
  have e_88_0 := arithEq_of_rows h (i := 0) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_0
  simp only [← c2588, ← c2589, ← c2590] at e_88_0
  have e_88_1 := arithEq_of_rows h (i := 1) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_1
  simp only [← c2591, ← c2592, ← c2593] at e_88_1
  have hr := e_88_1
  simp only [e_88_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f373 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 88 7) = a (.wire 83 47) := by
  have c2594 := (leafCircuit_copies81 a h).2.2.1
  exact c2594

theorem leafCircuit_f374 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 88 15) = bselect (a (.virt 311)) (a (.virt 244)) (a (.virt 240)) := by
  have c2595 := (leafCircuit_copies81 a h).2.2.2.1
  have c2596 := (leafCircuit_copies81 a h).2.2.2.2.1
  have c2597 := (leafCircuit_copies81 a h).2.2.2.2.2.1
  have c2598 := (leafCircuit_copies81 a h).2.2.2.2.2.2.1
  have c2599 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.1
  have c2600 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.1
  have e_88_2 := arithEq_of_rows h (i := 2) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_2
  simp only [← c2595, ← c2596, ← c2597] at e_88_2
  have e_88_3 := arithEq_of_rows h (i := 3) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_3
  simp only [← c2598, ← c2599, ← c2600] at e_88_3
  have hr := e_88_3
  simp only [e_88_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f375 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 88 23) = bselect (a (.virt 311)) (a (.virt 252)) (a (.virt 248)) := by
  have c2601 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.1
  have c2602 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2603 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2604 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2605 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2606 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_88_4 := arithEq_of_rows h (i := 4) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_4
  simp only [← c2601, ← c2602, ← c2603] at e_88_4
  have e_88_5 := arithEq_of_rows h (i := 5) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_5
  simp only [← c2604, ← c2605, ← c2606] at e_88_5
  have hr := e_88_5
  simp only [e_88_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f376 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 88 31) = bselect (a (.virt 312)) (a (.wire 88 23)) (a (.wire 88 15)) := by
  have c2607 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2608 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2609 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2610 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2611 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2612 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_88_6 := arithEq_of_rows h (i := 6) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_6
  simp only [← c2607, ← c2608, ← c2609] at e_88_6
  have e_88_7 := arithEq_of_rows h (i := 7) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_7
  simp only [← c2610, ← c2611, ← c2612] at e_88_7
  have hr := e_88_7
  simp only [e_88_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f377 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 88 31) = a (.wire 83 55) := by
  have c2613 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2613

theorem leafCircuit_f378 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 92 12) = spongeHash perm [a (.virt 237), a (.virt 238), a (.virt 239), a (.virt 240), a (.virt 241), a (.virt 242), a (.virt 243), a (.virt 244), a (.virt 245), a (.virt 246), a (.virt 247), a (.virt 248), a (.virt 249), a (.virt 250), a (.virt 251), a (.virt 252)] 0 ∧ a (.wire 92 13) = spongeHash perm [a (.virt 237), a (.virt 238), a (.virt 239), a (.virt 240), a (.virt 241), a (.virt 242), a (.virt 243), a (.virt 244), a (.virt 245), a (.virt 246), a (.virt 247), a (.virt 248), a (.virt 249), a (.virt 250), a (.virt 251), a (.virt 252)] 1 ∧ a (.wire 92 14) = spongeHash perm [a (.virt 237), a (.virt 238), a (.virt 239), a (.virt 240), a (.virt 241), a (.virt 242), a (.virt 243), a (.virt 244), a (.virt 245), a (.virt 246), a (.virt 247), a (.virt 248), a (.virt 249), a (.virt 250), a (.virt 251), a (.virt 252)] 2 ∧ a (.wire 92 15) = spongeHash perm [a (.virt 237), a (.virt 238), a (.virt 239), a (.virt 240), a (.virt 241), a (.virt 242), a (.virt 243), a (.virt 244), a (.virt 245), a (.virt 246), a (.virt 247), a (.virt 248), a (.virt 249), a (.virt 250), a (.virt 251), a (.virt 252)] 3) := by
  have c2614 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2615 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2616 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2617 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2618 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2619 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2620 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2621 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2622 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2623 := (leafCircuit_copies81 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2624 := (leafCircuit_copies82 a h).1
  have c2625 := (leafCircuit_copies82 a h).2.1
  have c2626 := (leafCircuit_copies82 a h).2.2.1
  have c2627 := (leafCircuit_copies82 a h).2.2.2.1
  have c2628 := (leafCircuit_copies82 a h).2.2.2.2.1
  have c2629 := (leafCircuit_copies82 a h).2.2.2.2.2.1
  have c2630 := (leafCircuit_copies82 a h).2.2.2.2.2.2.1
  have c2631 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.1
  have c2632 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.1
  have c2633 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.1
  have c2634 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2635 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2636 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2637 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2638 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2639 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2640 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2641 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2642 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2643 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2644 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2645 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2646 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2647 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2648 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2649 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2650 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2651 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2652 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2653 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2654 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2655 := (leafCircuit_copies82 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2656 := (leafCircuit_copies83 a h).1
  have c2657 := (leafCircuit_copies83 a h).2.1
  have c2658 := (leafCircuit_copies83 a h).2.2.1
  have c2659 := (leafCircuit_copies83 a h).2.2.2.1
  have c2660 := (leafCircuit_copies83 a h).2.2.2.2.1
  have c2661 := (leafCircuit_copies83 a h).2.2.2.2.2.1
  have c2662 := (leafCircuit_copies83 a h).2.2.2.2.2.2.1
  have c2663 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.1
  have c2664 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.1
  have c2665 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.1
  have c2666 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2667 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2668 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2669 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2670 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2671 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2672 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2673 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2674 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2675 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2676 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_79_13 := arithEq_of_rows h (i := 13) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_13
  simp only [← c2626, ← c2627, k3, ← c2628] at e_79_13
  have e_79_14 := arithEq_of_rows h (i := 14) leafCircuit_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_14
  simp only [← c2629, ← c2630, k3, ← c2631] at e_79_14
  have e_90_0 := arithEq_of_rows h (i := 0) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_0
  simp only [← c2632, ← c2633, k3, ← c2634] at e_90_0
  have e_90_1 := arithEq_of_rows h (i := 1) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_1
  simp only [← c2635, ← c2636, k3, ← c2637] at e_90_1
  have e_90_2 := arithEq_of_rows h (i := 2) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_2
  simp only [← c2638, ← c2639, k3, ← c2640] at e_90_2
  have e_90_3 := arithEq_of_rows h (i := 3) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_3
  simp only [← c2641, ← c2642, k3, ← c2643] at e_90_3
  have e_90_4 := arithEq_of_rows h (i := 4) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_4
  simp only [← c2644, ← c2645, k3, ← c2646] at e_90_4
  have e_90_5 := arithEq_of_rows h (i := 5) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_5
  simp only [← c2647, ← c2648, k3, ← c2649] at e_90_5
  have e_90_6 := arithEq_of_rows h (i := 6) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_6
  simp only [← c2662, ← c2663, k3, ← c2664, k3] at e_90_6
  have hin0 : poseidon2In a 89 = addBlock (fun _ => 0) [a (.virt 237), a (.virt 238), a (.virt 239), a (.virt 240), a (.virt 241), a (.virt 242), a (.virt 243), a (.virt 244)] :=
    poseidon2In_first c2614.symm c2615.symm c2616.symm c2617.symm c2618.symm c2619.symm c2620.symm c2621.symm (c2622.symm.trans k0) (c2623.symm.trans k0) (c2624.symm.trans k0) (c2625.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 89) rfl rfl hin0
  have hin1 : poseidon2In a 91 = addBlock (poseidon2Out a 89) [a (.virt 245), a (.virt 246), a (.virt 247), a (.virt 248), a (.virt 249), a (.virt 250), a (.virt 251), a (.virt 252)] :=
    poseidon2In_chain (by linear_combination -c2650 + e_79_13) (by linear_combination -c2651 + e_79_14) (by linear_combination -c2652 + e_90_0) (by linear_combination -c2653 + e_90_1) (by linear_combination -c2654 + e_90_2) (by linear_combination -c2655 + e_90_3) (by linear_combination -c2656 + e_90_4) (by linear_combination -c2657 + e_90_5) c2658.symm c2659.symm c2660.symm c2661.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 91) rfl rfl hin1
  have hin2 : poseidon2In a 92 = addBlock (poseidon2Out a 91) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c2665 + e_90_6) (c2666.symm.trans (add_zero _).symm) (c2667.symm.trans (add_zero _).symm) (c2668.symm.trans (add_zero _).symm) (c2669.symm.trans (add_zero _).symm) (c2670.symm.trans (add_zero _).symm) (c2671.symm.trans (add_zero _).symm) (c2672.symm.trans (add_zero _).symm) c2673.symm c2674.symm c2675.symm c2676.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 92) rfl rfl hin2
  have hpad : pad10 [a (.virt 237), a (.virt 238), a (.virt 239), a (.virt 240), a (.virt 241), a (.virt 242), a (.virt 243), a (.virt 244), a (.virt 245), a (.virt 246), a (.virt 247), a (.virt 248), a (.virt 249), a (.virt 250), a (.virt 251), a (.virt 252)] =
      [a (.virt 237), a (.virt 238), a (.virt 239), a (.virt 240), a (.virt 241), a (.virt 242), a (.virt 243), a (.virt 244)] ++ ([a (.virt 245), a (.virt 246), a (.virt 247), a (.virt 248), a (.virt 249), a (.virt 250), a (.virt 251), a (.virt 252)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f379 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 88 39) = bselect (a (.virt 26)) (a (.wire 92 12)) (a (.wire 83 31)) := by
  have c2677 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2678 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2679 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2680 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2681 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2682 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_88_8 := arithEq_of_rows h (i := 8) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_8
  simp only [← c2677, ← c2678, ← c2679] at e_88_8
  have e_88_9 := arithEq_of_rows h (i := 9) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_9
  simp only [← c2680, ← c2681, ← c2682] at e_88_9
  have hr := e_88_9
  simp only [e_88_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f380 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 88 47) = bselect (a (.virt 26)) (a (.wire 92 13)) (a (.wire 83 39)) := by
  have c2683 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2684 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2685 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2686 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2687 := (leafCircuit_copies83 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2688 := (leafCircuit_copies84 a h).1
  have e_88_10 := arithEq_of_rows h (i := 10) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_10
  simp only [← c2683, ← c2684, ← c2685] at e_88_10
  have e_88_11 := arithEq_of_rows h (i := 11) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_11
  simp only [← c2686, ← c2687, ← c2688] at e_88_11
  have hr := e_88_11
  simp only [e_88_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f381 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 88 55) = bselect (a (.virt 26)) (a (.wire 92 14)) (a (.wire 83 47)) := by
  have c2689 := (leafCircuit_copies84 a h).2.1
  have c2690 := (leafCircuit_copies84 a h).2.2.1
  have c2691 := (leafCircuit_copies84 a h).2.2.2.1
  have c2692 := (leafCircuit_copies84 a h).2.2.2.2.1
  have c2693 := (leafCircuit_copies84 a h).2.2.2.2.2.1
  have c2694 := (leafCircuit_copies84 a h).2.2.2.2.2.2.1
  have e_88_12 := arithEq_of_rows h (i := 12) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_12
  simp only [← c2689, ← c2690, ← c2691] at e_88_12
  have e_88_13 := arithEq_of_rows h (i := 13) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_13
  simp only [← c2692, ← c2693, ← c2694] at e_88_13
  have hr := e_88_13
  simp only [e_88_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f382 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 93 3) = bselect (a (.virt 26)) (a (.wire 92 15)) (a (.wire 83 55)) := by
  have c2695 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.1
  have c2696 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.1
  have c2697 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.1
  have c2698 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2699 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2700 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_88_14 := arithEq_of_rows h (i := 14) leafCircuit_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_14
  simp only [← c2695, ← c2696, ← c2697] at e_88_14
  have e_93_0 := arithEq_of_rows h (i := 0) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_0
  simp only [← c2698, ← c2699, ← c2700] at e_93_0
  have hr := e_93_0
  simp only [e_88_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f383 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 93 11) = bselect (a (.virt 313)) (a (.virt 257)) (a (.virt 253)) := by
  have c2701 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2702 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2703 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2704 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2705 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2706 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_1 := arithEq_of_rows h (i := 1) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_1
  simp only [← c2701, ← c2702, ← c2703] at e_93_1
  have e_93_2 := arithEq_of_rows h (i := 2) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_2
  simp only [← c2704, ← c2705, ← c2706] at e_93_2
  have hr := e_93_2
  simp only [e_93_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f384 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 93 19) = bselect (a (.virt 313)) (a (.virt 265)) (a (.virt 261)) := by
  have c2707 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2708 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2709 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2710 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2711 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2712 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_3 := arithEq_of_rows h (i := 3) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_3
  simp only [← c2707, ← c2708, ← c2709] at e_93_3
  have e_93_4 := arithEq_of_rows h (i := 4) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_4
  simp only [← c2710, ← c2711, ← c2712] at e_93_4
  have hr := e_93_4
  simp only [e_93_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f385 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 93 27) = bselect (a (.virt 314)) (a (.wire 93 19)) (a (.wire 93 11)) := by
  have c2713 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2714 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2715 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2716 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2717 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2718 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_5 := arithEq_of_rows h (i := 5) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_5
  simp only [← c2713, ← c2714, ← c2715] at e_93_5
  have e_93_6 := arithEq_of_rows h (i := 6) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_6
  simp only [← c2716, ← c2717, ← c2718] at e_93_6
  have hr := e_93_6
  simp only [e_93_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f386 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 93 27) = a (.wire 88 39) := by
  have c2719 := (leafCircuit_copies84 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c2719

theorem leafCircuit_f387 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 93 35) = bselect (a (.virt 313)) (a (.virt 258)) (a (.virt 254)) := by
  have c2720 := (leafCircuit_copies85 a h).1
  have c2721 := (leafCircuit_copies85 a h).2.1
  have c2722 := (leafCircuit_copies85 a h).2.2.1
  have c2723 := (leafCircuit_copies85 a h).2.2.2.1
  have c2724 := (leafCircuit_copies85 a h).2.2.2.2.1
  have c2725 := (leafCircuit_copies85 a h).2.2.2.2.2.1
  have e_93_7 := arithEq_of_rows h (i := 7) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_7
  simp only [← c2720, ← c2721, ← c2722] at e_93_7
  have e_93_8 := arithEq_of_rows h (i := 8) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_8
  simp only [← c2723, ← c2724, ← c2725] at e_93_8
  have hr := e_93_8
  simp only [e_93_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f388 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 93 43) = bselect (a (.virt 313)) (a (.virt 266)) (a (.virt 262)) := by
  have c2726 := (leafCircuit_copies85 a h).2.2.2.2.2.2.1
  have c2727 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.1
  have c2728 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.1
  have c2729 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.1
  have c2730 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2731 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_9 := arithEq_of_rows h (i := 9) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_9
  simp only [← c2726, ← c2727, ← c2728] at e_93_9
  have e_93_10 := arithEq_of_rows h (i := 10) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_10
  simp only [← c2729, ← c2730, ← c2731] at e_93_10
  have hr := e_93_10
  simp only [e_93_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f389 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 93 51) = bselect (a (.virt 314)) (a (.wire 93 43)) (a (.wire 93 35)) := by
  have c2732 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2733 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2734 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2735 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2736 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2737 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_11 := arithEq_of_rows h (i := 11) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_11
  simp only [← c2732, ← c2733, ← c2734] at e_93_11
  have e_93_12 := arithEq_of_rows h (i := 12) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_12
  simp only [← c2735, ← c2736, ← c2737] at e_93_12
  have hr := e_93_12
  simp only [e_93_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f390 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 93 51) = a (.wire 88 47) := by
  have c2738 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2738

theorem leafCircuit_f391 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 93 59) = bselect (a (.virt 313)) (a (.virt 259)) (a (.virt 255)) := by
  have c2739 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2740 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2741 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2742 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2743 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2744 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_13 := arithEq_of_rows h (i := 13) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_13
  simp only [← c2739, ← c2740, ← c2741] at e_93_13
  have e_93_14 := arithEq_of_rows h (i := 14) leafCircuit_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_14
  simp only [← c2742, ← c2743, ← c2744] at e_93_14
  have hr := e_93_14
  simp only [e_93_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f392 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 94 7) = bselect (a (.virt 313)) (a (.virt 267)) (a (.virt 263)) := by
  have c2745 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2746 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2747 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2748 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2749 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2750 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_94_0 := arithEq_of_rows h (i := 0) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_0
  simp only [← c2745, ← c2746, ← c2747] at e_94_0
  have e_94_1 := arithEq_of_rows h (i := 1) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_1
  simp only [← c2748, ← c2749, ← c2750] at e_94_1
  have hr := e_94_1
  simp only [e_94_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f393 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 94 15) = bselect (a (.virt 314)) (a (.wire 94 7)) (a (.wire 93 59)) := by
  have c2751 := (leafCircuit_copies85 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2752 := (leafCircuit_copies86 a h).1
  have c2753 := (leafCircuit_copies86 a h).2.1
  have c2754 := (leafCircuit_copies86 a h).2.2.1
  have c2755 := (leafCircuit_copies86 a h).2.2.2.1
  have c2756 := (leafCircuit_copies86 a h).2.2.2.2.1
  have e_94_2 := arithEq_of_rows h (i := 2) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_2
  simp only [← c2751, ← c2752, ← c2753] at e_94_2
  have e_94_3 := arithEq_of_rows h (i := 3) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_3
  simp only [← c2754, ← c2755, ← c2756] at e_94_3
  have hr := e_94_3
  simp only [e_94_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f394 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 94 15) = a (.wire 88 55) := by
  have c2757 := (leafCircuit_copies86 a h).2.2.2.2.2.1
  exact c2757

theorem leafCircuit_f395 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 94 23) = bselect (a (.virt 313)) (a (.virt 260)) (a (.virt 256)) := by
  have c2758 := (leafCircuit_copies86 a h).2.2.2.2.2.2.1
  have c2759 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.1
  have c2760 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.1
  have c2761 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.1
  have c2762 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2763 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_94_4 := arithEq_of_rows h (i := 4) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_4
  simp only [← c2758, ← c2759, ← c2760] at e_94_4
  have e_94_5 := arithEq_of_rows h (i := 5) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_5
  simp only [← c2761, ← c2762, ← c2763] at e_94_5
  have hr := e_94_5
  simp only [e_94_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f396 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 94 31) = bselect (a (.virt 313)) (a (.virt 268)) (a (.virt 264)) := by
  have c2764 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2765 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2766 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2767 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2768 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2769 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_94_6 := arithEq_of_rows h (i := 6) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_6
  simp only [← c2764, ← c2765, ← c2766] at e_94_6
  have e_94_7 := arithEq_of_rows h (i := 7) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_7
  simp only [← c2767, ← c2768, ← c2769] at e_94_7
  have hr := e_94_7
  simp only [e_94_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f397 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 94 39) = bselect (a (.virt 314)) (a (.wire 94 31)) (a (.wire 94 23)) := by
  have c2770 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2771 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2772 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2773 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2774 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2775 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_94_8 := arithEq_of_rows h (i := 8) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_8
  simp only [← c2770, ← c2771, ← c2772] at e_94_8
  have e_94_9 := arithEq_of_rows h (i := 9) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_9
  simp only [← c2773, ← c2774, ← c2775] at e_94_9
  have hr := e_94_9
  simp only [e_94_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f398 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 94 39) = a (.wire 93 3) := by
  have c2776 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2776

theorem leafCircuit_f399 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 98 12) = spongeHash perm [a (.virt 253), a (.virt 254), a (.virt 255), a (.virt 256), a (.virt 257), a (.virt 258), a (.virt 259), a (.virt 260), a (.virt 261), a (.virt 262), a (.virt 263), a (.virt 264), a (.virt 265), a (.virt 266), a (.virt 267), a (.virt 268)] 0 ∧ a (.wire 98 13) = spongeHash perm [a (.virt 253), a (.virt 254), a (.virt 255), a (.virt 256), a (.virt 257), a (.virt 258), a (.virt 259), a (.virt 260), a (.virt 261), a (.virt 262), a (.virt 263), a (.virt 264), a (.virt 265), a (.virt 266), a (.virt 267), a (.virt 268)] 1 ∧ a (.wire 98 14) = spongeHash perm [a (.virt 253), a (.virt 254), a (.virt 255), a (.virt 256), a (.virt 257), a (.virt 258), a (.virt 259), a (.virt 260), a (.virt 261), a (.virt 262), a (.virt 263), a (.virt 264), a (.virt 265), a (.virt 266), a (.virt 267), a (.virt 268)] 2 ∧ a (.wire 98 15) = spongeHash perm [a (.virt 253), a (.virt 254), a (.virt 255), a (.virt 256), a (.virt 257), a (.virt 258), a (.virt 259), a (.virt 260), a (.virt 261), a (.virt 262), a (.virt 263), a (.virt 264), a (.virt 265), a (.virt 266), a (.virt 267), a (.virt 268)] 3) := by
  have c2777 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2778 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2779 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2780 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2781 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2782 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2783 := (leafCircuit_copies86 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2784 := (leafCircuit_copies87 a h).1
  have c2785 := (leafCircuit_copies87 a h).2.1
  have c2786 := (leafCircuit_copies87 a h).2.2.1
  have c2787 := (leafCircuit_copies87 a h).2.2.2.1
  have c2788 := (leafCircuit_copies87 a h).2.2.2.2.1
  have c2789 := (leafCircuit_copies87 a h).2.2.2.2.2.1
  have c2790 := (leafCircuit_copies87 a h).2.2.2.2.2.2.1
  have c2791 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.1
  have c2792 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.1
  have c2793 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.1
  have c2794 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2795 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2796 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2797 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2798 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2799 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2800 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2801 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2802 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2803 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2804 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2805 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2806 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2807 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2808 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2809 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2810 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2811 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2812 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2813 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2814 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2815 := (leafCircuit_copies87 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2816 := (leafCircuit_copies88 a h).1
  have c2817 := (leafCircuit_copies88 a h).2.1
  have c2818 := (leafCircuit_copies88 a h).2.2.1
  have c2819 := (leafCircuit_copies88 a h).2.2.2.1
  have c2820 := (leafCircuit_copies88 a h).2.2.2.2.1
  have c2821 := (leafCircuit_copies88 a h).2.2.2.2.2.1
  have c2822 := (leafCircuit_copies88 a h).2.2.2.2.2.2.1
  have c2823 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.1
  have c2824 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.1
  have c2825 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.1
  have c2826 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2827 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2828 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2829 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2830 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2831 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2832 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2833 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2834 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2835 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2836 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2837 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2838 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2839 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_90_7 := arithEq_of_rows h (i := 7) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_7
  simp only [← c2789, ← c2790, k3, ← c2791] at e_90_7
  have e_90_8 := arithEq_of_rows h (i := 8) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_8
  simp only [← c2792, ← c2793, k3, ← c2794] at e_90_8
  have e_90_9 := arithEq_of_rows h (i := 9) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_9
  simp only [← c2795, ← c2796, k3, ← c2797] at e_90_9
  have e_90_10 := arithEq_of_rows h (i := 10) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_10
  simp only [← c2798, ← c2799, k3, ← c2800] at e_90_10
  have e_90_11 := arithEq_of_rows h (i := 11) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_11
  simp only [← c2801, ← c2802, k3, ← c2803] at e_90_11
  have e_90_12 := arithEq_of_rows h (i := 12) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_12
  simp only [← c2804, ← c2805, k3, ← c2806] at e_90_12
  have e_90_13 := arithEq_of_rows h (i := 13) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_13
  simp only [← c2807, ← c2808, k3, ← c2809] at e_90_13
  have e_90_14 := arithEq_of_rows h (i := 14) leafCircuit_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_14
  simp only [← c2810, ← c2811, k3, ← c2812] at e_90_14
  have e_97_0 := arithEq_of_rows h (i := 0) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_0
  simp only [← c2825, ← c2826, k3, ← c2827, k3] at e_97_0
  have hin0 : poseidon2In a 95 = addBlock (fun _ => 0) [a (.virt 253), a (.virt 254), a (.virt 255), a (.virt 256), a (.virt 257), a (.virt 258), a (.virt 259), a (.virt 260)] :=
    poseidon2In_first c2777.symm c2778.symm c2779.symm c2780.symm c2781.symm c2782.symm c2783.symm c2784.symm (c2785.symm.trans k0) (c2786.symm.trans k0) (c2787.symm.trans k0) (c2788.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 95) rfl rfl hin0
  have hin1 : poseidon2In a 96 = addBlock (poseidon2Out a 95) [a (.virt 261), a (.virt 262), a (.virt 263), a (.virt 264), a (.virt 265), a (.virt 266), a (.virt 267), a (.virt 268)] :=
    poseidon2In_chain (by linear_combination -c2813 + e_90_7) (by linear_combination -c2814 + e_90_8) (by linear_combination -c2815 + e_90_9) (by linear_combination -c2816 + e_90_10) (by linear_combination -c2817 + e_90_11) (by linear_combination -c2818 + e_90_12) (by linear_combination -c2819 + e_90_13) (by linear_combination -c2820 + e_90_14) c2821.symm c2822.symm c2823.symm c2824.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 96) rfl rfl hin1
  have hin2 : poseidon2In a 98 = addBlock (poseidon2Out a 96) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c2828 + e_97_0) (c2829.symm.trans (add_zero _).symm) (c2830.symm.trans (add_zero _).symm) (c2831.symm.trans (add_zero _).symm) (c2832.symm.trans (add_zero _).symm) (c2833.symm.trans (add_zero _).symm) (c2834.symm.trans (add_zero _).symm) (c2835.symm.trans (add_zero _).symm) c2836.symm c2837.symm c2838.symm c2839.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 98) rfl rfl hin2
  have hpad : pad10 [a (.virt 253), a (.virt 254), a (.virt 255), a (.virt 256), a (.virt 257), a (.virt 258), a (.virt 259), a (.virt 260), a (.virt 261), a (.virt 262), a (.virt 263), a (.virt 264), a (.virt 265), a (.virt 266), a (.virt 267), a (.virt 268)] =
      [a (.virt 253), a (.virt 254), a (.virt 255), a (.virt 256), a (.virt 257), a (.virt 258), a (.virt 259), a (.virt 260)] ++ ([a (.virt 261), a (.virt 262), a (.virt 263), a (.virt 264), a (.virt 265), a (.virt 266), a (.virt 267), a (.virt 268)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f400 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 94 47) = bselect (a (.virt 27)) (a (.wire 98 12)) (a (.wire 88 39)) := by
  have c2840 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2841 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2842 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2843 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2844 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2845 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_94_10 := arithEq_of_rows h (i := 10) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_10
  simp only [← c2840, ← c2841, ← c2842] at e_94_10
  have e_94_11 := arithEq_of_rows h (i := 11) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_11
  simp only [← c2843, ← c2844, ← c2845] at e_94_11
  have hr := e_94_11
  simp only [e_94_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f401 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 94 55) = bselect (a (.virt 27)) (a (.wire 98 13)) (a (.wire 88 47)) := by
  have c2846 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2847 := (leafCircuit_copies88 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2848 := (leafCircuit_copies89 a h).1
  have c2849 := (leafCircuit_copies89 a h).2.1
  have c2850 := (leafCircuit_copies89 a h).2.2.1
  have c2851 := (leafCircuit_copies89 a h).2.2.2.1
  have e_94_12 := arithEq_of_rows h (i := 12) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_12
  simp only [← c2846, ← c2847, ← c2848] at e_94_12
  have e_94_13 := arithEq_of_rows h (i := 13) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_13
  simp only [← c2849, ← c2850, ← c2851] at e_94_13
  have hr := e_94_13
  simp only [e_94_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f402 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 99 3) = bselect (a (.virt 27)) (a (.wire 98 14)) (a (.wire 88 55)) := by
  have c2852 := (leafCircuit_copies89 a h).2.2.2.2.1
  have c2853 := (leafCircuit_copies89 a h).2.2.2.2.2.1
  have c2854 := (leafCircuit_copies89 a h).2.2.2.2.2.2.1
  have c2855 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.1
  have c2856 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.1
  have c2857 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.1
  have e_94_14 := arithEq_of_rows h (i := 14) leafCircuit_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_14
  simp only [← c2852, ← c2853, ← c2854] at e_94_14
  have e_99_0 := arithEq_of_rows h (i := 0) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_0
  simp only [← c2855, ← c2856, ← c2857] at e_99_0
  have hr := e_99_0
  simp only [e_94_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f403 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 99 11) = bselect (a (.virt 27)) (a (.wire 98 15)) (a (.wire 93 3)) := by
  have c2858 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2859 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2860 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2861 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2862 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2863 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_1 := arithEq_of_rows h (i := 1) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_1
  simp only [← c2858, ← c2859, ← c2860] at e_99_1
  have e_99_2 := arithEq_of_rows h (i := 2) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_2
  simp only [← c2861, ← c2862, ← c2863] at e_99_2
  have hr := e_99_2
  simp only [e_99_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f404 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 99 19) = bselect (a (.virt 315)) (a (.virt 273)) (a (.virt 269)) := by
  have c2864 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2865 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2866 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2867 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2868 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2869 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_3 := arithEq_of_rows h (i := 3) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_3
  simp only [← c2864, ← c2865, ← c2866] at e_99_3
  have e_99_4 := arithEq_of_rows h (i := 4) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_4
  simp only [← c2867, ← c2868, ← c2869] at e_99_4
  have hr := e_99_4
  simp only [e_99_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f405 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 99 27) = bselect (a (.virt 315)) (a (.virt 281)) (a (.virt 277)) := by
  have c2870 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2871 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2872 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2873 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2874 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2875 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_5 := arithEq_of_rows h (i := 5) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_5
  simp only [← c2870, ← c2871, ← c2872] at e_99_5
  have e_99_6 := arithEq_of_rows h (i := 6) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_6
  simp only [← c2873, ← c2874, ← c2875] at e_99_6
  have hr := e_99_6
  simp only [e_99_5] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f406 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 99 35) = bselect (a (.virt 316)) (a (.wire 99 27)) (a (.wire 99 19)) := by
  have c2876 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2877 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2878 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2879 := (leafCircuit_copies89 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2880 := (leafCircuit_copies90 a h).1
  have c2881 := (leafCircuit_copies90 a h).2.1
  have e_99_7 := arithEq_of_rows h (i := 7) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_7
  simp only [← c2876, ← c2877, ← c2878] at e_99_7
  have e_99_8 := arithEq_of_rows h (i := 8) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_8
  simp only [← c2879, ← c2880, ← c2881] at e_99_8
  have hr := e_99_8
  simp only [e_99_7] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f407 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 99 35) = a (.wire 94 47) := by
  have c2882 := (leafCircuit_copies90 a h).2.2.1
  exact c2882

theorem leafCircuit_f408 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 99 43) = bselect (a (.virt 315)) (a (.virt 274)) (a (.virt 270)) := by
  have c2883 := (leafCircuit_copies90 a h).2.2.2.1
  have c2884 := (leafCircuit_copies90 a h).2.2.2.2.1
  have c2885 := (leafCircuit_copies90 a h).2.2.2.2.2.1
  have c2886 := (leafCircuit_copies90 a h).2.2.2.2.2.2.1
  have c2887 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.1
  have c2888 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.1
  have e_99_9 := arithEq_of_rows h (i := 9) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_9
  simp only [← c2883, ← c2884, ← c2885] at e_99_9
  have e_99_10 := arithEq_of_rows h (i := 10) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_10
  simp only [← c2886, ← c2887, ← c2888] at e_99_10
  have hr := e_99_10
  simp only [e_99_9] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f409 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 99 51) = bselect (a (.virt 315)) (a (.virt 282)) (a (.virt 278)) := by
  have c2889 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.1
  have c2890 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2891 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2892 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2893 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2894 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_11 := arithEq_of_rows h (i := 11) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_11
  simp only [← c2889, ← c2890, ← c2891] at e_99_11
  have e_99_12 := arithEq_of_rows h (i := 12) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_12
  simp only [← c2892, ← c2893, ← c2894] at e_99_12
  have hr := e_99_12
  simp only [e_99_11] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f410 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 99 59) = bselect (a (.virt 316)) (a (.wire 99 51)) (a (.wire 99 43)) := by
  have c2895 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2896 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2897 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2898 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2899 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2900 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_13 := arithEq_of_rows h (i := 13) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_13
  simp only [← c2895, ← c2896, ← c2897] at e_99_13
  have e_99_14 := arithEq_of_rows h (i := 14) leafCircuit_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_14
  simp only [← c2898, ← c2899, ← c2900] at e_99_14
  have hr := e_99_14
  simp only [e_99_13] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f411 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 99 59) = a (.wire 94 55) := by
  have c2901 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2901

theorem leafCircuit_f412 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 100 7) = bselect (a (.virt 315)) (a (.virt 275)) (a (.virt 271)) := by
  have c2902 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2903 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2904 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2905 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2906 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2907 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_100_0 := arithEq_of_rows h (i := 0) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_0
  simp only [← c2902, ← c2903, ← c2904] at e_100_0
  have e_100_1 := arithEq_of_rows h (i := 1) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_1
  simp only [← c2905, ← c2906, ← c2907] at e_100_1
  have hr := e_100_1
  simp only [e_100_0] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f413 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 100 15) = bselect (a (.virt 315)) (a (.virt 283)) (a (.virt 279)) := by
  have c2908 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2909 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2910 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2911 := (leafCircuit_copies90 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2912 := (leafCircuit_copies91 a h).1
  have c2913 := (leafCircuit_copies91 a h).2.1
  have e_100_2 := arithEq_of_rows h (i := 2) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_2
  simp only [← c2908, ← c2909, ← c2910] at e_100_2
  have e_100_3 := arithEq_of_rows h (i := 3) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_3
  simp only [← c2911, ← c2912, ← c2913] at e_100_3
  have hr := e_100_3
  simp only [e_100_2] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f414 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 100 23) = bselect (a (.virt 316)) (a (.wire 100 15)) (a (.wire 100 7)) := by
  have c2914 := (leafCircuit_copies91 a h).2.2.1
  have c2915 := (leafCircuit_copies91 a h).2.2.2.1
  have c2916 := (leafCircuit_copies91 a h).2.2.2.2.1
  have c2917 := (leafCircuit_copies91 a h).2.2.2.2.2.1
  have c2918 := (leafCircuit_copies91 a h).2.2.2.2.2.2.1
  have c2919 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.1
  have e_100_4 := arithEq_of_rows h (i := 4) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_4
  simp only [← c2914, ← c2915, ← c2916] at e_100_4
  have e_100_5 := arithEq_of_rows h (i := 5) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_5
  simp only [← c2917, ← c2918, ← c2919] at e_100_5
  have hr := e_100_5
  simp only [e_100_4] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f415 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 100 23) = a (.wire 99 3) := by
  have c2920 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.1
  exact c2920

theorem leafCircuit_f416 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 100 31) = bselect (a (.virt 315)) (a (.virt 276)) (a (.virt 272)) := by
  have c2921 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.1
  have c2922 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2923 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2924 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2925 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2926 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_100_6 := arithEq_of_rows h (i := 6) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_6
  simp only [← c2921, ← c2922, ← c2923] at e_100_6
  have e_100_7 := arithEq_of_rows h (i := 7) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_7
  simp only [← c2924, ← c2925, ← c2926] at e_100_7
  have hr := e_100_7
  simp only [e_100_6] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f417 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 100 39) = bselect (a (.virt 315)) (a (.virt 284)) (a (.virt 280)) := by
  have c2927 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2928 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2929 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2930 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2931 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2932 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_100_8 := arithEq_of_rows h (i := 8) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_8
  simp only [← c2927, ← c2928, ← c2929] at e_100_8
  have e_100_9 := arithEq_of_rows h (i := 9) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_9
  simp only [← c2930, ← c2931, ← c2932] at e_100_9
  have hr := e_100_9
  simp only [e_100_8] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f418 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 100 47) = bselect (a (.virt 316)) (a (.wire 100 39)) (a (.wire 100 31)) := by
  have c2933 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2934 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2935 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2936 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2937 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2938 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_100_10 := arithEq_of_rows h (i := 10) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_10
  simp only [← c2933, ← c2934, ← c2935] at e_100_10
  have e_100_11 := arithEq_of_rows h (i := 11) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_11
  simp only [← c2936, ← c2937, ← c2938] at e_100_11
  have hr := e_100_11
  simp only [e_100_10] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f419 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 100 47) = a (.wire 99 11) := by
  have c2939 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c2939

theorem leafCircuit_f420 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 103 12) = spongeHash perm [a (.virt 269), a (.virt 270), a (.virt 271), a (.virt 272), a (.virt 273), a (.virt 274), a (.virt 275), a (.virt 276), a (.virt 277), a (.virt 278), a (.virt 279), a (.virt 280), a (.virt 281), a (.virt 282), a (.virt 283), a (.virt 284)] 0 ∧ a (.wire 103 13) = spongeHash perm [a (.virt 269), a (.virt 270), a (.virt 271), a (.virt 272), a (.virt 273), a (.virt 274), a (.virt 275), a (.virt 276), a (.virt 277), a (.virt 278), a (.virt 279), a (.virt 280), a (.virt 281), a (.virt 282), a (.virt 283), a (.virt 284)] 1 ∧ a (.wire 103 14) = spongeHash perm [a (.virt 269), a (.virt 270), a (.virt 271), a (.virt 272), a (.virt 273), a (.virt 274), a (.virt 275), a (.virt 276), a (.virt 277), a (.virt 278), a (.virt 279), a (.virt 280), a (.virt 281), a (.virt 282), a (.virt 283), a (.virt 284)] 2 ∧ a (.wire 103 15) = spongeHash perm [a (.virt 269), a (.virt 270), a (.virt 271), a (.virt 272), a (.virt 273), a (.virt 274), a (.virt 275), a (.virt 276), a (.virt 277), a (.virt 278), a (.virt 279), a (.virt 280), a (.virt 281), a (.virt 282), a (.virt 283), a (.virt 284)] 3) := by
  have c2940 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2941 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2942 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2943 := (leafCircuit_copies91 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2944 := (leafCircuit_copies92 a h).1
  have c2945 := (leafCircuit_copies92 a h).2.1
  have c2946 := (leafCircuit_copies92 a h).2.2.1
  have c2947 := (leafCircuit_copies92 a h).2.2.2.1
  have c2948 := (leafCircuit_copies92 a h).2.2.2.2.1
  have c2949 := (leafCircuit_copies92 a h).2.2.2.2.2.1
  have c2950 := (leafCircuit_copies92 a h).2.2.2.2.2.2.1
  have c2951 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.1
  have c2952 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.1
  have c2953 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.1
  have c2954 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2955 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2956 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2957 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2958 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2959 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2960 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2961 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2962 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2963 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2964 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2965 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2966 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2967 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2968 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2969 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2970 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2971 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2972 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2973 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2974 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2975 := (leafCircuit_copies92 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c2976 := (leafCircuit_copies93 a h).1
  have c2977 := (leafCircuit_copies93 a h).2.1
  have c2978 := (leafCircuit_copies93 a h).2.2.1
  have c2979 := (leafCircuit_copies93 a h).2.2.2.1
  have c2980 := (leafCircuit_copies93 a h).2.2.2.2.1
  have c2981 := (leafCircuit_copies93 a h).2.2.2.2.2.1
  have c2982 := (leafCircuit_copies93 a h).2.2.2.2.2.2.1
  have c2983 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.1
  have c2984 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.1
  have c2985 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.1
  have c2986 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.1
  have c2987 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c2988 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2989 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2990 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2991 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2992 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2993 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2994 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2995 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2996 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2997 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2998 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c2999 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3000 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3001 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3002 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_97_1 := arithEq_of_rows h (i := 1) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_1
  simp only [← c2952, ← c2953, k3, ← c2954] at e_97_1
  have e_97_2 := arithEq_of_rows h (i := 2) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_2
  simp only [← c2955, ← c2956, k3, ← c2957] at e_97_2
  have e_97_3 := arithEq_of_rows h (i := 3) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_3
  simp only [← c2958, ← c2959, k3, ← c2960] at e_97_3
  have e_97_4 := arithEq_of_rows h (i := 4) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_4
  simp only [← c2961, ← c2962, k3, ← c2963] at e_97_4
  have e_97_5 := arithEq_of_rows h (i := 5) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_5
  simp only [← c2964, ← c2965, k3, ← c2966] at e_97_5
  have e_97_6 := arithEq_of_rows h (i := 6) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_6
  simp only [← c2967, ← c2968, k3, ← c2969] at e_97_6
  have e_97_7 := arithEq_of_rows h (i := 7) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_7
  simp only [← c2970, ← c2971, k3, ← c2972] at e_97_7
  have e_97_8 := arithEq_of_rows h (i := 8) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_8
  simp only [← c2973, ← c2974, k3, ← c2975] at e_97_8
  have e_97_9 := arithEq_of_rows h (i := 9) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_9
  simp only [← c2988, ← c2989, k3, ← c2990, k3] at e_97_9
  have hin0 : poseidon2In a 101 = addBlock (fun _ => 0) [a (.virt 269), a (.virt 270), a (.virt 271), a (.virt 272), a (.virt 273), a (.virt 274), a (.virt 275), a (.virt 276)] :=
    poseidon2In_first c2940.symm c2941.symm c2942.symm c2943.symm c2944.symm c2945.symm c2946.symm c2947.symm (c2948.symm.trans k0) (c2949.symm.trans k0) (c2950.symm.trans k0) (c2951.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 101) rfl rfl hin0
  have hin1 : poseidon2In a 102 = addBlock (poseidon2Out a 101) [a (.virt 277), a (.virt 278), a (.virt 279), a (.virt 280), a (.virt 281), a (.virt 282), a (.virt 283), a (.virt 284)] :=
    poseidon2In_chain (by linear_combination -c2976 + e_97_1) (by linear_combination -c2977 + e_97_2) (by linear_combination -c2978 + e_97_3) (by linear_combination -c2979 + e_97_4) (by linear_combination -c2980 + e_97_5) (by linear_combination -c2981 + e_97_6) (by linear_combination -c2982 + e_97_7) (by linear_combination -c2983 + e_97_8) c2984.symm c2985.symm c2986.symm c2987.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 102) rfl rfl hin1
  have hin2 : poseidon2In a 103 = addBlock (poseidon2Out a 102) [1, 0, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c2991 + e_97_9) (c2992.symm.trans (add_zero _).symm) (c2993.symm.trans (add_zero _).symm) (c2994.symm.trans (add_zero _).symm) (c2995.symm.trans (add_zero _).symm) (c2996.symm.trans (add_zero _).symm) (c2997.symm.trans (add_zero _).symm) (c2998.symm.trans (add_zero _).symm) c2999.symm c3000.symm c3001.symm c3002.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 103) rfl rfl hin2
  have hpad : pad10 [a (.virt 269), a (.virt 270), a (.virt 271), a (.virt 272), a (.virt 273), a (.virt 274), a (.virt 275), a (.virt 276), a (.virt 277), a (.virt 278), a (.virt 279), a (.virt 280), a (.virt 281), a (.virt 282), a (.virt 283), a (.virt 284)] =
      [a (.virt 269), a (.virt 270), a (.virt 271), a (.virt 272), a (.virt 273), a (.virt 274), a (.virt 275), a (.virt 276)] ++ ([a (.virt 277), a (.virt 278), a (.virt 279), a (.virt 280), a (.virt 281), a (.virt 282), a (.virt 283), a (.virt 284)] ++ ([1, 0, 0, 0, 0, 0, 0, 0] ++ [])) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f421 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 100 55) = bselect (a (.virt 28)) (a (.wire 103 12)) (a (.wire 94 47)) := by
  have c3003 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3004 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3005 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3006 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3007 := (leafCircuit_copies93 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c3008 := (leafCircuit_copies94 a h).1
  have e_100_12 := arithEq_of_rows h (i := 12) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_12
  simp only [← c3003, ← c3004, ← c3005] at e_100_12
  have e_100_13 := arithEq_of_rows h (i := 13) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_13
  simp only [← c3006, ← c3007, ← c3008] at e_100_13
  have hr := e_100_13
  simp only [e_100_12] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f422 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 104 3) = bselect (a (.virt 28)) (a (.wire 103 13)) (a (.wire 94 55)) := by
  have c3009 := (leafCircuit_copies94 a h).2.1
  have c3010 := (leafCircuit_copies94 a h).2.2.1
  have c3011 := (leafCircuit_copies94 a h).2.2.2.1
  have c3012 := (leafCircuit_copies94 a h).2.2.2.2.1
  have c3013 := (leafCircuit_copies94 a h).2.2.2.2.2.1
  have c3014 := (leafCircuit_copies94 a h).2.2.2.2.2.2.1
  have e_100_14 := arithEq_of_rows h (i := 14) leafCircuit_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_14
  simp only [← c3009, ← c3010, ← c3011] at e_100_14
  have e_104_0 := arithEq_of_rows h (i := 0) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_0
  simp only [← c3012, ← c3013, ← c3014] at e_104_0
  have hr := e_104_0
  simp only [e_100_14] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f423 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 104 11) = bselect (a (.virt 28)) (a (.wire 103 14)) (a (.wire 99 3)) := by
  have c3015 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.1
  have c3016 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.1
  have c3017 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.1
  have c3018 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.1
  have c3019 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c3020 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_104_1 := arithEq_of_rows h (i := 1) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_1
  simp only [← c3015, ← c3016, ← c3017] at e_104_1
  have e_104_2 := arithEq_of_rows h (i := 2) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_2
  simp only [← c3018, ← c3019, ← c3020] at e_104_2
  have hr := e_104_2
  simp only [e_104_1] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f424 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 104 19) = bselect (a (.virt 28)) (a (.wire 103 15)) (a (.wire 99 11)) := by
  have c3021 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3022 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3023 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3024 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3025 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3026 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_104_3 := arithEq_of_rows h (i := 3) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_3
  simp only [← c3021, ← c3022, ← c3023] at e_104_3
  have e_104_4 := arithEq_of_rows h (i := 4) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_4
  simp only [← c3024, ← c3025, ← c3026] at e_104_4
  have hr := e_104_4
  simp only [e_104_3] at hr
  simp only [bselect]
  linear_combination hr

theorem leafCircuit_f425 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    rangeCheck (a (.virt 343)) 32 := by
  have c3027 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3028 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3029 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3030 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3031 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3032 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3033 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3034 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3035 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3036 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3037 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3038 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3039 := (leafCircuit_copies94 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c3040 := (leafCircuit_copies95 a h).1
  have c3041 := (leafCircuit_copies95 a h).2.1
  have c3042 := (leafCircuit_copies95 a h).2.2.1
  have c3043 := (leafCircuit_copies95 a h).2.2.2.1
  have c3044 := (leafCircuit_copies95 a h).2.2.2.2.1
  have c3045 := (leafCircuit_copies95 a h).2.2.2.2.2.1
  have c3046 := (leafCircuit_copies95 a h).2.2.2.2.2.2.1
  have c3047 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.1
  have c3048 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.1
  have c3049 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.1
  have c3050 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.1
  have c3051 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c3052 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3053 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3054 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have hr := rangeCheck_of_row h (row := 105) (N := 59) (n := 32) rfl rfl (by decide) (by
    intro i hi1 hi2
    interval_cases i
    · exact c3027.trans k0
    · exact c3028.trans k0
    · exact c3029.trans k0
    · exact c3030.trans k0
    · exact c3031.trans k0
    · exact c3032.trans k0
    · exact c3033.trans k0
    · exact c3034.trans k0
    · exact c3035.trans k0
    · exact c3036.trans k0
    · exact c3037.trans k0
    · exact c3038.trans k0
    · exact c3039.trans k0
    · exact c3040.trans k0
    · exact c3041.trans k0
    · exact c3042.trans k0
    · exact c3043.trans k0
    · exact c3044.trans k0
    · exact c3045.trans k0
    · exact c3046.trans k0
    · exact c3047.trans k0
    · exact c3048.trans k0
    · exact c3049.trans k0
    · exact c3050.trans k0
    · exact c3051.trans k0
    · exact c3052.trans k0
    · exact c3053.trans k0
    )
  rwa [c3054] at hr

theorem leafCircuit_f426 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 321) = a (.virt 331) := by
  have c3055 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3055

theorem leafCircuit_f427 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 322) = a (.virt 332) := by
  have c3056 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3056

theorem leafCircuit_f428 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 323) = a (.virt 333) := by
  have c3057 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3057

theorem leafCircuit_f429 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 324) = a (.virt 334) := by
  have c3058 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3058

theorem leafCircuit_f430 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 325) = a (.virt 5) := by
  have c3059 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3059

theorem leafCircuit_f431 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 326) = a (.virt 6) := by
  have c3060 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3060

theorem leafCircuit_f432 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 327) = a (.virt 1) := by
  have c3061 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3061

theorem leafCircuit_f433 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 328) = a (.virt 2) := by
  have c3062 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3062

theorem leafCircuit_f434 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 329) = a (.virt 3) := by
  have c3063 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3063

theorem leafCircuit_f435 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 330) = a (.virt 4) := by
  have c3064 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3064

theorem leafCircuit_f436 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 352) = a (.virt 8) := by
  have c3065 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3065

theorem leafCircuit_f437 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 353) = a (.virt 9) := by
  have c3066 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3066

theorem leafCircuit_f438 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 354) = a (.virt 10) := by
  have c3067 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3067

theorem leafCircuit_f439 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.virt 355) = a (.virt 11) := by
  have c3068 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3068

theorem leafCircuit_f440 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsEqual (a (.virt 335)) (a (.virt 13)) (a (.virt 388)) (a (.virt 389)) := by
  have c3069 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3070 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3071 := (leafCircuit_copies95 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c3072 := (leafCircuit_copies96 a h).1
  have c3073 := (leafCircuit_copies96 a h).2.1
  have c3074 := (leafCircuit_copies96 a h).2.2.1
  have c3075 := (leafCircuit_copies96 a h).2.2.2.1
  have c3076 := (leafCircuit_copies96 a h).2.2.2.2.1
  have c3077 := (leafCircuit_copies96 a h).2.2.2.2.2.1
  have c3078 := (leafCircuit_copies96 a h).2.2.2.2.2.2.1
  have c3079 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.1
  have c3080 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.1
  have c3081 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.1
  have c3082 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_104_5 := arithEq_of_rows h (i := 5) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_5
  simp only [← c3069, k3, ← c3070, k3, ← c3071] at e_104_5
  have e_104_6 := arithEq_of_rows h (i := 6) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_6
  simp only [← c3078, ← c3079, k3, ← c3080] at e_104_6
  have e_106_0 := arithEq_of_rows h (i := 0) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_0
  simp only [← c3072, ← c3073, ← c3074] at e_106_0
  have e_106_1 := arithEq_of_rows h (i := 1) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_1
  simp only [← c3075, ← c3076, ← c3077] at e_106_1
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_106_0
    linear_combination c3081.trans k0 - hc
  · have hc := e_104_6
    simp only [e_104_5, e_106_1] at hc
    linear_combination c3082.trans k0 - hc

theorem leafCircuit_f441 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsEqual (a (.virt 336)) (a (.virt 13)) (a (.virt 390)) (a (.virt 391)) := by
  have c3083 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c3084 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3085 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3086 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3087 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3088 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3089 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3090 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3091 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3092 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3093 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3094 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3095 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3096 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_104_7 := arithEq_of_rows h (i := 7) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_7
  simp only [← c3083, k3, ← c3084, k3, ← c3085] at e_104_7
  have e_104_8 := arithEq_of_rows h (i := 8) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_8
  simp only [← c3092, ← c3093, k3, ← c3094] at e_104_8
  have e_106_2 := arithEq_of_rows h (i := 2) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_2
  simp only [← c3086, ← c3087, ← c3088] at e_106_2
  have e_106_3 := arithEq_of_rows h (i := 3) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_3
  simp only [← c3089, ← c3090, ← c3091] at e_106_3
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_106_2
    linear_combination c3095.trans k0 - hc
  · have hc := e_104_8
    simp only [e_104_7, e_106_3] at hc
    linear_combination c3096.trans k0 - hc

theorem leafCircuit_f442 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsEqual (a (.virt 337)) (a (.virt 13)) (a (.virt 392)) (a (.virt 393)) := by
  have c3097 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3098 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3099 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3100 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3101 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3102 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3103 := (leafCircuit_copies96 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c3104 := (leafCircuit_copies97 a h).1
  have c3105 := (leafCircuit_copies97 a h).2.1
  have c3106 := (leafCircuit_copies97 a h).2.2.1
  have c3107 := (leafCircuit_copies97 a h).2.2.2.1
  have c3108 := (leafCircuit_copies97 a h).2.2.2.2.1
  have c3109 := (leafCircuit_copies97 a h).2.2.2.2.2.1
  have c3110 := (leafCircuit_copies97 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_104_9 := arithEq_of_rows h (i := 9) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_9
  simp only [← c3097, k3, ← c3098, k3, ← c3099] at e_104_9
  have e_104_10 := arithEq_of_rows h (i := 10) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_10
  simp only [← c3106, ← c3107, k3, ← c3108] at e_104_10
  have e_106_4 := arithEq_of_rows h (i := 4) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_4
  simp only [← c3100, ← c3101, ← c3102] at e_106_4
  have e_106_5 := arithEq_of_rows h (i := 5) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_5
  simp only [← c3103, ← c3104, ← c3105] at e_106_5
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_106_4
    linear_combination c3109.trans k0 - hc
  · have hc := e_104_10
    simp only [e_104_9, e_106_5] at hc
    linear_combination c3110.trans k0 - hc

theorem leafCircuit_f443 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    IsEqual (a (.virt 338)) (a (.virt 13)) (a (.virt 394)) (a (.virt 395)) := by
  have c3111 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.1
  have c3112 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.1
  have c3113 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.1
  have c3114 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.1
  have c3115 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c3116 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3117 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3118 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3119 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3120 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3121 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3122 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3123 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3124 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_104_11 := arithEq_of_rows h (i := 11) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_11
  simp only [← c3111, k3, ← c3112, k3, ← c3113] at e_104_11
  have e_104_12 := arithEq_of_rows h (i := 12) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_12
  simp only [← c3120, ← c3121, k3, ← c3122] at e_104_12
  have e_106_6 := arithEq_of_rows h (i := 6) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_6
  simp only [← c3114, ← c3115, ← c3116] at e_106_6
  have e_106_7 := arithEq_of_rows h (i := 7) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_7
  simp only [← c3117, ← c3118, ← c3119] at e_106_7
  simp only [k0]
  refine ⟨?_, ?_⟩
  · have hc := e_106_6
    linear_combination c3123.trans k0 - hc
  · have hc := e_104_12
    simp only [e_104_11, e_106_7] at hc
    linear_combination c3124.trans k0 - hc

theorem leafCircuit_f444 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 106 35) = band (a (.virt 388)) (a (.virt 390)) := by
  have c3125 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3126 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3127 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_106_8 := arithEq_of_rows h (i := 8) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_8
  simp only [← c3125, ← c3126, ← c3127] at e_106_8
  have hr := e_106_8
  simp only [band]
  linear_combination hr

theorem leafCircuit_f445 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 106 39) = band (a (.virt 392)) (a (.virt 394)) := by
  have c3128 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3129 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3130 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_106_9 := arithEq_of_rows h (i := 9) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_9
  simp only [← c3128, ← c3129, ← c3130] at e_106_9
  have hr := e_106_9
  simp only [band]
  linear_combination hr

theorem leafCircuit_f446 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 106 43) = band (a (.wire 106 35)) (a (.wire 106 39)) := by
  have c3131 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3132 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3133 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_106_10 := arithEq_of_rows h (i := 10) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_10
  simp only [← c3131, ← c3132, ← c3133] at e_106_10
  have hr := e_106_10
  simp only [band]
  linear_combination hr

theorem leafCircuit_f447 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 104 55) = a (.virt 386) - a (.wire 106 43) := by
  have c3134 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3135 := (leafCircuit_copies97 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c3136 := (leafCircuit_copies98 a h).1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_104_13 := arithEq_of_rows h (i := 13) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_13
  simp only [← c3134, k3, ← c3135, k3, ← c3136] at e_104_13
  have hr := e_104_13
  simp only [k3]
  linear_combination hr

theorem leafCircuit_f448 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 106 47) = a (.wire 106 43) * a (.virt 7) := by
  have c3137 := (leafCircuit_copies98 a h).2.1
  have c3138 := (leafCircuit_copies98 a h).2.2.1
  have c3139 := (leafCircuit_copies98 a h).2.2.2.1
  have e_106_11 := arithEq_of_rows h (i := 11) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_11
  simp only [← c3137, ← c3138, ← c3139] at e_106_11
  have hr := e_106_11
  linear_combination hr

theorem leafCircuit_f449 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 106 47) = a (.virt 13) := by
  have c3140 := (leafCircuit_copies98 a h).2.2.2.2.1
  exact c3140

theorem leafCircuit_f450 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 108 12) = spongeHash perm [a (.virt 396), a (.virt 397), a (.virt 386), a (.virt 321), a (.virt 322), a (.virt 323), a (.virt 324), a (.virt 325), a (.virt 326)] 0 ∧ a (.wire 108 13) = spongeHash perm [a (.virt 396), a (.virt 397), a (.virt 386), a (.virt 321), a (.virt 322), a (.virt 323), a (.virt 324), a (.virt 325), a (.virt 326)] 1 ∧ a (.wire 108 14) = spongeHash perm [a (.virt 396), a (.virt 397), a (.virt 386), a (.virt 321), a (.virt 322), a (.virt 323), a (.virt 324), a (.virt 325), a (.virt 326)] 2 ∧ a (.wire 108 15) = spongeHash perm [a (.virt 396), a (.virt 397), a (.virt 386), a (.virt 321), a (.virt 322), a (.virt 323), a (.virt 324), a (.virt 325), a (.virt 326)] 3) := by
  have c3141 := (leafCircuit_copies98 a h).2.2.2.2.2.1
  have c3142 := (leafCircuit_copies98 a h).2.2.2.2.2.2.1
  have c3143 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.1
  have c3144 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.1
  have c3145 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.1
  have c3146 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.1
  have c3147 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c3148 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3149 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3150 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3151 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3152 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3153 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3154 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3155 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3156 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3157 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3158 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3159 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3160 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3161 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3162 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3163 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3164 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3165 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3166 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3167 := (leafCircuit_copies98 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c3168 := (leafCircuit_copies99 a h).1
  have c3169 := (leafCircuit_copies99 a h).2.1
  have c3170 := (leafCircuit_copies99 a h).2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_97_10 := arithEq_of_rows h (i := 10) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_10
  simp only [← c3153, ← c3154, k3, ← c3155] at e_97_10
  have e_97_11 := arithEq_of_rows h (i := 11) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_11
  simp only [← c3156, ← c3157, k3, ← c3158, k3] at e_97_11
  have hin0 : poseidon2In a 107 = addBlock (fun _ => 0) [a (.virt 396), a (.virt 397), a (.virt 386), a (.virt 321), a (.virt 322), a (.virt 323), a (.virt 324), a (.virt 325)] :=
    poseidon2In_first c3141.symm c3142.symm c3143.symm c3144.symm c3145.symm c3146.symm c3147.symm c3148.symm (c3149.symm.trans k0) (c3150.symm.trans k0) (c3151.symm.trans k0) (c3152.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 107) rfl rfl hin0
  have hin1 : poseidon2In a 108 = addBlock (poseidon2Out a 107) [a (.virt 326), 1, 0, 0, 0, 0, 0, 0] :=
    poseidon2In_chain (by linear_combination -c3159 + e_97_10) (by linear_combination -c3160 + e_97_11) (c3161.symm.trans (add_zero _).symm) (c3162.symm.trans (add_zero _).symm) (c3163.symm.trans (add_zero _).symm) (c3164.symm.trans (add_zero _).symm) (c3165.symm.trans (add_zero _).symm) (c3166.symm.trans (add_zero _).symm) c3167.symm c3168.symm c3169.symm c3170.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 108) rfl rfl hin1
  have hpad : pad10 [a (.virt 396), a (.virt 397), a (.virt 386), a (.virt 321), a (.virt 322), a (.virt 323), a (.virt 324), a (.virt 325), a (.virt 326)] =
      [a (.virt 396), a (.virt 397), a (.virt 386), a (.virt 321), a (.virt 322), a (.virt 323), a (.virt 324), a (.virt 325)] ++ ([a (.virt 326), 1, 0, 0, 0, 0, 0, 0] ++ []) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f451 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 109 12) = spongeHash perm [a (.wire 108 12), a (.wire 108 13), a (.wire 108 14), a (.wire 108 15)] 0 ∧ a (.wire 109 13) = spongeHash perm [a (.wire 108 12), a (.wire 108 13), a (.wire 108 14), a (.wire 108 15)] 1 ∧ a (.wire 109 14) = spongeHash perm [a (.wire 108 12), a (.wire 108 13), a (.wire 108 14), a (.wire 108 15)] 2 ∧ a (.wire 109 15) = spongeHash perm [a (.wire 108 12), a (.wire 108 13), a (.wire 108 14), a (.wire 108 15)] 3) := by
  have c3171 := (leafCircuit_copies99 a h).2.2.2.1
  have c3172 := (leafCircuit_copies99 a h).2.2.2.2.1
  have c3173 := (leafCircuit_copies99 a h).2.2.2.2.2.1
  have c3174 := (leafCircuit_copies99 a h).2.2.2.2.2.2.1
  have c3175 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.1
  have c3176 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.1
  have c3177 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.1
  have c3178 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.1
  have c3179 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c3180 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3181 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3182 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have hin0 : poseidon2In a 109 = addBlock (fun _ => 0) [a (.wire 108 12), a (.wire 108 13), a (.wire 108 14), a (.wire 108 15), 1, 0, 0, 0] :=
    poseidon2In_first c3171.symm c3172.symm c3173.symm c3174.symm (c3175.symm.trans k3) (c3176.symm.trans k0) (c3177.symm.trans k0) (c3178.symm.trans k0) (c3179.symm.trans k0) (c3180.symm.trans k0) (c3181.symm.trans k0) (c3182.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 109) rfl rfl hin0
  have hpad : pad10 [a (.wire 108 12), a (.wire 108 13), a (.wire 108 14), a (.wire 108 15)] =
      [a (.wire 108 12), a (.wire 108 13), a (.wire 108 14), a (.wire 108 15), 1, 0, 0, 0] ++ [] := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_nil, ← hout0]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f452 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 104 59) = a (.virt 317) - a (.wire 109 12) := by
  have c3183 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3184 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3185 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_104_14 := arithEq_of_rows h (i := 14) leafCircuit_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_14
  simp only [← c3183, ← c3184, k3, ← c3185] at e_104_14
  have hr := e_104_14
  linear_combination hr

theorem leafCircuit_f453 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 106 51) = a (.wire 104 59) * a (.wire 104 55) := by
  have c3186 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3187 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3188 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_106_12 := arithEq_of_rows h (i := 12) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_12
  simp only [← c3186, ← c3187, ← c3188] at e_106_12
  have hr := e_106_12
  linear_combination hr

theorem leafCircuit_f454 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 106 51) = a (.virt 13) := by
  have c3189 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3189

theorem leafCircuit_f455 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 110 3) = a (.virt 318) - a (.wire 109 13) := by
  have c3190 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3191 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3192 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_110_0 := arithEq_of_rows h (i := 0) leafCircuit_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_0
  simp only [← c3190, ← c3191, k3, ← c3192] at e_110_0
  have hr := e_110_0
  linear_combination hr

theorem leafCircuit_f456 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 106 55) = a (.wire 110 3) * a (.wire 104 55) := by
  have c3193 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3194 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3195 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_106_13 := arithEq_of_rows h (i := 13) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_13
  simp only [← c3193, ← c3194, ← c3195] at e_106_13
  have hr := e_106_13
  linear_combination hr

theorem leafCircuit_f457 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 106 55) = a (.virt 13) := by
  have c3196 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3196

theorem leafCircuit_f458 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 110 7) = a (.virt 319) - a (.wire 109 14) := by
  have c3197 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3198 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3199 := (leafCircuit_copies99 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_110_1 := arithEq_of_rows h (i := 1) leafCircuit_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_1
  simp only [← c3197, ← c3198, k3, ← c3199] at e_110_1
  have hr := e_110_1
  linear_combination hr

theorem leafCircuit_f459 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 106 59) = a (.wire 110 7) * a (.wire 104 55) := by
  have c3200 := (leafCircuit_copies100 a h).1
  have c3201 := (leafCircuit_copies100 a h).2.1
  have c3202 := (leafCircuit_copies100 a h).2.2.1
  have e_106_14 := arithEq_of_rows h (i := 14) leafCircuit_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_14
  simp only [← c3200, ← c3201, ← c3202] at e_106_14
  have hr := e_106_14
  linear_combination hr

theorem leafCircuit_f460 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 106 59) = a (.virt 13) := by
  have c3203 := (leafCircuit_copies100 a h).2.2.2.1
  exact c3203

theorem leafCircuit_f461 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 110 11) = a (.virt 320) - a (.wire 109 15) := by
  have c3204 := (leafCircuit_copies100 a h).2.2.2.2.1
  have c3205 := (leafCircuit_copies100 a h).2.2.2.2.2.1
  have c3206 := (leafCircuit_copies100 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_110_2 := arithEq_of_rows h (i := 2) leafCircuit_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_2
  simp only [← c3204, ← c3205, k3, ← c3206] at e_110_2
  have hr := e_110_2
  linear_combination hr

theorem leafCircuit_f462 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 3) = a (.wire 110 11) * a (.wire 104 55) := by
  have c3207 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.1
  have c3208 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.1
  have c3209 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.1
  have e_111_0 := arithEq_of_rows h (i := 0) leafCircuit_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_0
  simp only [← c3207, ← c3208, ← c3209] at e_111_0
  have hr := e_111_0
  linear_combination hr

theorem leafCircuit_f463 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 3) = a (.virt 13) := by
  have c3210 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c3210

theorem leafCircuit_f464 (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (a (.wire 120 12) = spongeHash perm [a (.virt 339), a (.virt 340), a (.virt 341), a (.virt 342), a (.virt 343), a (.virt 344), a (.virt 345), a (.virt 346), a (.virt 347), a (.virt 348), a (.virt 349), a (.virt 350), a (.virt 351), a (.virt 352), a (.virt 353), a (.virt 354), a (.virt 355), a (.virt 356), a (.virt 357), a (.virt 358), a (.virt 359), a (.virt 360), a (.virt 361), a (.virt 362), a (.virt 363), a (.virt 364), a (.virt 365), a (.virt 366), a (.virt 367), a (.virt 368), a (.virt 369), a (.virt 370), a (.virt 371), a (.virt 372), a (.virt 373), a (.virt 374), a (.virt 375), a (.virt 376), a (.virt 377), a (.virt 378), a (.virt 379), a (.virt 380), a (.virt 381), a (.virt 382), a (.virt 383)] 0 ∧ a (.wire 120 13) = spongeHash perm [a (.virt 339), a (.virt 340), a (.virt 341), a (.virt 342), a (.virt 343), a (.virt 344), a (.virt 345), a (.virt 346), a (.virt 347), a (.virt 348), a (.virt 349), a (.virt 350), a (.virt 351), a (.virt 352), a (.virt 353), a (.virt 354), a (.virt 355), a (.virt 356), a (.virt 357), a (.virt 358), a (.virt 359), a (.virt 360), a (.virt 361), a (.virt 362), a (.virt 363), a (.virt 364), a (.virt 365), a (.virt 366), a (.virt 367), a (.virt 368), a (.virt 369), a (.virt 370), a (.virt 371), a (.virt 372), a (.virt 373), a (.virt 374), a (.virt 375), a (.virt 376), a (.virt 377), a (.virt 378), a (.virt 379), a (.virt 380), a (.virt 381), a (.virt 382), a (.virt 383)] 1 ∧ a (.wire 120 14) = spongeHash perm [a (.virt 339), a (.virt 340), a (.virt 341), a (.virt 342), a (.virt 343), a (.virt 344), a (.virt 345), a (.virt 346), a (.virt 347), a (.virt 348), a (.virt 349), a (.virt 350), a (.virt 351), a (.virt 352), a (.virt 353), a (.virt 354), a (.virt 355), a (.virt 356), a (.virt 357), a (.virt 358), a (.virt 359), a (.virt 360), a (.virt 361), a (.virt 362), a (.virt 363), a (.virt 364), a (.virt 365), a (.virt 366), a (.virt 367), a (.virt 368), a (.virt 369), a (.virt 370), a (.virt 371), a (.virt 372), a (.virt 373), a (.virt 374), a (.virt 375), a (.virt 376), a (.virt 377), a (.virt 378), a (.virt 379), a (.virt 380), a (.virt 381), a (.virt 382), a (.virt 383)] 2 ∧ a (.wire 120 15) = spongeHash perm [a (.virt 339), a (.virt 340), a (.virt 341), a (.virt 342), a (.virt 343), a (.virt 344), a (.virt 345), a (.virt 346), a (.virt 347), a (.virt 348), a (.virt 349), a (.virt 350), a (.virt 351), a (.virt 352), a (.virt 353), a (.virt 354), a (.virt 355), a (.virt 356), a (.virt 357), a (.virt 358), a (.virt 359), a (.virt 360), a (.virt 361), a (.virt 362), a (.virt 363), a (.virt 364), a (.virt 365), a (.virt 366), a (.virt 367), a (.virt 368), a (.virt 369), a (.virt 370), a (.virt 371), a (.virt 372), a (.virt 373), a (.virt 374), a (.virt 375), a (.virt 376), a (.virt 377), a (.virt 378), a (.virt 379), a (.virt 380), a (.virt 381), a (.virt 382), a (.virt 383)] 3) := by
  have c3211 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c3212 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3213 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3214 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3215 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3216 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3217 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3218 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3219 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3220 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3221 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3222 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3223 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3224 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3225 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3226 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3227 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3228 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3229 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3230 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3231 := (leafCircuit_copies100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c3232 := (leafCircuit_copies101 a h).1
  have c3233 := (leafCircuit_copies101 a h).2.1
  have c3234 := (leafCircuit_copies101 a h).2.2.1
  have c3235 := (leafCircuit_copies101 a h).2.2.2.1
  have c3236 := (leafCircuit_copies101 a h).2.2.2.2.1
  have c3237 := (leafCircuit_copies101 a h).2.2.2.2.2.1
  have c3238 := (leafCircuit_copies101 a h).2.2.2.2.2.2.1
  have c3239 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.1
  have c3240 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.1
  have c3241 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.1
  have c3242 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.1
  have c3243 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c3244 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3245 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3246 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3247 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3248 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3249 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3250 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3251 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3252 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3253 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3254 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3255 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3256 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3257 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3258 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3259 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3260 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3261 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3262 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3263 := (leafCircuit_copies101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c3264 := (leafCircuit_copies102 a h).1
  have c3265 := (leafCircuit_copies102 a h).2.1
  have c3266 := (leafCircuit_copies102 a h).2.2.1
  have c3267 := (leafCircuit_copies102 a h).2.2.2.1
  have c3268 := (leafCircuit_copies102 a h).2.2.2.2.1
  have c3269 := (leafCircuit_copies102 a h).2.2.2.2.2.1
  have c3270 := (leafCircuit_copies102 a h).2.2.2.2.2.2.1
  have c3271 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.1
  have c3272 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.1
  have c3273 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.1
  have c3274 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.1
  have c3275 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c3276 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3277 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3278 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3279 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3280 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3281 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3282 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3283 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3284 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3285 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3286 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3287 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3288 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3289 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3290 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3291 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3292 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3293 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3294 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3295 := (leafCircuit_copies102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c3296 := (leafCircuit_copies103 a h).1
  have c3297 := (leafCircuit_copies103 a h).2.1
  have c3298 := (leafCircuit_copies103 a h).2.2.1
  have c3299 := (leafCircuit_copies103 a h).2.2.2.1
  have c3300 := (leafCircuit_copies103 a h).2.2.2.2.1
  have c3301 := (leafCircuit_copies103 a h).2.2.2.2.2.1
  have c3302 := (leafCircuit_copies103 a h).2.2.2.2.2.2.1
  have c3303 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.1
  have c3304 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.1
  have c3305 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.1
  have c3306 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.1
  have c3307 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c3308 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3309 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3310 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3311 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3312 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3313 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3314 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3315 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3316 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3317 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3318 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3319 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3320 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3321 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3322 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3323 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3324 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3325 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3326 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3327 := (leafCircuit_copies103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c3328 := (leafCircuit_copies104 a h).1
  have c3329 := (leafCircuit_copies104 a h).2.1
  have c3330 := (leafCircuit_copies104 a h).2.2.1
  have c3331 := (leafCircuit_copies104 a h).2.2.2.1
  have c3332 := (leafCircuit_copies104 a h).2.2.2.2.1
  have c3333 := (leafCircuit_copies104 a h).2.2.2.2.2.1
  have c3334 := (leafCircuit_copies104 a h).2.2.2.2.2.2.1
  have c3335 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.1
  have c3336 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.1
  have c3337 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.1
  have c3338 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.1
  have c3339 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c3340 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3341 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3342 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3343 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3344 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3345 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3346 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3347 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3348 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3349 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3350 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3351 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3352 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3353 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3354 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3355 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3356 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3357 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3358 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3359 := (leafCircuit_copies104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c3360 := (leafCircuit_copies105 a h).1
  have c3361 := (leafCircuit_copies105 a h).2.1
  have c3362 := (leafCircuit_copies105 a h).2.2.1
  have c3363 := (leafCircuit_copies105 a h).2.2.2.1
  have c3364 := (leafCircuit_copies105 a h).2.2.2.2.1
  have c3365 := (leafCircuit_copies105 a h).2.2.2.2.2.1
  have c3366 := (leafCircuit_copies105 a h).2.2.2.2.2.2.1
  have c3367 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.1
  have c3368 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.1
  have c3369 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.1
  have c3370 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.1
  have c3371 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c3372 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3373 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3374 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3375 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3376 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3377 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3378 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3379 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3380 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3381 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3382 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3383 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3384 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3385 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3386 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3387 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3388 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3389 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3390 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3391 := (leafCircuit_copies105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c3392 := (leafCircuit_copies106 a h).1
  have c3393 := (leafCircuit_copies106 a h).2.1
  have c3394 := (leafCircuit_copies106 a h).2.2.1
  have c3395 := (leafCircuit_copies106 a h).2.2.2.1
  have c3396 := (leafCircuit_copies106 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_97_12 := arithEq_of_rows h (i := 12) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_12
  simp only [← c3223, ← c3224, k3, ← c3225] at e_97_12
  have e_97_13 := arithEq_of_rows h (i := 13) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_13
  simp only [← c3226, ← c3227, k3, ← c3228] at e_97_13
  have e_97_14 := arithEq_of_rows h (i := 14) leafCircuit_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_14
  simp only [← c3229, ← c3230, k3, ← c3231] at e_97_14
  have e_113_0 := arithEq_of_rows h (i := 0) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_0
  simp only [← c3232, ← c3233, k3, ← c3234] at e_113_0
  have e_113_1 := arithEq_of_rows h (i := 1) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_1
  simp only [← c3235, ← c3236, k3, ← c3237] at e_113_1
  have e_113_2 := arithEq_of_rows h (i := 2) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_2
  simp only [← c3238, ← c3239, k3, ← c3240] at e_113_2
  have e_113_3 := arithEq_of_rows h (i := 3) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_3
  simp only [← c3241, ← c3242, k3, ← c3243] at e_113_3
  have e_113_4 := arithEq_of_rows h (i := 4) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_4
  simp only [← c3244, ← c3245, k3, ← c3246] at e_113_4
  have e_113_5 := arithEq_of_rows h (i := 5) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_5
  simp only [← c3259, ← c3260, k3, ← c3261] at e_113_5
  have e_113_6 := arithEq_of_rows h (i := 6) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_6
  simp only [← c3262, ← c3263, k3, ← c3264] at e_113_6
  have e_113_7 := arithEq_of_rows h (i := 7) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_7
  simp only [← c3265, ← c3266, k3, ← c3267] at e_113_7
  have e_113_8 := arithEq_of_rows h (i := 8) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_8
  simp only [← c3268, ← c3269, k3, ← c3270] at e_113_8
  have e_113_9 := arithEq_of_rows h (i := 9) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_9
  simp only [← c3271, ← c3272, k3, ← c3273] at e_113_9
  have e_113_10 := arithEq_of_rows h (i := 10) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_10
  simp only [← c3274, ← c3275, k3, ← c3276] at e_113_10
  have e_113_11 := arithEq_of_rows h (i := 11) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_11
  simp only [← c3277, ← c3278, k3, ← c3279] at e_113_11
  have e_113_12 := arithEq_of_rows h (i := 12) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_12
  simp only [← c3280, ← c3281, k3, ← c3282] at e_113_12
  have e_113_13 := arithEq_of_rows h (i := 13) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_13
  simp only [← c3295, ← c3296, k3, ← c3297] at e_113_13
  have e_113_14 := arithEq_of_rows h (i := 14) leafCircuit_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_14
  simp only [← c3298, ← c3299, k3, ← c3300] at e_113_14
  have e_116_0 := arithEq_of_rows h (i := 0) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_0
  simp only [← c3301, ← c3302, k3, ← c3303] at e_116_0
  have e_116_1 := arithEq_of_rows h (i := 1) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_1
  simp only [← c3304, ← c3305, k3, ← c3306] at e_116_1
  have e_116_2 := arithEq_of_rows h (i := 2) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_2
  simp only [← c3307, ← c3308, k3, ← c3309] at e_116_2
  have e_116_3 := arithEq_of_rows h (i := 3) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_3
  simp only [← c3310, ← c3311, k3, ← c3312] at e_116_3
  have e_116_4 := arithEq_of_rows h (i := 4) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_4
  simp only [← c3313, ← c3314, k3, ← c3315] at e_116_4
  have e_116_5 := arithEq_of_rows h (i := 5) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_5
  simp only [← c3316, ← c3317, k3, ← c3318] at e_116_5
  have e_116_6 := arithEq_of_rows h (i := 6) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_6
  simp only [← c3331, ← c3332, k3, ← c3333] at e_116_6
  have e_116_7 := arithEq_of_rows h (i := 7) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_7
  simp only [← c3334, ← c3335, k3, ← c3336] at e_116_7
  have e_116_8 := arithEq_of_rows h (i := 8) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_8
  simp only [← c3337, ← c3338, k3, ← c3339] at e_116_8
  have e_116_9 := arithEq_of_rows h (i := 9) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_9
  simp only [← c3340, ← c3341, k3, ← c3342] at e_116_9
  have e_116_10 := arithEq_of_rows h (i := 10) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_10
  simp only [← c3343, ← c3344, k3, ← c3345] at e_116_10
  have e_116_11 := arithEq_of_rows h (i := 11) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_11
  simp only [← c3346, ← c3347, k3, ← c3348] at e_116_11
  have e_116_12 := arithEq_of_rows h (i := 12) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_12
  simp only [← c3349, ← c3350, k3, ← c3351] at e_116_12
  have e_116_13 := arithEq_of_rows h (i := 13) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_13
  simp only [← c3352, ← c3353, k3, ← c3354] at e_116_13
  have e_116_14 := arithEq_of_rows h (i := 14) leafCircuit_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_14
  simp only [← c3367, ← c3368, k3, ← c3369] at e_116_14
  have e_119_0 := arithEq_of_rows h (i := 0) leafCircuit_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_0
  simp only [← c3370, ← c3371, k3, ← c3372] at e_119_0
  have e_119_1 := arithEq_of_rows h (i := 1) leafCircuit_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_1
  simp only [← c3373, ← c3374, k3, ← c3375] at e_119_1
  have e_119_2 := arithEq_of_rows h (i := 2) leafCircuit_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_2
  simp only [← c3376, ← c3377, k3, ← c3378] at e_119_2
  have e_119_3 := arithEq_of_rows h (i := 3) leafCircuit_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_3
  simp only [← c3379, ← c3380, k3, ← c3381] at e_119_3
  have e_119_4 := arithEq_of_rows h (i := 4) leafCircuit_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_4
  simp only [← c3382, ← c3383, k3, ← c3384, k3] at e_119_4
  have hin0 : poseidon2In a 112 = addBlock (fun _ => 0) [a (.virt 339), a (.virt 340), a (.virt 341), a (.virt 342), a (.virt 343), a (.virt 344), a (.virt 345), a (.virt 346)] :=
    poseidon2In_first c3211.symm c3212.symm c3213.symm c3214.symm c3215.symm c3216.symm c3217.symm c3218.symm (c3219.symm.trans k0) (c3220.symm.trans k0) (c3221.symm.trans k0) (c3222.symm.trans k0)
  have hout0 := poseidon2Row_absorb perm hp (row := 112) rfl rfl hin0
  have hin1 : poseidon2In a 114 = addBlock (poseidon2Out a 112) [a (.virt 347), a (.virt 348), a (.virt 349), a (.virt 350), a (.virt 351), a (.virt 352), a (.virt 353), a (.virt 354)] :=
    poseidon2In_chain (by linear_combination -c3247 + e_97_12) (by linear_combination -c3248 + e_97_13) (by linear_combination -c3249 + e_97_14) (by linear_combination -c3250 + e_113_0) (by linear_combination -c3251 + e_113_1) (by linear_combination -c3252 + e_113_2) (by linear_combination -c3253 + e_113_3) (by linear_combination -c3254 + e_113_4) c3255.symm c3256.symm c3257.symm c3258.symm
  have hout1 := poseidon2Row_absorb perm hp (row := 114) rfl rfl hin1
  have hin2 : poseidon2In a 115 = addBlock (poseidon2Out a 114) [a (.virt 355), a (.virt 356), a (.virt 357), a (.virt 358), a (.virt 359), a (.virt 360), a (.virt 361), a (.virt 362)] :=
    poseidon2In_chain (by linear_combination -c3283 + e_113_5) (by linear_combination -c3284 + e_113_6) (by linear_combination -c3285 + e_113_7) (by linear_combination -c3286 + e_113_8) (by linear_combination -c3287 + e_113_9) (by linear_combination -c3288 + e_113_10) (by linear_combination -c3289 + e_113_11) (by linear_combination -c3290 + e_113_12) c3291.symm c3292.symm c3293.symm c3294.symm
  have hout2 := poseidon2Row_absorb perm hp (row := 115) rfl rfl hin2
  have hin3 : poseidon2In a 117 = addBlock (poseidon2Out a 115) [a (.virt 363), a (.virt 364), a (.virt 365), a (.virt 366), a (.virt 367), a (.virt 368), a (.virt 369), a (.virt 370)] :=
    poseidon2In_chain (by linear_combination -c3319 + e_113_13) (by linear_combination -c3320 + e_113_14) (by linear_combination -c3321 + e_116_0) (by linear_combination -c3322 + e_116_1) (by linear_combination -c3323 + e_116_2) (by linear_combination -c3324 + e_116_3) (by linear_combination -c3325 + e_116_4) (by linear_combination -c3326 + e_116_5) c3327.symm c3328.symm c3329.symm c3330.symm
  have hout3 := poseidon2Row_absorb perm hp (row := 117) rfl rfl hin3
  have hin4 : poseidon2In a 118 = addBlock (poseidon2Out a 117) [a (.virt 371), a (.virt 372), a (.virt 373), a (.virt 374), a (.virt 375), a (.virt 376), a (.virt 377), a (.virt 378)] :=
    poseidon2In_chain (by linear_combination -c3355 + e_116_6) (by linear_combination -c3356 + e_116_7) (by linear_combination -c3357 + e_116_8) (by linear_combination -c3358 + e_116_9) (by linear_combination -c3359 + e_116_10) (by linear_combination -c3360 + e_116_11) (by linear_combination -c3361 + e_116_12) (by linear_combination -c3362 + e_116_13) c3363.symm c3364.symm c3365.symm c3366.symm
  have hout4 := poseidon2Row_absorb perm hp (row := 118) rfl rfl hin4
  have hin5 : poseidon2In a 120 = addBlock (poseidon2Out a 118) [a (.virt 379), a (.virt 380), a (.virt 381), a (.virt 382), a (.virt 383), 1, 0, 0] :=
    poseidon2In_chain (by linear_combination -c3385 + e_116_14) (by linear_combination -c3386 + e_119_0) (by linear_combination -c3387 + e_119_1) (by linear_combination -c3388 + e_119_2) (by linear_combination -c3389 + e_119_3) (by linear_combination -c3390 + e_119_4) (c3391.symm.trans (add_zero _).symm) (c3392.symm.trans (add_zero _).symm) c3393.symm c3394.symm c3395.symm c3396.symm
  have hout5 := poseidon2Row_absorb perm hp (row := 120) rfl rfl hin5
  have hpad : pad10 [a (.virt 339), a (.virt 340), a (.virt 341), a (.virt 342), a (.virt 343), a (.virt 344), a (.virt 345), a (.virt 346), a (.virt 347), a (.virt 348), a (.virt 349), a (.virt 350), a (.virt 351), a (.virt 352), a (.virt 353), a (.virt 354), a (.virt 355), a (.virt 356), a (.virt 357), a (.virt 358), a (.virt 359), a (.virt 360), a (.virt 361), a (.virt 362), a (.virt 363), a (.virt 364), a (.virt 365), a (.virt 366), a (.virt 367), a (.virt 368), a (.virt 369), a (.virt 370), a (.virt 371), a (.virt 372), a (.virt 373), a (.virt 374), a (.virt 375), a (.virt 376), a (.virt 377), a (.virt 378), a (.virt 379), a (.virt 380), a (.virt 381), a (.virt 382), a (.virt 383)] =
      [a (.virt 339), a (.virt 340), a (.virt 341), a (.virt 342), a (.virt 343), a (.virt 344), a (.virt 345), a (.virt 346)] ++ ([a (.virt 347), a (.virt 348), a (.virt 349), a (.virt 350), a (.virt 351), a (.virt 352), a (.virt 353), a (.virt 354)] ++ ([a (.virt 355), a (.virt 356), a (.virt 357), a (.virt 358), a (.virt 359), a (.virt 360), a (.virt 361), a (.virt 362)] ++ ([a (.virt 363), a (.virt 364), a (.virt 365), a (.virt 366), a (.virt 367), a (.virt 368), a (.virt 369), a (.virt 370)] ++ ([a (.virt 371), a (.virt 372), a (.virt 373), a (.virt 374), a (.virt 375), a (.virt 376), a (.virt 377), a (.virt 378)] ++ ([a (.virt 379), a (.virt 380), a (.virt 381), a (.virt 382), a (.virt 383), 1, 0, 0] ++ []))))) := by
    simp [pad10, rate, List.replicate]
  rw [spongeHash, hpad, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_block8, absorbMsg_nil, ← hout0, ← hout1, ← hout2, ← hout3, ← hout4, ← hout5]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem leafCircuit_f465 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 110 15) = a (.virt 335) - a (.wire 120 12) := by
  have c3397 := (leafCircuit_copies106 a h).2.2.2.2.2.1
  have c3398 := (leafCircuit_copies106 a h).2.2.2.2.2.2.1
  have c3399 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_110_3 := arithEq_of_rows h (i := 3) leafCircuit_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_3
  simp only [← c3397, ← c3398, k3, ← c3399] at e_110_3
  have hr := e_110_3
  linear_combination hr

theorem leafCircuit_f466 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 7) = a (.wire 110 15) * a (.wire 104 55) := by
  have c3400 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.1
  have c3401 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.1
  have c3402 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_111_1 := arithEq_of_rows h (i := 1) leafCircuit_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_1
  simp only [← c3400, ← c3401, ← c3402] at e_111_1
  have hr := e_111_1
  linear_combination hr

theorem leafCircuit_f467 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 7) = a (.virt 13) := by
  have c3403 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c3403

theorem leafCircuit_f468 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 110 19) = a (.virt 336) - a (.wire 120 13) := by
  have c3404 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3405 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3406 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_110_4 := arithEq_of_rows h (i := 4) leafCircuit_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_4
  simp only [← c3404, ← c3405, k3, ← c3406] at e_110_4
  have hr := e_110_4
  linear_combination hr

theorem leafCircuit_f469 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 11) = a (.wire 110 19) * a (.wire 104 55) := by
  have c3407 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3408 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3409 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_2 := arithEq_of_rows h (i := 2) leafCircuit_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_2
  simp only [← c3407, ← c3408, ← c3409] at e_111_2
  have hr := e_111_2
  linear_combination hr

theorem leafCircuit_f470 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 11) = a (.virt 13) := by
  have c3410 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3410

theorem leafCircuit_f471 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 110 23) = a (.virt 337) - a (.wire 120 14) := by
  have c3411 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3412 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3413 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_110_5 := arithEq_of_rows h (i := 5) leafCircuit_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_5
  simp only [← c3411, ← c3412, k3, ← c3413] at e_110_5
  have hr := e_110_5
  linear_combination hr

theorem leafCircuit_f472 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 15) = a (.wire 110 23) * a (.wire 104 55) := by
  have c3414 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3415 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3416 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_3 := arithEq_of_rows h (i := 3) leafCircuit_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_3
  simp only [← c3414, ← c3415, ← c3416] at e_111_3
  have hr := e_111_3
  linear_combination hr

theorem leafCircuit_f473 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 15) = a (.virt 13) := by
  have c3417 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3417

theorem leafCircuit_f474 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 110 27) = a (.virt 338) - a (.wire 120 15) := by
  have c3418 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3419 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3420 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_110_6 := arithEq_of_rows h (i := 6) leafCircuit_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_6
  simp only [← c3418, ← c3419, k3, ← c3420] at e_110_6
  have hr := e_110_6
  linear_combination hr

theorem leafCircuit_f475 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 19) = a (.wire 110 27) * a (.wire 104 55) := by
  have c3421 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3422 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3423 := (leafCircuit_copies106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_111_4 := arithEq_of_rows h (i := 4) leafCircuit_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_4
  simp only [← c3421, ← c3422, ← c3423] at e_111_4
  have hr := e_111_4
  linear_combination hr

theorem leafCircuit_f476 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 19) = a (.virt 13) := by
  have c3424 := (leafCircuit_copies107 a h).1
  exact c3424

theorem leafCircuit_f477 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 110 31) = a (.wire 100 55) - a (.virt 8) := by
  have c3425 := (leafCircuit_copies107 a h).2.1
  have c3426 := (leafCircuit_copies107 a h).2.2.1
  have c3427 := (leafCircuit_copies107 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_110_7 := arithEq_of_rows h (i := 7) leafCircuit_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_7
  simp only [← c3425, ← c3426, k3, ← c3427] at e_110_7
  have hr := e_110_7
  linear_combination hr

theorem leafCircuit_f478 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 23) = a (.wire 110 31) * a (.wire 104 55) := by
  have c3428 := (leafCircuit_copies107 a h).2.2.2.2.1
  have c3429 := (leafCircuit_copies107 a h).2.2.2.2.2.1
  have c3430 := (leafCircuit_copies107 a h).2.2.2.2.2.2.1
  have e_111_5 := arithEq_of_rows h (i := 5) leafCircuit_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_5
  simp only [← c3428, ← c3429, ← c3430] at e_111_5
  have hr := e_111_5
  linear_combination hr

theorem leafCircuit_f479 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 23) = a (.virt 13) := by
  have c3431 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.1
  exact c3431

theorem leafCircuit_f480 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 110 35) = a (.wire 104 3) - a (.virt 9) := by
  have c3432 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.1
  have c3433 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.1
  have c3434 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_110_8 := arithEq_of_rows h (i := 8) leafCircuit_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_8
  simp only [← c3432, ← c3433, k3, ← c3434] at e_110_8
  have hr := e_110_8
  linear_combination hr

theorem leafCircuit_f481 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 27) = a (.wire 110 35) * a (.wire 104 55) := by
  have c3435 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c3436 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3437 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_6 := arithEq_of_rows h (i := 6) leafCircuit_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_6
  simp only [← c3435, ← c3436, ← c3437] at e_111_6
  have hr := e_111_6
  linear_combination hr

theorem leafCircuit_f482 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 27) = a (.virt 13) := by
  have c3438 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3438

theorem leafCircuit_f483 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 110 39) = a (.wire 104 11) - a (.virt 10) := by
  have c3439 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3440 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3441 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_110_9 := arithEq_of_rows h (i := 9) leafCircuit_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_9
  simp only [← c3439, ← c3440, k3, ← c3441] at e_110_9
  have hr := e_110_9
  linear_combination hr

theorem leafCircuit_f484 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 31) = a (.wire 110 39) * a (.wire 104 55) := by
  have c3442 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3443 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3444 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_7 := arithEq_of_rows h (i := 7) leafCircuit_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_7
  simp only [← c3442, ← c3443, ← c3444] at e_111_7
  have hr := e_111_7
  linear_combination hr

theorem leafCircuit_f485 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 31) = a (.virt 13) := by
  have c3445 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c3445

theorem leafCircuit_f486 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 110 43) = a (.wire 104 19) - a (.virt 11) := by
  have c3446 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3447 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3448 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3, k4, k5, k6⟩ := leafCircuit_consts a h
  have e_110_10 := arithEq_of_rows h (i := 10) leafCircuit_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_10
  simp only [← c3446, ← c3447, k3, ← c3448] at e_110_10
  have hr := e_110_10
  linear_combination hr

theorem leafCircuit_f487 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 35) = a (.wire 110 43) * a (.wire 104 55) := by
  have c3449 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3450 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c3451 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_8 := arithEq_of_rows h (i := 8) leafCircuit_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_8
  simp only [← c3449, ← c3450, ← c3451] at e_111_8
  have hr := e_111_8
  linear_combination hr

theorem leafCircuit_f488 (a : Assignment p) (h : Satisfies (leafCircuit p) a) :
    a (.wire 111 35) = a (.virt 13) := by
  have c3452 := (leafCircuit_copies107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c3452

set_option maxHeartbeats 4000000 in
/-- Every satisfying assignment of `leafCircuit` has the meaning of each recorded gadget call. Generated at gadget-call granularity; see `gadget.rs`. -/
theorem leafCircuit_decode (perm : St p → St p) (a : Assignment p) (h : Satisfies (leafCircuit p) a)
    (hp : Poseidon2Rows perm (leafCircuit p) a) :
    (IsBool (a (.virt 12)) ∧
    IsBool (a (.virt 14)) ∧
    IsBool (a (.virt 15)) ∧
    IsBool (a (.virt 16)) ∧
    IsBool (a (.virt 17)) ∧
    IsBool (a (.virt 18)) ∧
    IsBool (a (.virt 19)) ∧
    IsBool (a (.virt 20)) ∧
    IsBool (a (.virt 21)) ∧
    IsBool (a (.virt 22)) ∧
    IsBool (a (.virt 23)) ∧
    IsBool (a (.virt 24)) ∧
    IsBool (a (.virt 25)) ∧
    IsBool (a (.virt 26)) ∧
    IsBool (a (.virt 27)) ∧
    IsBool (a (.virt 28)) ∧
    IsBool (a (.virt 285)) ∧
    IsBool (a (.virt 286)) ∧
    IsBool (a (.virt 287)) ∧
    IsBool (a (.virt 288)) ∧
    IsBool (a (.virt 289)) ∧
    IsBool (a (.virt 290)) ∧
    IsBool (a (.virt 291)) ∧
    IsBool (a (.virt 292)) ∧
    IsBool (a (.virt 293)) ∧
    IsBool (a (.virt 294)) ∧
    IsBool (a (.virt 295)) ∧
    IsBool (a (.virt 296)) ∧
    IsBool (a (.virt 297)) ∧
    IsBool (a (.virt 298)) ∧
    IsBool (a (.virt 299)) ∧
    IsBool (a (.virt 300))) ∧
    (IsBool (a (.virt 301)) ∧
    IsBool (a (.virt 302)) ∧
    IsBool (a (.virt 303)) ∧
    IsBool (a (.virt 304)) ∧
    IsBool (a (.virt 305)) ∧
    IsBool (a (.virt 306)) ∧
    IsBool (a (.virt 307)) ∧
    IsBool (a (.virt 308)) ∧
    IsBool (a (.virt 309)) ∧
    IsBool (a (.virt 310)) ∧
    IsBool (a (.virt 311)) ∧
    IsBool (a (.virt 312)) ∧
    IsBool (a (.virt 313)) ∧
    IsBool (a (.virt 314)) ∧
    IsBool (a (.virt 315)) ∧
    IsBool (a (.virt 316)) ∧
    (a (.wire 4 12) = spongeHash perm [a (.virt 384), a (.virt 385), a (.virt 386), a (.virt 331), a (.virt 332), a (.virt 333), a (.virt 334)] 0 ∧ a (.wire 4 13) = spongeHash perm [a (.virt 384), a (.virt 385), a (.virt 386), a (.virt 331), a (.virt 332), a (.virt 333), a (.virt 334)] 1 ∧ a (.wire 4 14) = spongeHash perm [a (.virt 384), a (.virt 385), a (.virt 386), a (.virt 331), a (.virt 332), a (.virt 333), a (.virt 334)] 2 ∧ a (.wire 4 15) = spongeHash perm [a (.virt 384), a (.virt 385), a (.virt 386), a (.virt 331), a (.virt 332), a (.virt 333), a (.virt 334)] 3) ∧
    (a (.wire 5 12) = spongeHash perm [a (.wire 4 12), a (.wire 4 13), a (.wire 4 14), a (.wire 4 15)] 0 ∧ a (.wire 5 13) = spongeHash perm [a (.wire 4 12), a (.wire 4 13), a (.wire 4 14), a (.wire 4 15)] 1 ∧ a (.wire 5 14) = spongeHash perm [a (.wire 4 12), a (.wire 4 13), a (.wire 4 14), a (.wire 4 15)] 2 ∧ a (.wire 5 15) = spongeHash perm [a (.wire 4 12), a (.wire 4 13), a (.wire 4 14), a (.wire 4 15)] 3) ∧
    a (.wire 5 12) = a (.virt 327) ∧
    a (.wire 5 13) = a (.virt 328) ∧
    a (.wire 5 14) = a (.virt 329) ∧
    a (.wire 5 15) = a (.virt 330) ∧
    rangeCheck (a (.virt 5)) 32 ∧
    rangeCheck (a (.virt 6)) 32 ∧
    rangeCheck (a (.virt 0)) 32 ∧
    rangeCheck (a (.virt 7)) 32 ∧
    (a (.wire 12 12) = spongeHash perm [a (.virt 1), a (.virt 2), a (.virt 3), a (.virt 4), a (.virt 5), a (.virt 6), a (.virt 0), a (.virt 7)] 0 ∧ a (.wire 12 13) = spongeHash perm [a (.virt 1), a (.virt 2), a (.virt 3), a (.virt 4), a (.virt 5), a (.virt 6), a (.virt 0), a (.virt 7)] 1 ∧ a (.wire 12 14) = spongeHash perm [a (.virt 1), a (.virt 2), a (.virt 3), a (.virt 4), a (.virt 5), a (.virt 6), a (.virt 0), a (.virt 7)] 2 ∧ a (.wire 12 15) = spongeHash perm [a (.virt 1), a (.virt 2), a (.virt 3), a (.virt 4), a (.virt 5), a (.virt 6), a (.virt 0), a (.virt 7)] 3) ∧
    a (.wire 13 3) = band (a (.virt 12)) (a (.virt 14)) ∧
    a (.wire 13 3) = a (.virt 14) ∧
    a (.wire 13 7) = band (a (.virt 14)) (a (.virt 15)) ∧
    a (.wire 13 7) = a (.virt 15) ∧
    a (.wire 13 11) = band (a (.virt 15)) (a (.virt 16))) ∧
    (a (.wire 13 11) = a (.virt 16) ∧
    a (.wire 13 15) = band (a (.virt 16)) (a (.virt 17)) ∧
    a (.wire 13 15) = a (.virt 17) ∧
    a (.wire 13 19) = band (a (.virt 17)) (a (.virt 18)) ∧
    a (.wire 13 19) = a (.virt 18) ∧
    a (.wire 13 23) = band (a (.virt 18)) (a (.virt 19)) ∧
    a (.wire 13 23) = a (.virt 19) ∧
    a (.wire 13 27) = band (a (.virt 19)) (a (.virt 20)) ∧
    a (.wire 13 27) = a (.virt 20) ∧
    a (.wire 13 31) = band (a (.virt 20)) (a (.virt 21)) ∧
    a (.wire 13 31) = a (.virt 21) ∧
    a (.wire 13 35) = band (a (.virt 21)) (a (.virt 22)) ∧
    a (.wire 13 35) = a (.virt 22) ∧
    a (.wire 13 39) = band (a (.virt 22)) (a (.virt 23)) ∧
    a (.wire 13 39) = a (.virt 23) ∧
    a (.wire 13 43) = band (a (.virt 23)) (a (.virt 24)) ∧
    a (.wire 13 43) = a (.virt 24) ∧
    a (.wire 13 47) = band (a (.virt 24)) (a (.virt 25)) ∧
    a (.wire 13 47) = a (.virt 25) ∧
    a (.wire 13 51) = band (a (.virt 25)) (a (.virt 26)) ∧
    a (.wire 13 51) = a (.virt 26) ∧
    a (.wire 13 55) = band (a (.virt 26)) (a (.virt 27)) ∧
    a (.wire 13 55) = a (.virt 27) ∧
    a (.wire 13 59) = band (a (.virt 27)) (a (.virt 28)) ∧
    a (.wire 13 59) = a (.virt 28) ∧
    a (.wire 3 19) = bselect (a (.virt 285)) (a (.virt 33)) (a (.virt 29)) ∧
    a (.wire 3 27) = bselect (a (.virt 285)) (a (.virt 41)) (a (.virt 37)) ∧
    a (.wire 3 35) = bselect (a (.virt 286)) (a (.wire 3 27)) (a (.wire 3 19)) ∧
    a (.wire 3 35) = a (.wire 12 12) ∧
    a (.wire 3 43) = bselect (a (.virt 285)) (a (.virt 34)) (a (.virt 30)) ∧
    a (.wire 3 51) = bselect (a (.virt 285)) (a (.virt 42)) (a (.virt 38)) ∧
    a (.wire 3 59) = bselect (a (.virt 286)) (a (.wire 3 51)) (a (.wire 3 43))) ∧
    (a (.wire 3 59) = a (.wire 12 13) ∧
    a (.wire 14 7) = bselect (a (.virt 285)) (a (.virt 35)) (a (.virt 31)) ∧
    a (.wire 14 15) = bselect (a (.virt 285)) (a (.virt 43)) (a (.virt 39)) ∧
    a (.wire 14 23) = bselect (a (.virt 286)) (a (.wire 14 15)) (a (.wire 14 7)) ∧
    a (.wire 14 23) = a (.wire 12 14) ∧
    a (.wire 14 31) = bselect (a (.virt 285)) (a (.virt 36)) (a (.virt 32)) ∧
    a (.wire 14 39) = bselect (a (.virt 285)) (a (.virt 44)) (a (.virt 40)) ∧
    a (.wire 14 47) = bselect (a (.virt 286)) (a (.wire 14 39)) (a (.wire 14 31)) ∧
    a (.wire 14 47) = a (.wire 12 15) ∧
    (a (.wire 17 12) = spongeHash perm [a (.virt 29), a (.virt 30), a (.virt 31), a (.virt 32), a (.virt 33), a (.virt 34), a (.virt 35), a (.virt 36), a (.virt 37), a (.virt 38), a (.virt 39), a (.virt 40), a (.virt 41), a (.virt 42), a (.virt 43), a (.virt 44)] 0 ∧ a (.wire 17 13) = spongeHash perm [a (.virt 29), a (.virt 30), a (.virt 31), a (.virt 32), a (.virt 33), a (.virt 34), a (.virt 35), a (.virt 36), a (.virt 37), a (.virt 38), a (.virt 39), a (.virt 40), a (.virt 41), a (.virt 42), a (.virt 43), a (.virt 44)] 1 ∧ a (.wire 17 14) = spongeHash perm [a (.virt 29), a (.virt 30), a (.virt 31), a (.virt 32), a (.virt 33), a (.virt 34), a (.virt 35), a (.virt 36), a (.virt 37), a (.virt 38), a (.virt 39), a (.virt 40), a (.virt 41), a (.virt 42), a (.virt 43), a (.virt 44)] 2 ∧ a (.wire 17 15) = spongeHash perm [a (.virt 29), a (.virt 30), a (.virt 31), a (.virt 32), a (.virt 33), a (.virt 34), a (.virt 35), a (.virt 36), a (.virt 37), a (.virt 38), a (.virt 39), a (.virt 40), a (.virt 41), a (.virt 42), a (.virt 43), a (.virt 44)] 3) ∧
    a (.wire 14 55) = bselect (a (.virt 12)) (a (.wire 17 12)) (a (.wire 12 12)) ∧
    a (.wire 18 3) = bselect (a (.virt 12)) (a (.wire 17 13)) (a (.wire 12 13)) ∧
    a (.wire 18 11) = bselect (a (.virt 12)) (a (.wire 17 14)) (a (.wire 12 14)) ∧
    a (.wire 18 19) = bselect (a (.virt 12)) (a (.wire 17 15)) (a (.wire 12 15)) ∧
    a (.wire 18 27) = bselect (a (.virt 287)) (a (.virt 49)) (a (.virt 45)) ∧
    a (.wire 18 35) = bselect (a (.virt 287)) (a (.virt 57)) (a (.virt 53)) ∧
    a (.wire 18 43) = bselect (a (.virt 288)) (a (.wire 18 35)) (a (.wire 18 27)) ∧
    a (.wire 18 43) = a (.wire 14 55) ∧
    a (.wire 18 51) = bselect (a (.virt 287)) (a (.virt 50)) (a (.virt 46)) ∧
    a (.wire 18 59) = bselect (a (.virt 287)) (a (.virt 58)) (a (.virt 54)) ∧
    a (.wire 19 7) = bselect (a (.virt 288)) (a (.wire 18 59)) (a (.wire 18 51)) ∧
    a (.wire 19 7) = a (.wire 18 3) ∧
    a (.wire 19 15) = bselect (a (.virt 287)) (a (.virt 51)) (a (.virt 47)) ∧
    a (.wire 19 23) = bselect (a (.virt 287)) (a (.virt 59)) (a (.virt 55)) ∧
    a (.wire 19 31) = bselect (a (.virt 288)) (a (.wire 19 23)) (a (.wire 19 15)) ∧
    a (.wire 19 31) = a (.wire 18 11) ∧
    a (.wire 19 39) = bselect (a (.virt 287)) (a (.virt 52)) (a (.virt 48)) ∧
    a (.wire 19 47) = bselect (a (.virt 287)) (a (.virt 60)) (a (.virt 56)) ∧
    a (.wire 19 55) = bselect (a (.virt 288)) (a (.wire 19 47)) (a (.wire 19 39)) ∧
    a (.wire 19 55) = a (.wire 18 19) ∧
    (a (.wire 23 12) = spongeHash perm [a (.virt 45), a (.virt 46), a (.virt 47), a (.virt 48), a (.virt 49), a (.virt 50), a (.virt 51), a (.virt 52), a (.virt 53), a (.virt 54), a (.virt 55), a (.virt 56), a (.virt 57), a (.virt 58), a (.virt 59), a (.virt 60)] 0 ∧ a (.wire 23 13) = spongeHash perm [a (.virt 45), a (.virt 46), a (.virt 47), a (.virt 48), a (.virt 49), a (.virt 50), a (.virt 51), a (.virt 52), a (.virt 53), a (.virt 54), a (.virt 55), a (.virt 56), a (.virt 57), a (.virt 58), a (.virt 59), a (.virt 60)] 1 ∧ a (.wire 23 14) = spongeHash perm [a (.virt 45), a (.virt 46), a (.virt 47), a (.virt 48), a (.virt 49), a (.virt 50), a (.virt 51), a (.virt 52), a (.virt 53), a (.virt 54), a (.virt 55), a (.virt 56), a (.virt 57), a (.virt 58), a (.virt 59), a (.virt 60)] 2 ∧ a (.wire 23 15) = spongeHash perm [a (.virt 45), a (.virt 46), a (.virt 47), a (.virt 48), a (.virt 49), a (.virt 50), a (.virt 51), a (.virt 52), a (.virt 53), a (.virt 54), a (.virt 55), a (.virt 56), a (.virt 57), a (.virt 58), a (.virt 59), a (.virt 60)] 3) ∧
    a (.wire 24 3) = bselect (a (.virt 14)) (a (.wire 23 12)) (a (.wire 14 55))) ∧
    (a (.wire 24 11) = bselect (a (.virt 14)) (a (.wire 23 13)) (a (.wire 18 3)) ∧
    a (.wire 24 19) = bselect (a (.virt 14)) (a (.wire 23 14)) (a (.wire 18 11)) ∧
    a (.wire 24 27) = bselect (a (.virt 14)) (a (.wire 23 15)) (a (.wire 18 19)) ∧
    a (.wire 24 35) = bselect (a (.virt 289)) (a (.virt 65)) (a (.virt 61)) ∧
    a (.wire 24 43) = bselect (a (.virt 289)) (a (.virt 73)) (a (.virt 69)) ∧
    a (.wire 24 51) = bselect (a (.virt 290)) (a (.wire 24 43)) (a (.wire 24 35)) ∧
    a (.wire 24 51) = a (.wire 24 3) ∧
    a (.wire 24 59) = bselect (a (.virt 289)) (a (.virt 66)) (a (.virt 62)) ∧
    a (.wire 25 7) = bselect (a (.virt 289)) (a (.virt 74)) (a (.virt 70)) ∧
    a (.wire 25 15) = bselect (a (.virt 290)) (a (.wire 25 7)) (a (.wire 24 59)) ∧
    a (.wire 25 15) = a (.wire 24 11) ∧
    a (.wire 25 23) = bselect (a (.virt 289)) (a (.virt 67)) (a (.virt 63)) ∧
    a (.wire 25 31) = bselect (a (.virt 289)) (a (.virt 75)) (a (.virt 71)) ∧
    a (.wire 25 39) = bselect (a (.virt 290)) (a (.wire 25 31)) (a (.wire 25 23)) ∧
    a (.wire 25 39) = a (.wire 24 19) ∧
    a (.wire 25 47) = bselect (a (.virt 289)) (a (.virt 68)) (a (.virt 64)) ∧
    a (.wire 25 55) = bselect (a (.virt 289)) (a (.virt 76)) (a (.virt 72)) ∧
    a (.wire 26 3) = bselect (a (.virt 290)) (a (.wire 25 55)) (a (.wire 25 47)) ∧
    a (.wire 26 3) = a (.wire 24 27) ∧
    (a (.wire 29 12) = spongeHash perm [a (.virt 61), a (.virt 62), a (.virt 63), a (.virt 64), a (.virt 65), a (.virt 66), a (.virt 67), a (.virt 68), a (.virt 69), a (.virt 70), a (.virt 71), a (.virt 72), a (.virt 73), a (.virt 74), a (.virt 75), a (.virt 76)] 0 ∧ a (.wire 29 13) = spongeHash perm [a (.virt 61), a (.virt 62), a (.virt 63), a (.virt 64), a (.virt 65), a (.virt 66), a (.virt 67), a (.virt 68), a (.virt 69), a (.virt 70), a (.virt 71), a (.virt 72), a (.virt 73), a (.virt 74), a (.virt 75), a (.virt 76)] 1 ∧ a (.wire 29 14) = spongeHash perm [a (.virt 61), a (.virt 62), a (.virt 63), a (.virt 64), a (.virt 65), a (.virt 66), a (.virt 67), a (.virt 68), a (.virt 69), a (.virt 70), a (.virt 71), a (.virt 72), a (.virt 73), a (.virt 74), a (.virt 75), a (.virt 76)] 2 ∧ a (.wire 29 15) = spongeHash perm [a (.virt 61), a (.virt 62), a (.virt 63), a (.virt 64), a (.virt 65), a (.virt 66), a (.virt 67), a (.virt 68), a (.virt 69), a (.virt 70), a (.virt 71), a (.virt 72), a (.virt 73), a (.virt 74), a (.virt 75), a (.virt 76)] 3) ∧
    a (.wire 26 11) = bselect (a (.virt 15)) (a (.wire 29 12)) (a (.wire 24 3)) ∧
    a (.wire 26 19) = bselect (a (.virt 15)) (a (.wire 29 13)) (a (.wire 24 11)) ∧
    a (.wire 26 27) = bselect (a (.virt 15)) (a (.wire 29 14)) (a (.wire 24 19)) ∧
    a (.wire 26 35) = bselect (a (.virt 15)) (a (.wire 29 15)) (a (.wire 24 27)) ∧
    a (.wire 26 43) = bselect (a (.virt 291)) (a (.virt 81)) (a (.virt 77)) ∧
    a (.wire 26 51) = bselect (a (.virt 291)) (a (.virt 89)) (a (.virt 85)) ∧
    a (.wire 26 59) = bselect (a (.virt 292)) (a (.wire 26 51)) (a (.wire 26 43)) ∧
    a (.wire 26 59) = a (.wire 26 11) ∧
    a (.wire 30 7) = bselect (a (.virt 291)) (a (.virt 82)) (a (.virt 78)) ∧
    a (.wire 30 15) = bselect (a (.virt 291)) (a (.virt 90)) (a (.virt 86)) ∧
    a (.wire 30 23) = bselect (a (.virt 292)) (a (.wire 30 15)) (a (.wire 30 7)) ∧
    a (.wire 30 23) = a (.wire 26 19)) ∧
    (a (.wire 30 31) = bselect (a (.virt 291)) (a (.virt 83)) (a (.virt 79)) ∧
    a (.wire 30 39) = bselect (a (.virt 291)) (a (.virt 91)) (a (.virt 87)) ∧
    a (.wire 30 47) = bselect (a (.virt 292)) (a (.wire 30 39)) (a (.wire 30 31)) ∧
    a (.wire 30 47) = a (.wire 26 27) ∧
    a (.wire 30 55) = bselect (a (.virt 291)) (a (.virt 84)) (a (.virt 80)) ∧
    a (.wire 31 3) = bselect (a (.virt 291)) (a (.virt 92)) (a (.virt 88)) ∧
    a (.wire 31 11) = bselect (a (.virt 292)) (a (.wire 31 3)) (a (.wire 30 55)) ∧
    a (.wire 31 11) = a (.wire 26 35) ∧
    (a (.wire 35 12) = spongeHash perm [a (.virt 77), a (.virt 78), a (.virt 79), a (.virt 80), a (.virt 81), a (.virt 82), a (.virt 83), a (.virt 84), a (.virt 85), a (.virt 86), a (.virt 87), a (.virt 88), a (.virt 89), a (.virt 90), a (.virt 91), a (.virt 92)] 0 ∧ a (.wire 35 13) = spongeHash perm [a (.virt 77), a (.virt 78), a (.virt 79), a (.virt 80), a (.virt 81), a (.virt 82), a (.virt 83), a (.virt 84), a (.virt 85), a (.virt 86), a (.virt 87), a (.virt 88), a (.virt 89), a (.virt 90), a (.virt 91), a (.virt 92)] 1 ∧ a (.wire 35 14) = spongeHash perm [a (.virt 77), a (.virt 78), a (.virt 79), a (.virt 80), a (.virt 81), a (.virt 82), a (.virt 83), a (.virt 84), a (.virt 85), a (.virt 86), a (.virt 87), a (.virt 88), a (.virt 89), a (.virt 90), a (.virt 91), a (.virt 92)] 2 ∧ a (.wire 35 15) = spongeHash perm [a (.virt 77), a (.virt 78), a (.virt 79), a (.virt 80), a (.virt 81), a (.virt 82), a (.virt 83), a (.virt 84), a (.virt 85), a (.virt 86), a (.virt 87), a (.virt 88), a (.virt 89), a (.virt 90), a (.virt 91), a (.virt 92)] 3) ∧
    a (.wire 31 19) = bselect (a (.virt 16)) (a (.wire 35 12)) (a (.wire 26 11)) ∧
    a (.wire 31 27) = bselect (a (.virt 16)) (a (.wire 35 13)) (a (.wire 26 19)) ∧
    a (.wire 31 35) = bselect (a (.virt 16)) (a (.wire 35 14)) (a (.wire 26 27)) ∧
    a (.wire 31 43) = bselect (a (.virt 16)) (a (.wire 35 15)) (a (.wire 26 35)) ∧
    a (.wire 31 51) = bselect (a (.virt 293)) (a (.virt 97)) (a (.virt 93)) ∧
    a (.wire 31 59) = bselect (a (.virt 293)) (a (.virt 105)) (a (.virt 101)) ∧
    a (.wire 36 7) = bselect (a (.virt 294)) (a (.wire 31 59)) (a (.wire 31 51)) ∧
    a (.wire 36 7) = a (.wire 31 19) ∧
    a (.wire 36 15) = bselect (a (.virt 293)) (a (.virt 98)) (a (.virt 94)) ∧
    a (.wire 36 23) = bselect (a (.virt 293)) (a (.virt 106)) (a (.virt 102)) ∧
    a (.wire 36 31) = bselect (a (.virt 294)) (a (.wire 36 23)) (a (.wire 36 15)) ∧
    a (.wire 36 31) = a (.wire 31 27) ∧
    a (.wire 36 39) = bselect (a (.virt 293)) (a (.virt 99)) (a (.virt 95)) ∧
    a (.wire 36 47) = bselect (a (.virt 293)) (a (.virt 107)) (a (.virt 103)) ∧
    a (.wire 36 55) = bselect (a (.virt 294)) (a (.wire 36 47)) (a (.wire 36 39)) ∧
    a (.wire 36 55) = a (.wire 31 35) ∧
    a (.wire 37 3) = bselect (a (.virt 293)) (a (.virt 100)) (a (.virt 96)) ∧
    a (.wire 37 11) = bselect (a (.virt 293)) (a (.virt 108)) (a (.virt 104)) ∧
    a (.wire 37 19) = bselect (a (.virt 294)) (a (.wire 37 11)) (a (.wire 37 3)) ∧
    a (.wire 37 19) = a (.wire 31 43) ∧
    (a (.wire 41 12) = spongeHash perm [a (.virt 93), a (.virt 94), a (.virt 95), a (.virt 96), a (.virt 97), a (.virt 98), a (.virt 99), a (.virt 100), a (.virt 101), a (.virt 102), a (.virt 103), a (.virt 104), a (.virt 105), a (.virt 106), a (.virt 107), a (.virt 108)] 0 ∧ a (.wire 41 13) = spongeHash perm [a (.virt 93), a (.virt 94), a (.virt 95), a (.virt 96), a (.virt 97), a (.virt 98), a (.virt 99), a (.virt 100), a (.virt 101), a (.virt 102), a (.virt 103), a (.virt 104), a (.virt 105), a (.virt 106), a (.virt 107), a (.virt 108)] 1 ∧ a (.wire 41 14) = spongeHash perm [a (.virt 93), a (.virt 94), a (.virt 95), a (.virt 96), a (.virt 97), a (.virt 98), a (.virt 99), a (.virt 100), a (.virt 101), a (.virt 102), a (.virt 103), a (.virt 104), a (.virt 105), a (.virt 106), a (.virt 107), a (.virt 108)] 2 ∧ a (.wire 41 15) = spongeHash perm [a (.virt 93), a (.virt 94), a (.virt 95), a (.virt 96), a (.virt 97), a (.virt 98), a (.virt 99), a (.virt 100), a (.virt 101), a (.virt 102), a (.virt 103), a (.virt 104), a (.virt 105), a (.virt 106), a (.virt 107), a (.virt 108)] 3) ∧
    a (.wire 37 27) = bselect (a (.virt 17)) (a (.wire 41 12)) (a (.wire 31 19)) ∧
    a (.wire 37 35) = bselect (a (.virt 17)) (a (.wire 41 13)) (a (.wire 31 27))) ∧
    (a (.wire 37 43) = bselect (a (.virt 17)) (a (.wire 41 14)) (a (.wire 31 35)) ∧
    a (.wire 37 51) = bselect (a (.virt 17)) (a (.wire 41 15)) (a (.wire 31 43)) ∧
    a (.wire 37 59) = bselect (a (.virt 295)) (a (.virt 113)) (a (.virt 109)) ∧
    a (.wire 42 7) = bselect (a (.virt 295)) (a (.virt 121)) (a (.virt 117)) ∧
    a (.wire 42 15) = bselect (a (.virt 296)) (a (.wire 42 7)) (a (.wire 37 59)) ∧
    a (.wire 42 15) = a (.wire 37 27) ∧
    a (.wire 42 23) = bselect (a (.virt 295)) (a (.virt 114)) (a (.virt 110)) ∧
    a (.wire 42 31) = bselect (a (.virt 295)) (a (.virt 122)) (a (.virt 118)) ∧
    a (.wire 42 39) = bselect (a (.virt 296)) (a (.wire 42 31)) (a (.wire 42 23)) ∧
    a (.wire 42 39) = a (.wire 37 35) ∧
    a (.wire 42 47) = bselect (a (.virt 295)) (a (.virt 115)) (a (.virt 111)) ∧
    a (.wire 42 55) = bselect (a (.virt 295)) (a (.virt 123)) (a (.virt 119)) ∧
    a (.wire 43 3) = bselect (a (.virt 296)) (a (.wire 42 55)) (a (.wire 42 47)) ∧
    a (.wire 43 3) = a (.wire 37 43) ∧
    a (.wire 43 11) = bselect (a (.virt 295)) (a (.virt 116)) (a (.virt 112)) ∧
    a (.wire 43 19) = bselect (a (.virt 295)) (a (.virt 124)) (a (.virt 120)) ∧
    a (.wire 43 27) = bselect (a (.virt 296)) (a (.wire 43 19)) (a (.wire 43 11)) ∧
    a (.wire 43 27) = a (.wire 37 51) ∧
    (a (.wire 46 12) = spongeHash perm [a (.virt 109), a (.virt 110), a (.virt 111), a (.virt 112), a (.virt 113), a (.virt 114), a (.virt 115), a (.virt 116), a (.virt 117), a (.virt 118), a (.virt 119), a (.virt 120), a (.virt 121), a (.virt 122), a (.virt 123), a (.virt 124)] 0 ∧ a (.wire 46 13) = spongeHash perm [a (.virt 109), a (.virt 110), a (.virt 111), a (.virt 112), a (.virt 113), a (.virt 114), a (.virt 115), a (.virt 116), a (.virt 117), a (.virt 118), a (.virt 119), a (.virt 120), a (.virt 121), a (.virt 122), a (.virt 123), a (.virt 124)] 1 ∧ a (.wire 46 14) = spongeHash perm [a (.virt 109), a (.virt 110), a (.virt 111), a (.virt 112), a (.virt 113), a (.virt 114), a (.virt 115), a (.virt 116), a (.virt 117), a (.virt 118), a (.virt 119), a (.virt 120), a (.virt 121), a (.virt 122), a (.virt 123), a (.virt 124)] 2 ∧ a (.wire 46 15) = spongeHash perm [a (.virt 109), a (.virt 110), a (.virt 111), a (.virt 112), a (.virt 113), a (.virt 114), a (.virt 115), a (.virt 116), a (.virt 117), a (.virt 118), a (.virt 119), a (.virt 120), a (.virt 121), a (.virt 122), a (.virt 123), a (.virt 124)] 3) ∧
    a (.wire 43 35) = bselect (a (.virt 18)) (a (.wire 46 12)) (a (.wire 37 27)) ∧
    a (.wire 43 43) = bselect (a (.virt 18)) (a (.wire 46 13)) (a (.wire 37 35)) ∧
    a (.wire 43 51) = bselect (a (.virt 18)) (a (.wire 46 14)) (a (.wire 37 43)) ∧
    a (.wire 43 59) = bselect (a (.virt 18)) (a (.wire 46 15)) (a (.wire 37 51)) ∧
    a (.wire 47 7) = bselect (a (.virt 297)) (a (.virt 129)) (a (.virt 125)) ∧
    a (.wire 47 15) = bselect (a (.virt 297)) (a (.virt 137)) (a (.virt 133)) ∧
    a (.wire 47 23) = bselect (a (.virt 298)) (a (.wire 47 15)) (a (.wire 47 7)) ∧
    a (.wire 47 23) = a (.wire 43 35) ∧
    a (.wire 47 31) = bselect (a (.virt 297)) (a (.virt 130)) (a (.virt 126)) ∧
    a (.wire 47 39) = bselect (a (.virt 297)) (a (.virt 138)) (a (.virt 134)) ∧
    a (.wire 47 47) = bselect (a (.virt 298)) (a (.wire 47 39)) (a (.wire 47 31)) ∧
    a (.wire 47 47) = a (.wire 43 43) ∧
    a (.wire 47 55) = bselect (a (.virt 297)) (a (.virt 131)) (a (.virt 127))) ∧
    (a (.wire 48 3) = bselect (a (.virt 297)) (a (.virt 139)) (a (.virt 135)) ∧
    a (.wire 48 11) = bselect (a (.virt 298)) (a (.wire 48 3)) (a (.wire 47 55)) ∧
    a (.wire 48 11) = a (.wire 43 51) ∧
    a (.wire 48 19) = bselect (a (.virt 297)) (a (.virt 132)) (a (.virt 128)) ∧
    a (.wire 48 27) = bselect (a (.virt 297)) (a (.virt 140)) (a (.virt 136)) ∧
    a (.wire 48 35) = bselect (a (.virt 298)) (a (.wire 48 27)) (a (.wire 48 19)) ∧
    a (.wire 48 35) = a (.wire 43 59) ∧
    (a (.wire 52 12) = spongeHash perm [a (.virt 125), a (.virt 126), a (.virt 127), a (.virt 128), a (.virt 129), a (.virt 130), a (.virt 131), a (.virt 132), a (.virt 133), a (.virt 134), a (.virt 135), a (.virt 136), a (.virt 137), a (.virt 138), a (.virt 139), a (.virt 140)] 0 ∧ a (.wire 52 13) = spongeHash perm [a (.virt 125), a (.virt 126), a (.virt 127), a (.virt 128), a (.virt 129), a (.virt 130), a (.virt 131), a (.virt 132), a (.virt 133), a (.virt 134), a (.virt 135), a (.virt 136), a (.virt 137), a (.virt 138), a (.virt 139), a (.virt 140)] 1 ∧ a (.wire 52 14) = spongeHash perm [a (.virt 125), a (.virt 126), a (.virt 127), a (.virt 128), a (.virt 129), a (.virt 130), a (.virt 131), a (.virt 132), a (.virt 133), a (.virt 134), a (.virt 135), a (.virt 136), a (.virt 137), a (.virt 138), a (.virt 139), a (.virt 140)] 2 ∧ a (.wire 52 15) = spongeHash perm [a (.virt 125), a (.virt 126), a (.virt 127), a (.virt 128), a (.virt 129), a (.virt 130), a (.virt 131), a (.virt 132), a (.virt 133), a (.virt 134), a (.virt 135), a (.virt 136), a (.virt 137), a (.virt 138), a (.virt 139), a (.virt 140)] 3) ∧
    a (.wire 48 43) = bselect (a (.virt 19)) (a (.wire 52 12)) (a (.wire 43 35)) ∧
    a (.wire 48 51) = bselect (a (.virt 19)) (a (.wire 52 13)) (a (.wire 43 43)) ∧
    a (.wire 48 59) = bselect (a (.virt 19)) (a (.wire 52 14)) (a (.wire 43 51)) ∧
    a (.wire 53 7) = bselect (a (.virt 19)) (a (.wire 52 15)) (a (.wire 43 59)) ∧
    a (.wire 53 15) = bselect (a (.virt 299)) (a (.virt 145)) (a (.virt 141)) ∧
    a (.wire 53 23) = bselect (a (.virt 299)) (a (.virt 153)) (a (.virt 149)) ∧
    a (.wire 53 31) = bselect (a (.virt 300)) (a (.wire 53 23)) (a (.wire 53 15)) ∧
    a (.wire 53 31) = a (.wire 48 43) ∧
    a (.wire 53 39) = bselect (a (.virt 299)) (a (.virt 146)) (a (.virt 142)) ∧
    a (.wire 53 47) = bselect (a (.virt 299)) (a (.virt 154)) (a (.virt 150)) ∧
    a (.wire 53 55) = bselect (a (.virt 300)) (a (.wire 53 47)) (a (.wire 53 39)) ∧
    a (.wire 53 55) = a (.wire 48 51) ∧
    a (.wire 54 3) = bselect (a (.virt 299)) (a (.virt 147)) (a (.virt 143)) ∧
    a (.wire 54 11) = bselect (a (.virt 299)) (a (.virt 155)) (a (.virt 151)) ∧
    a (.wire 54 19) = bselect (a (.virt 300)) (a (.wire 54 11)) (a (.wire 54 3)) ∧
    a (.wire 54 19) = a (.wire 48 59) ∧
    a (.wire 54 27) = bselect (a (.virt 299)) (a (.virt 148)) (a (.virt 144)) ∧
    a (.wire 54 35) = bselect (a (.virt 299)) (a (.virt 156)) (a (.virt 152)) ∧
    a (.wire 54 43) = bselect (a (.virt 300)) (a (.wire 54 35)) (a (.wire 54 27)) ∧
    a (.wire 54 43) = a (.wire 53 7) ∧
    (a (.wire 57 12) = spongeHash perm [a (.virt 141), a (.virt 142), a (.virt 143), a (.virt 144), a (.virt 145), a (.virt 146), a (.virt 147), a (.virt 148), a (.virt 149), a (.virt 150), a (.virt 151), a (.virt 152), a (.virt 153), a (.virt 154), a (.virt 155), a (.virt 156)] 0 ∧ a (.wire 57 13) = spongeHash perm [a (.virt 141), a (.virt 142), a (.virt 143), a (.virt 144), a (.virt 145), a (.virt 146), a (.virt 147), a (.virt 148), a (.virt 149), a (.virt 150), a (.virt 151), a (.virt 152), a (.virt 153), a (.virt 154), a (.virt 155), a (.virt 156)] 1 ∧ a (.wire 57 14) = spongeHash perm [a (.virt 141), a (.virt 142), a (.virt 143), a (.virt 144), a (.virt 145), a (.virt 146), a (.virt 147), a (.virt 148), a (.virt 149), a (.virt 150), a (.virt 151), a (.virt 152), a (.virt 153), a (.virt 154), a (.virt 155), a (.virt 156)] 2 ∧ a (.wire 57 15) = spongeHash perm [a (.virt 141), a (.virt 142), a (.virt 143), a (.virt 144), a (.virt 145), a (.virt 146), a (.virt 147), a (.virt 148), a (.virt 149), a (.virt 150), a (.virt 151), a (.virt 152), a (.virt 153), a (.virt 154), a (.virt 155), a (.virt 156)] 3) ∧
    a (.wire 54 51) = bselect (a (.virt 20)) (a (.wire 57 12)) (a (.wire 48 43)) ∧
    a (.wire 54 59) = bselect (a (.virt 20)) (a (.wire 57 13)) (a (.wire 48 51)) ∧
    a (.wire 58 7) = bselect (a (.virt 20)) (a (.wire 57 14)) (a (.wire 48 59))) ∧
    (a (.wire 58 15) = bselect (a (.virt 20)) (a (.wire 57 15)) (a (.wire 53 7)) ∧
    a (.wire 58 23) = bselect (a (.virt 301)) (a (.virt 161)) (a (.virt 157)) ∧
    a (.wire 58 31) = bselect (a (.virt 301)) (a (.virt 169)) (a (.virt 165)) ∧
    a (.wire 58 39) = bselect (a (.virt 302)) (a (.wire 58 31)) (a (.wire 58 23)) ∧
    a (.wire 58 39) = a (.wire 54 51) ∧
    a (.wire 58 47) = bselect (a (.virt 301)) (a (.virt 162)) (a (.virt 158)) ∧
    a (.wire 58 55) = bselect (a (.virt 301)) (a (.virt 170)) (a (.virt 166)) ∧
    a (.wire 59 3) = bselect (a (.virt 302)) (a (.wire 58 55)) (a (.wire 58 47)) ∧
    a (.wire 59 3) = a (.wire 54 59) ∧
    a (.wire 59 11) = bselect (a (.virt 301)) (a (.virt 163)) (a (.virt 159)) ∧
    a (.wire 59 19) = bselect (a (.virt 301)) (a (.virt 171)) (a (.virt 167)) ∧
    a (.wire 59 27) = bselect (a (.virt 302)) (a (.wire 59 19)) (a (.wire 59 11)) ∧
    a (.wire 59 27) = a (.wire 58 7) ∧
    a (.wire 59 35) = bselect (a (.virt 301)) (a (.virt 164)) (a (.virt 160)) ∧
    a (.wire 59 43) = bselect (a (.virt 301)) (a (.virt 172)) (a (.virt 168)) ∧
    a (.wire 59 51) = bselect (a (.virt 302)) (a (.wire 59 43)) (a (.wire 59 35)) ∧
    a (.wire 59 51) = a (.wire 58 15) ∧
    (a (.wire 63 12) = spongeHash perm [a (.virt 157), a (.virt 158), a (.virt 159), a (.virt 160), a (.virt 161), a (.virt 162), a (.virt 163), a (.virt 164), a (.virt 165), a (.virt 166), a (.virt 167), a (.virt 168), a (.virt 169), a (.virt 170), a (.virt 171), a (.virt 172)] 0 ∧ a (.wire 63 13) = spongeHash perm [a (.virt 157), a (.virt 158), a (.virt 159), a (.virt 160), a (.virt 161), a (.virt 162), a (.virt 163), a (.virt 164), a (.virt 165), a (.virt 166), a (.virt 167), a (.virt 168), a (.virt 169), a (.virt 170), a (.virt 171), a (.virt 172)] 1 ∧ a (.wire 63 14) = spongeHash perm [a (.virt 157), a (.virt 158), a (.virt 159), a (.virt 160), a (.virt 161), a (.virt 162), a (.virt 163), a (.virt 164), a (.virt 165), a (.virt 166), a (.virt 167), a (.virt 168), a (.virt 169), a (.virt 170), a (.virt 171), a (.virt 172)] 2 ∧ a (.wire 63 15) = spongeHash perm [a (.virt 157), a (.virt 158), a (.virt 159), a (.virt 160), a (.virt 161), a (.virt 162), a (.virt 163), a (.virt 164), a (.virt 165), a (.virt 166), a (.virt 167), a (.virt 168), a (.virt 169), a (.virt 170), a (.virt 171), a (.virt 172)] 3) ∧
    a (.wire 59 59) = bselect (a (.virt 21)) (a (.wire 63 12)) (a (.wire 54 51)) ∧
    a (.wire 64 7) = bselect (a (.virt 21)) (a (.wire 63 13)) (a (.wire 54 59)) ∧
    a (.wire 64 15) = bselect (a (.virt 21)) (a (.wire 63 14)) (a (.wire 58 7)) ∧
    a (.wire 64 23) = bselect (a (.virt 21)) (a (.wire 63 15)) (a (.wire 58 15)) ∧
    a (.wire 64 31) = bselect (a (.virt 303)) (a (.virt 177)) (a (.virt 173)) ∧
    a (.wire 64 39) = bselect (a (.virt 303)) (a (.virt 185)) (a (.virt 181)) ∧
    a (.wire 64 47) = bselect (a (.virt 304)) (a (.wire 64 39)) (a (.wire 64 31)) ∧
    a (.wire 64 47) = a (.wire 59 59) ∧
    a (.wire 64 55) = bselect (a (.virt 303)) (a (.virt 178)) (a (.virt 174)) ∧
    a (.wire 65 3) = bselect (a (.virt 303)) (a (.virt 186)) (a (.virt 182)) ∧
    a (.wire 65 11) = bselect (a (.virt 304)) (a (.wire 65 3)) (a (.wire 64 55)) ∧
    a (.wire 65 11) = a (.wire 64 7) ∧
    a (.wire 65 19) = bselect (a (.virt 303)) (a (.virt 179)) (a (.virt 175)) ∧
    a (.wire 65 27) = bselect (a (.virt 303)) (a (.virt 187)) (a (.virt 183))) ∧
    (a (.wire 65 35) = bselect (a (.virt 304)) (a (.wire 65 27)) (a (.wire 65 19)) ∧
    a (.wire 65 35) = a (.wire 64 15) ∧
    a (.wire 65 43) = bselect (a (.virt 303)) (a (.virt 180)) (a (.virt 176)) ∧
    a (.wire 65 51) = bselect (a (.virt 303)) (a (.virt 188)) (a (.virt 184)) ∧
    a (.wire 65 59) = bselect (a (.virt 304)) (a (.wire 65 51)) (a (.wire 65 43)) ∧
    a (.wire 65 59) = a (.wire 64 23) ∧
    (a (.wire 69 12) = spongeHash perm [a (.virt 173), a (.virt 174), a (.virt 175), a (.virt 176), a (.virt 177), a (.virt 178), a (.virt 179), a (.virt 180), a (.virt 181), a (.virt 182), a (.virt 183), a (.virt 184), a (.virt 185), a (.virt 186), a (.virt 187), a (.virt 188)] 0 ∧ a (.wire 69 13) = spongeHash perm [a (.virt 173), a (.virt 174), a (.virt 175), a (.virt 176), a (.virt 177), a (.virt 178), a (.virt 179), a (.virt 180), a (.virt 181), a (.virt 182), a (.virt 183), a (.virt 184), a (.virt 185), a (.virt 186), a (.virt 187), a (.virt 188)] 1 ∧ a (.wire 69 14) = spongeHash perm [a (.virt 173), a (.virt 174), a (.virt 175), a (.virt 176), a (.virt 177), a (.virt 178), a (.virt 179), a (.virt 180), a (.virt 181), a (.virt 182), a (.virt 183), a (.virt 184), a (.virt 185), a (.virt 186), a (.virt 187), a (.virt 188)] 2 ∧ a (.wire 69 15) = spongeHash perm [a (.virt 173), a (.virt 174), a (.virt 175), a (.virt 176), a (.virt 177), a (.virt 178), a (.virt 179), a (.virt 180), a (.virt 181), a (.virt 182), a (.virt 183), a (.virt 184), a (.virt 185), a (.virt 186), a (.virt 187), a (.virt 188)] 3) ∧
    a (.wire 70 7) = bselect (a (.virt 22)) (a (.wire 69 12)) (a (.wire 59 59)) ∧
    a (.wire 70 15) = bselect (a (.virt 22)) (a (.wire 69 13)) (a (.wire 64 7)) ∧
    a (.wire 70 23) = bselect (a (.virt 22)) (a (.wire 69 14)) (a (.wire 64 15)) ∧
    a (.wire 70 31) = bselect (a (.virt 22)) (a (.wire 69 15)) (a (.wire 64 23)) ∧
    a (.wire 70 39) = bselect (a (.virt 305)) (a (.virt 193)) (a (.virt 189)) ∧
    a (.wire 70 47) = bselect (a (.virt 305)) (a (.virt 201)) (a (.virt 197)) ∧
    a (.wire 70 55) = bselect (a (.virt 306)) (a (.wire 70 47)) (a (.wire 70 39)) ∧
    a (.wire 70 55) = a (.wire 70 7) ∧
    a (.wire 71 3) = bselect (a (.virt 305)) (a (.virt 194)) (a (.virt 190)) ∧
    a (.wire 71 11) = bselect (a (.virt 305)) (a (.virt 202)) (a (.virt 198)) ∧
    a (.wire 71 19) = bselect (a (.virt 306)) (a (.wire 71 11)) (a (.wire 71 3)) ∧
    a (.wire 71 19) = a (.wire 70 15) ∧
    a (.wire 71 27) = bselect (a (.virt 305)) (a (.virt 195)) (a (.virt 191)) ∧
    a (.wire 71 35) = bselect (a (.virt 305)) (a (.virt 203)) (a (.virt 199)) ∧
    a (.wire 71 43) = bselect (a (.virt 306)) (a (.wire 71 35)) (a (.wire 71 27)) ∧
    a (.wire 71 43) = a (.wire 70 23) ∧
    a (.wire 71 51) = bselect (a (.virt 305)) (a (.virt 196)) (a (.virt 192)) ∧
    a (.wire 71 59) = bselect (a (.virt 305)) (a (.virt 204)) (a (.virt 200)) ∧
    a (.wire 72 7) = bselect (a (.virt 306)) (a (.wire 71 59)) (a (.wire 71 51)) ∧
    a (.wire 72 7) = a (.wire 70 31) ∧
    (a (.wire 75 12) = spongeHash perm [a (.virt 189), a (.virt 190), a (.virt 191), a (.virt 192), a (.virt 193), a (.virt 194), a (.virt 195), a (.virt 196), a (.virt 197), a (.virt 198), a (.virt 199), a (.virt 200), a (.virt 201), a (.virt 202), a (.virt 203), a (.virt 204)] 0 ∧ a (.wire 75 13) = spongeHash perm [a (.virt 189), a (.virt 190), a (.virt 191), a (.virt 192), a (.virt 193), a (.virt 194), a (.virt 195), a (.virt 196), a (.virt 197), a (.virt 198), a (.virt 199), a (.virt 200), a (.virt 201), a (.virt 202), a (.virt 203), a (.virt 204)] 1 ∧ a (.wire 75 14) = spongeHash perm [a (.virt 189), a (.virt 190), a (.virt 191), a (.virt 192), a (.virt 193), a (.virt 194), a (.virt 195), a (.virt 196), a (.virt 197), a (.virt 198), a (.virt 199), a (.virt 200), a (.virt 201), a (.virt 202), a (.virt 203), a (.virt 204)] 2 ∧ a (.wire 75 15) = spongeHash perm [a (.virt 189), a (.virt 190), a (.virt 191), a (.virt 192), a (.virt 193), a (.virt 194), a (.virt 195), a (.virt 196), a (.virt 197), a (.virt 198), a (.virt 199), a (.virt 200), a (.virt 201), a (.virt 202), a (.virt 203), a (.virt 204)] 3) ∧
    a (.wire 72 15) = bselect (a (.virt 23)) (a (.wire 75 12)) (a (.wire 70 7)) ∧
    a (.wire 72 23) = bselect (a (.virt 23)) (a (.wire 75 13)) (a (.wire 70 15)) ∧
    a (.wire 72 31) = bselect (a (.virt 23)) (a (.wire 75 14)) (a (.wire 70 23)) ∧
    a (.wire 72 39) = bselect (a (.virt 23)) (a (.wire 75 15)) (a (.wire 70 31))) ∧
    (a (.wire 72 47) = bselect (a (.virt 307)) (a (.virt 209)) (a (.virt 205)) ∧
    a (.wire 72 55) = bselect (a (.virt 307)) (a (.virt 217)) (a (.virt 213)) ∧
    a (.wire 76 3) = bselect (a (.virt 308)) (a (.wire 72 55)) (a (.wire 72 47)) ∧
    a (.wire 76 3) = a (.wire 72 15) ∧
    a (.wire 76 11) = bselect (a (.virt 307)) (a (.virt 210)) (a (.virt 206)) ∧
    a (.wire 76 19) = bselect (a (.virt 307)) (a (.virt 218)) (a (.virt 214)) ∧
    a (.wire 76 27) = bselect (a (.virt 308)) (a (.wire 76 19)) (a (.wire 76 11)) ∧
    a (.wire 76 27) = a (.wire 72 23) ∧
    a (.wire 76 35) = bselect (a (.virt 307)) (a (.virt 211)) (a (.virt 207)) ∧
    a (.wire 76 43) = bselect (a (.virt 307)) (a (.virt 219)) (a (.virt 215)) ∧
    a (.wire 76 51) = bselect (a (.virt 308)) (a (.wire 76 43)) (a (.wire 76 35)) ∧
    a (.wire 76 51) = a (.wire 72 31) ∧
    a (.wire 76 59) = bselect (a (.virt 307)) (a (.virt 212)) (a (.virt 208)) ∧
    a (.wire 77 7) = bselect (a (.virt 307)) (a (.virt 220)) (a (.virt 216)) ∧
    a (.wire 77 15) = bselect (a (.virt 308)) (a (.wire 77 7)) (a (.wire 76 59)) ∧
    a (.wire 77 15) = a (.wire 72 39) ∧
    (a (.wire 81 12) = spongeHash perm [a (.virt 205), a (.virt 206), a (.virt 207), a (.virt 208), a (.virt 209), a (.virt 210), a (.virt 211), a (.virt 212), a (.virt 213), a (.virt 214), a (.virt 215), a (.virt 216), a (.virt 217), a (.virt 218), a (.virt 219), a (.virt 220)] 0 ∧ a (.wire 81 13) = spongeHash perm [a (.virt 205), a (.virt 206), a (.virt 207), a (.virt 208), a (.virt 209), a (.virt 210), a (.virt 211), a (.virt 212), a (.virt 213), a (.virt 214), a (.virt 215), a (.virt 216), a (.virt 217), a (.virt 218), a (.virt 219), a (.virt 220)] 1 ∧ a (.wire 81 14) = spongeHash perm [a (.virt 205), a (.virt 206), a (.virt 207), a (.virt 208), a (.virt 209), a (.virt 210), a (.virt 211), a (.virt 212), a (.virt 213), a (.virt 214), a (.virt 215), a (.virt 216), a (.virt 217), a (.virt 218), a (.virt 219), a (.virt 220)] 2 ∧ a (.wire 81 15) = spongeHash perm [a (.virt 205), a (.virt 206), a (.virt 207), a (.virt 208), a (.virt 209), a (.virt 210), a (.virt 211), a (.virt 212), a (.virt 213), a (.virt 214), a (.virt 215), a (.virt 216), a (.virt 217), a (.virt 218), a (.virt 219), a (.virt 220)] 3) ∧
    a (.wire 77 23) = bselect (a (.virt 24)) (a (.wire 81 12)) (a (.wire 72 15)) ∧
    a (.wire 77 31) = bselect (a (.virt 24)) (a (.wire 81 13)) (a (.wire 72 23)) ∧
    a (.wire 77 39) = bselect (a (.virt 24)) (a (.wire 81 14)) (a (.wire 72 31)) ∧
    a (.wire 77 47) = bselect (a (.virt 24)) (a (.wire 81 15)) (a (.wire 72 39)) ∧
    a (.wire 77 55) = bselect (a (.virt 309)) (a (.virt 225)) (a (.virt 221)) ∧
    a (.wire 82 3) = bselect (a (.virt 309)) (a (.virt 233)) (a (.virt 229)) ∧
    a (.wire 82 11) = bselect (a (.virt 310)) (a (.wire 82 3)) (a (.wire 77 55)) ∧
    a (.wire 82 11) = a (.wire 77 23) ∧
    a (.wire 82 19) = bselect (a (.virt 309)) (a (.virt 226)) (a (.virt 222)) ∧
    a (.wire 82 27) = bselect (a (.virt 309)) (a (.virt 234)) (a (.virt 230)) ∧
    a (.wire 82 35) = bselect (a (.virt 310)) (a (.wire 82 27)) (a (.wire 82 19)) ∧
    a (.wire 82 35) = a (.wire 77 31) ∧
    a (.wire 82 43) = bselect (a (.virt 309)) (a (.virt 227)) (a (.virt 223)) ∧
    a (.wire 82 51) = bselect (a (.virt 309)) (a (.virt 235)) (a (.virt 231)) ∧
    a (.wire 82 59) = bselect (a (.virt 310)) (a (.wire 82 51)) (a (.wire 82 43))) ∧
    (a (.wire 82 59) = a (.wire 77 39) ∧
    a (.wire 83 7) = bselect (a (.virt 309)) (a (.virt 228)) (a (.virt 224)) ∧
    a (.wire 83 15) = bselect (a (.virt 309)) (a (.virt 236)) (a (.virt 232)) ∧
    a (.wire 83 23) = bselect (a (.virt 310)) (a (.wire 83 15)) (a (.wire 83 7)) ∧
    a (.wire 83 23) = a (.wire 77 47) ∧
    (a (.wire 86 12) = spongeHash perm [a (.virt 221), a (.virt 222), a (.virt 223), a (.virt 224), a (.virt 225), a (.virt 226), a (.virt 227), a (.virt 228), a (.virt 229), a (.virt 230), a (.virt 231), a (.virt 232), a (.virt 233), a (.virt 234), a (.virt 235), a (.virt 236)] 0 ∧ a (.wire 86 13) = spongeHash perm [a (.virt 221), a (.virt 222), a (.virt 223), a (.virt 224), a (.virt 225), a (.virt 226), a (.virt 227), a (.virt 228), a (.virt 229), a (.virt 230), a (.virt 231), a (.virt 232), a (.virt 233), a (.virt 234), a (.virt 235), a (.virt 236)] 1 ∧ a (.wire 86 14) = spongeHash perm [a (.virt 221), a (.virt 222), a (.virt 223), a (.virt 224), a (.virt 225), a (.virt 226), a (.virt 227), a (.virt 228), a (.virt 229), a (.virt 230), a (.virt 231), a (.virt 232), a (.virt 233), a (.virt 234), a (.virt 235), a (.virt 236)] 2 ∧ a (.wire 86 15) = spongeHash perm [a (.virt 221), a (.virt 222), a (.virt 223), a (.virt 224), a (.virt 225), a (.virt 226), a (.virt 227), a (.virt 228), a (.virt 229), a (.virt 230), a (.virt 231), a (.virt 232), a (.virt 233), a (.virt 234), a (.virt 235), a (.virt 236)] 3) ∧
    a (.wire 83 31) = bselect (a (.virt 25)) (a (.wire 86 12)) (a (.wire 77 23)) ∧
    a (.wire 83 39) = bselect (a (.virt 25)) (a (.wire 86 13)) (a (.wire 77 31)) ∧
    a (.wire 83 47) = bselect (a (.virt 25)) (a (.wire 86 14)) (a (.wire 77 39)) ∧
    a (.wire 83 55) = bselect (a (.virt 25)) (a (.wire 86 15)) (a (.wire 77 47)) ∧
    a (.wire 87 3) = bselect (a (.virt 311)) (a (.virt 241)) (a (.virt 237)) ∧
    a (.wire 87 11) = bselect (a (.virt 311)) (a (.virt 249)) (a (.virt 245)) ∧
    a (.wire 87 19) = bselect (a (.virt 312)) (a (.wire 87 11)) (a (.wire 87 3)) ∧
    a (.wire 87 19) = a (.wire 83 31) ∧
    a (.wire 87 27) = bselect (a (.virt 311)) (a (.virt 242)) (a (.virt 238)) ∧
    a (.wire 87 35) = bselect (a (.virt 311)) (a (.virt 250)) (a (.virt 246)) ∧
    a (.wire 87 43) = bselect (a (.virt 312)) (a (.wire 87 35)) (a (.wire 87 27)) ∧
    a (.wire 87 43) = a (.wire 83 39) ∧
    a (.wire 87 51) = bselect (a (.virt 311)) (a (.virt 243)) (a (.virt 239)) ∧
    a (.wire 87 59) = bselect (a (.virt 311)) (a (.virt 251)) (a (.virt 247)) ∧
    a (.wire 88 7) = bselect (a (.virt 312)) (a (.wire 87 59)) (a (.wire 87 51)) ∧
    a (.wire 88 7) = a (.wire 83 47) ∧
    a (.wire 88 15) = bselect (a (.virt 311)) (a (.virt 244)) (a (.virt 240)) ∧
    a (.wire 88 23) = bselect (a (.virt 311)) (a (.virt 252)) (a (.virt 248)) ∧
    a (.wire 88 31) = bselect (a (.virt 312)) (a (.wire 88 23)) (a (.wire 88 15)) ∧
    a (.wire 88 31) = a (.wire 83 55) ∧
    (a (.wire 92 12) = spongeHash perm [a (.virt 237), a (.virt 238), a (.virt 239), a (.virt 240), a (.virt 241), a (.virt 242), a (.virt 243), a (.virt 244), a (.virt 245), a (.virt 246), a (.virt 247), a (.virt 248), a (.virt 249), a (.virt 250), a (.virt 251), a (.virt 252)] 0 ∧ a (.wire 92 13) = spongeHash perm [a (.virt 237), a (.virt 238), a (.virt 239), a (.virt 240), a (.virt 241), a (.virt 242), a (.virt 243), a (.virt 244), a (.virt 245), a (.virt 246), a (.virt 247), a (.virt 248), a (.virt 249), a (.virt 250), a (.virt 251), a (.virt 252)] 1 ∧ a (.wire 92 14) = spongeHash perm [a (.virt 237), a (.virt 238), a (.virt 239), a (.virt 240), a (.virt 241), a (.virt 242), a (.virt 243), a (.virt 244), a (.virt 245), a (.virt 246), a (.virt 247), a (.virt 248), a (.virt 249), a (.virt 250), a (.virt 251), a (.virt 252)] 2 ∧ a (.wire 92 15) = spongeHash perm [a (.virt 237), a (.virt 238), a (.virt 239), a (.virt 240), a (.virt 241), a (.virt 242), a (.virt 243), a (.virt 244), a (.virt 245), a (.virt 246), a (.virt 247), a (.virt 248), a (.virt 249), a (.virt 250), a (.virt 251), a (.virt 252)] 3) ∧
    a (.wire 88 39) = bselect (a (.virt 26)) (a (.wire 92 12)) (a (.wire 83 31)) ∧
    a (.wire 88 47) = bselect (a (.virt 26)) (a (.wire 92 13)) (a (.wire 83 39)) ∧
    a (.wire 88 55) = bselect (a (.virt 26)) (a (.wire 92 14)) (a (.wire 83 47)) ∧
    a (.wire 93 3) = bselect (a (.virt 26)) (a (.wire 92 15)) (a (.wire 83 55)) ∧
    a (.wire 93 11) = bselect (a (.virt 313)) (a (.virt 257)) (a (.virt 253))) ∧
    (a (.wire 93 19) = bselect (a (.virt 313)) (a (.virt 265)) (a (.virt 261)) ∧
    a (.wire 93 27) = bselect (a (.virt 314)) (a (.wire 93 19)) (a (.wire 93 11)) ∧
    a (.wire 93 27) = a (.wire 88 39) ∧
    a (.wire 93 35) = bselect (a (.virt 313)) (a (.virt 258)) (a (.virt 254)) ∧
    a (.wire 93 43) = bselect (a (.virt 313)) (a (.virt 266)) (a (.virt 262)) ∧
    a (.wire 93 51) = bselect (a (.virt 314)) (a (.wire 93 43)) (a (.wire 93 35)) ∧
    a (.wire 93 51) = a (.wire 88 47) ∧
    a (.wire 93 59) = bselect (a (.virt 313)) (a (.virt 259)) (a (.virt 255)) ∧
    a (.wire 94 7) = bselect (a (.virt 313)) (a (.virt 267)) (a (.virt 263)) ∧
    a (.wire 94 15) = bselect (a (.virt 314)) (a (.wire 94 7)) (a (.wire 93 59)) ∧
    a (.wire 94 15) = a (.wire 88 55) ∧
    a (.wire 94 23) = bselect (a (.virt 313)) (a (.virt 260)) (a (.virt 256)) ∧
    a (.wire 94 31) = bselect (a (.virt 313)) (a (.virt 268)) (a (.virt 264)) ∧
    a (.wire 94 39) = bselect (a (.virt 314)) (a (.wire 94 31)) (a (.wire 94 23)) ∧
    a (.wire 94 39) = a (.wire 93 3) ∧
    (a (.wire 98 12) = spongeHash perm [a (.virt 253), a (.virt 254), a (.virt 255), a (.virt 256), a (.virt 257), a (.virt 258), a (.virt 259), a (.virt 260), a (.virt 261), a (.virt 262), a (.virt 263), a (.virt 264), a (.virt 265), a (.virt 266), a (.virt 267), a (.virt 268)] 0 ∧ a (.wire 98 13) = spongeHash perm [a (.virt 253), a (.virt 254), a (.virt 255), a (.virt 256), a (.virt 257), a (.virt 258), a (.virt 259), a (.virt 260), a (.virt 261), a (.virt 262), a (.virt 263), a (.virt 264), a (.virt 265), a (.virt 266), a (.virt 267), a (.virt 268)] 1 ∧ a (.wire 98 14) = spongeHash perm [a (.virt 253), a (.virt 254), a (.virt 255), a (.virt 256), a (.virt 257), a (.virt 258), a (.virt 259), a (.virt 260), a (.virt 261), a (.virt 262), a (.virt 263), a (.virt 264), a (.virt 265), a (.virt 266), a (.virt 267), a (.virt 268)] 2 ∧ a (.wire 98 15) = spongeHash perm [a (.virt 253), a (.virt 254), a (.virt 255), a (.virt 256), a (.virt 257), a (.virt 258), a (.virt 259), a (.virt 260), a (.virt 261), a (.virt 262), a (.virt 263), a (.virt 264), a (.virt 265), a (.virt 266), a (.virt 267), a (.virt 268)] 3) ∧
    a (.wire 94 47) = bselect (a (.virt 27)) (a (.wire 98 12)) (a (.wire 88 39)) ∧
    a (.wire 94 55) = bselect (a (.virt 27)) (a (.wire 98 13)) (a (.wire 88 47)) ∧
    a (.wire 99 3) = bselect (a (.virt 27)) (a (.wire 98 14)) (a (.wire 88 55)) ∧
    a (.wire 99 11) = bselect (a (.virt 27)) (a (.wire 98 15)) (a (.wire 93 3)) ∧
    a (.wire 99 19) = bselect (a (.virt 315)) (a (.virt 273)) (a (.virt 269)) ∧
    a (.wire 99 27) = bselect (a (.virt 315)) (a (.virt 281)) (a (.virt 277)) ∧
    a (.wire 99 35) = bselect (a (.virt 316)) (a (.wire 99 27)) (a (.wire 99 19)) ∧
    a (.wire 99 35) = a (.wire 94 47) ∧
    a (.wire 99 43) = bselect (a (.virt 315)) (a (.virt 274)) (a (.virt 270)) ∧
    a (.wire 99 51) = bselect (a (.virt 315)) (a (.virt 282)) (a (.virt 278)) ∧
    a (.wire 99 59) = bselect (a (.virt 316)) (a (.wire 99 51)) (a (.wire 99 43)) ∧
    a (.wire 99 59) = a (.wire 94 55) ∧
    a (.wire 100 7) = bselect (a (.virt 315)) (a (.virt 275)) (a (.virt 271)) ∧
    a (.wire 100 15) = bselect (a (.virt 315)) (a (.virt 283)) (a (.virt 279)) ∧
    a (.wire 100 23) = bselect (a (.virt 316)) (a (.wire 100 15)) (a (.wire 100 7)) ∧
    a (.wire 100 23) = a (.wire 99 3)) ∧
    (a (.wire 100 31) = bselect (a (.virt 315)) (a (.virt 276)) (a (.virt 272)) ∧
    a (.wire 100 39) = bselect (a (.virt 315)) (a (.virt 284)) (a (.virt 280)) ∧
    a (.wire 100 47) = bselect (a (.virt 316)) (a (.wire 100 39)) (a (.wire 100 31)) ∧
    a (.wire 100 47) = a (.wire 99 11) ∧
    (a (.wire 103 12) = spongeHash perm [a (.virt 269), a (.virt 270), a (.virt 271), a (.virt 272), a (.virt 273), a (.virt 274), a (.virt 275), a (.virt 276), a (.virt 277), a (.virt 278), a (.virt 279), a (.virt 280), a (.virt 281), a (.virt 282), a (.virt 283), a (.virt 284)] 0 ∧ a (.wire 103 13) = spongeHash perm [a (.virt 269), a (.virt 270), a (.virt 271), a (.virt 272), a (.virt 273), a (.virt 274), a (.virt 275), a (.virt 276), a (.virt 277), a (.virt 278), a (.virt 279), a (.virt 280), a (.virt 281), a (.virt 282), a (.virt 283), a (.virt 284)] 1 ∧ a (.wire 103 14) = spongeHash perm [a (.virt 269), a (.virt 270), a (.virt 271), a (.virt 272), a (.virt 273), a (.virt 274), a (.virt 275), a (.virt 276), a (.virt 277), a (.virt 278), a (.virt 279), a (.virt 280), a (.virt 281), a (.virt 282), a (.virt 283), a (.virt 284)] 2 ∧ a (.wire 103 15) = spongeHash perm [a (.virt 269), a (.virt 270), a (.virt 271), a (.virt 272), a (.virt 273), a (.virt 274), a (.virt 275), a (.virt 276), a (.virt 277), a (.virt 278), a (.virt 279), a (.virt 280), a (.virt 281), a (.virt 282), a (.virt 283), a (.virt 284)] 3) ∧
    a (.wire 100 55) = bselect (a (.virt 28)) (a (.wire 103 12)) (a (.wire 94 47)) ∧
    a (.wire 104 3) = bselect (a (.virt 28)) (a (.wire 103 13)) (a (.wire 94 55)) ∧
    a (.wire 104 11) = bselect (a (.virt 28)) (a (.wire 103 14)) (a (.wire 99 3)) ∧
    a (.wire 104 19) = bselect (a (.virt 28)) (a (.wire 103 15)) (a (.wire 99 11)) ∧
    rangeCheck (a (.virt 343)) 32 ∧
    a (.virt 321) = a (.virt 331) ∧
    a (.virt 322) = a (.virt 332) ∧
    a (.virt 323) = a (.virt 333) ∧
    a (.virt 324) = a (.virt 334) ∧
    a (.virt 325) = a (.virt 5) ∧
    a (.virt 326) = a (.virt 6) ∧
    a (.virt 327) = a (.virt 1) ∧
    a (.virt 328) = a (.virt 2) ∧
    a (.virt 329) = a (.virt 3) ∧
    a (.virt 330) = a (.virt 4) ∧
    a (.virt 352) = a (.virt 8) ∧
    a (.virt 353) = a (.virt 9) ∧
    a (.virt 354) = a (.virt 10) ∧
    a (.virt 355) = a (.virt 11) ∧
    IsEqual (a (.virt 335)) (a (.virt 13)) (a (.virt 388)) (a (.virt 389)) ∧
    IsEqual (a (.virt 336)) (a (.virt 13)) (a (.virt 390)) (a (.virt 391)) ∧
    IsEqual (a (.virt 337)) (a (.virt 13)) (a (.virt 392)) (a (.virt 393)) ∧
    IsEqual (a (.virt 338)) (a (.virt 13)) (a (.virt 394)) (a (.virt 395)) ∧
    a (.wire 106 35) = band (a (.virt 388)) (a (.virt 390)) ∧
    a (.wire 106 39) = band (a (.virt 392)) (a (.virt 394)) ∧
    a (.wire 106 43) = band (a (.wire 106 35)) (a (.wire 106 39)) ∧
    a (.wire 104 55) = a (.virt 386) - a (.wire 106 43)) ∧
    (a (.wire 106 47) = a (.wire 106 43) * a (.virt 7) ∧
    a (.wire 106 47) = a (.virt 13) ∧
    (a (.wire 108 12) = spongeHash perm [a (.virt 396), a (.virt 397), a (.virt 386), a (.virt 321), a (.virt 322), a (.virt 323), a (.virt 324), a (.virt 325), a (.virt 326)] 0 ∧ a (.wire 108 13) = spongeHash perm [a (.virt 396), a (.virt 397), a (.virt 386), a (.virt 321), a (.virt 322), a (.virt 323), a (.virt 324), a (.virt 325), a (.virt 326)] 1 ∧ a (.wire 108 14) = spongeHash perm [a (.virt 396), a (.virt 397), a (.virt 386), a (.virt 321), a (.virt 322), a (.virt 323), a (.virt 324), a (.virt 325), a (.virt 326)] 2 ∧ a (.wire 108 15) = spongeHash perm [a (.virt 396), a (.virt 397), a (.virt 386), a (.virt 321), a (.virt 322), a (.virt 323), a (.virt 324), a (.virt 325), a (.virt 326)] 3) ∧
    (a (.wire 109 12) = spongeHash perm [a (.wire 108 12), a (.wire 108 13), a (.wire 108 14), a (.wire 108 15)] 0 ∧ a (.wire 109 13) = spongeHash perm [a (.wire 108 12), a (.wire 108 13), a (.wire 108 14), a (.wire 108 15)] 1 ∧ a (.wire 109 14) = spongeHash perm [a (.wire 108 12), a (.wire 108 13), a (.wire 108 14), a (.wire 108 15)] 2 ∧ a (.wire 109 15) = spongeHash perm [a (.wire 108 12), a (.wire 108 13), a (.wire 108 14), a (.wire 108 15)] 3) ∧
    a (.wire 104 59) = a (.virt 317) - a (.wire 109 12) ∧
    a (.wire 106 51) = a (.wire 104 59) * a (.wire 104 55) ∧
    a (.wire 106 51) = a (.virt 13) ∧
    a (.wire 110 3) = a (.virt 318) - a (.wire 109 13) ∧
    a (.wire 106 55) = a (.wire 110 3) * a (.wire 104 55) ∧
    a (.wire 106 55) = a (.virt 13) ∧
    a (.wire 110 7) = a (.virt 319) - a (.wire 109 14) ∧
    a (.wire 106 59) = a (.wire 110 7) * a (.wire 104 55) ∧
    a (.wire 106 59) = a (.virt 13) ∧
    a (.wire 110 11) = a (.virt 320) - a (.wire 109 15) ∧
    a (.wire 111 3) = a (.wire 110 11) * a (.wire 104 55) ∧
    a (.wire 111 3) = a (.virt 13) ∧
    (a (.wire 120 12) = spongeHash perm [a (.virt 339), a (.virt 340), a (.virt 341), a (.virt 342), a (.virt 343), a (.virt 344), a (.virt 345), a (.virt 346), a (.virt 347), a (.virt 348), a (.virt 349), a (.virt 350), a (.virt 351), a (.virt 352), a (.virt 353), a (.virt 354), a (.virt 355), a (.virt 356), a (.virt 357), a (.virt 358), a (.virt 359), a (.virt 360), a (.virt 361), a (.virt 362), a (.virt 363), a (.virt 364), a (.virt 365), a (.virt 366), a (.virt 367), a (.virt 368), a (.virt 369), a (.virt 370), a (.virt 371), a (.virt 372), a (.virt 373), a (.virt 374), a (.virt 375), a (.virt 376), a (.virt 377), a (.virt 378), a (.virt 379), a (.virt 380), a (.virt 381), a (.virt 382), a (.virt 383)] 0 ∧ a (.wire 120 13) = spongeHash perm [a (.virt 339), a (.virt 340), a (.virt 341), a (.virt 342), a (.virt 343), a (.virt 344), a (.virt 345), a (.virt 346), a (.virt 347), a (.virt 348), a (.virt 349), a (.virt 350), a (.virt 351), a (.virt 352), a (.virt 353), a (.virt 354), a (.virt 355), a (.virt 356), a (.virt 357), a (.virt 358), a (.virt 359), a (.virt 360), a (.virt 361), a (.virt 362), a (.virt 363), a (.virt 364), a (.virt 365), a (.virt 366), a (.virt 367), a (.virt 368), a (.virt 369), a (.virt 370), a (.virt 371), a (.virt 372), a (.virt 373), a (.virt 374), a (.virt 375), a (.virt 376), a (.virt 377), a (.virt 378), a (.virt 379), a (.virt 380), a (.virt 381), a (.virt 382), a (.virt 383)] 1 ∧ a (.wire 120 14) = spongeHash perm [a (.virt 339), a (.virt 340), a (.virt 341), a (.virt 342), a (.virt 343), a (.virt 344), a (.virt 345), a (.virt 346), a (.virt 347), a (.virt 348), a (.virt 349), a (.virt 350), a (.virt 351), a (.virt 352), a (.virt 353), a (.virt 354), a (.virt 355), a (.virt 356), a (.virt 357), a (.virt 358), a (.virt 359), a (.virt 360), a (.virt 361), a (.virt 362), a (.virt 363), a (.virt 364), a (.virt 365), a (.virt 366), a (.virt 367), a (.virt 368), a (.virt 369), a (.virt 370), a (.virt 371), a (.virt 372), a (.virt 373), a (.virt 374), a (.virt 375), a (.virt 376), a (.virt 377), a (.virt 378), a (.virt 379), a (.virt 380), a (.virt 381), a (.virt 382), a (.virt 383)] 2 ∧ a (.wire 120 15) = spongeHash perm [a (.virt 339), a (.virt 340), a (.virt 341), a (.virt 342), a (.virt 343), a (.virt 344), a (.virt 345), a (.virt 346), a (.virt 347), a (.virt 348), a (.virt 349), a (.virt 350), a (.virt 351), a (.virt 352), a (.virt 353), a (.virt 354), a (.virt 355), a (.virt 356), a (.virt 357), a (.virt 358), a (.virt 359), a (.virt 360), a (.virt 361), a (.virt 362), a (.virt 363), a (.virt 364), a (.virt 365), a (.virt 366), a (.virt 367), a (.virt 368), a (.virt 369), a (.virt 370), a (.virt 371), a (.virt 372), a (.virt 373), a (.virt 374), a (.virt 375), a (.virt 376), a (.virt 377), a (.virt 378), a (.virt 379), a (.virt 380), a (.virt 381), a (.virt 382), a (.virt 383)] 3) ∧
    a (.wire 110 15) = a (.virt 335) - a (.wire 120 12) ∧
    a (.wire 111 7) = a (.wire 110 15) * a (.wire 104 55) ∧
    a (.wire 111 7) = a (.virt 13) ∧
    a (.wire 110 19) = a (.virt 336) - a (.wire 120 13) ∧
    a (.wire 111 11) = a (.wire 110 19) * a (.wire 104 55) ∧
    a (.wire 111 11) = a (.virt 13) ∧
    a (.wire 110 23) = a (.virt 337) - a (.wire 120 14) ∧
    a (.wire 111 15) = a (.wire 110 23) * a (.wire 104 55) ∧
    a (.wire 111 15) = a (.virt 13) ∧
    a (.wire 110 27) = a (.virt 338) - a (.wire 120 15) ∧
    a (.wire 111 19) = a (.wire 110 27) * a (.wire 104 55) ∧
    a (.wire 111 19) = a (.virt 13) ∧
    a (.wire 110 31) = a (.wire 100 55) - a (.virt 8) ∧
    a (.wire 111 23) = a (.wire 110 31) * a (.wire 104 55) ∧
    a (.wire 111 23) = a (.virt 13)) ∧
    (a (.wire 110 35) = a (.wire 104 3) - a (.virt 9) ∧
    a (.wire 111 27) = a (.wire 110 35) * a (.wire 104 55) ∧
    a (.wire 111 27) = a (.virt 13) ∧
    a (.wire 110 39) = a (.wire 104 11) - a (.virt 10) ∧
    a (.wire 111 31) = a (.wire 110 39) * a (.wire 104 55) ∧
    a (.wire 111 31) = a (.virt 13) ∧
    a (.wire 110 43) = a (.wire 104 19) - a (.virt 11) ∧
    a (.wire 111 35) = a (.wire 110 43) * a (.wire 104 55) ∧
    a (.wire 111 35) = a (.virt 13)) :=
  ⟨⟨leafCircuit_f0 a h, leafCircuit_f1 a h, leafCircuit_f2 a h, leafCircuit_f3 a h, leafCircuit_f4 a h, leafCircuit_f5 a h, leafCircuit_f6 a h, leafCircuit_f7 a h, leafCircuit_f8 a h, leafCircuit_f9 a h, leafCircuit_f10 a h, leafCircuit_f11 a h, leafCircuit_f12 a h, leafCircuit_f13 a h, leafCircuit_f14 a h, leafCircuit_f15 a h, leafCircuit_f16 a h, leafCircuit_f17 a h, leafCircuit_f18 a h, leafCircuit_f19 a h, leafCircuit_f20 a h, leafCircuit_f21 a h, leafCircuit_f22 a h, leafCircuit_f23 a h, leafCircuit_f24 a h, leafCircuit_f25 a h, leafCircuit_f26 a h, leafCircuit_f27 a h, leafCircuit_f28 a h, leafCircuit_f29 a h, leafCircuit_f30 a h, leafCircuit_f31 a h⟩, ⟨leafCircuit_f32 a h, leafCircuit_f33 a h, leafCircuit_f34 a h, leafCircuit_f35 a h, leafCircuit_f36 a h, leafCircuit_f37 a h, leafCircuit_f38 a h, leafCircuit_f39 a h, leafCircuit_f40 a h, leafCircuit_f41 a h, leafCircuit_f42 a h, leafCircuit_f43 a h, leafCircuit_f44 a h, leafCircuit_f45 a h, leafCircuit_f46 a h, leafCircuit_f47 a h, leafCircuit_f48 perm a h hp, leafCircuit_f49 perm a h hp, leafCircuit_f50 a h, leafCircuit_f51 a h, leafCircuit_f52 a h, leafCircuit_f53 a h, leafCircuit_f54 a h, leafCircuit_f55 a h, leafCircuit_f56 a h, leafCircuit_f57 a h, leafCircuit_f58 perm a h hp, leafCircuit_f59 a h, leafCircuit_f60 a h, leafCircuit_f61 a h, leafCircuit_f62 a h, leafCircuit_f63 a h⟩, ⟨leafCircuit_f64 a h, leafCircuit_f65 a h, leafCircuit_f66 a h, leafCircuit_f67 a h, leafCircuit_f68 a h, leafCircuit_f69 a h, leafCircuit_f70 a h, leafCircuit_f71 a h, leafCircuit_f72 a h, leafCircuit_f73 a h, leafCircuit_f74 a h, leafCircuit_f75 a h, leafCircuit_f76 a h, leafCircuit_f77 a h, leafCircuit_f78 a h, leafCircuit_f79 a h, leafCircuit_f80 a h, leafCircuit_f81 a h, leafCircuit_f82 a h, leafCircuit_f83 a h, leafCircuit_f84 a h, leafCircuit_f85 a h, leafCircuit_f86 a h, leafCircuit_f87 a h, leafCircuit_f88 a h, leafCircuit_f89 a h, leafCircuit_f90 a h, leafCircuit_f91 a h, leafCircuit_f92 a h, leafCircuit_f93 a h, leafCircuit_f94 a h, leafCircuit_f95 a h⟩, ⟨leafCircuit_f96 a h, leafCircuit_f97 a h, leafCircuit_f98 a h, leafCircuit_f99 a h, leafCircuit_f100 a h, leafCircuit_f101 a h, leafCircuit_f102 a h, leafCircuit_f103 a h, leafCircuit_f104 a h, leafCircuit_f105 perm a h hp, leafCircuit_f106 a h, leafCircuit_f107 a h, leafCircuit_f108 a h, leafCircuit_f109 a h, leafCircuit_f110 a h, leafCircuit_f111 a h, leafCircuit_f112 a h, leafCircuit_f113 a h, leafCircuit_f114 a h, leafCircuit_f115 a h, leafCircuit_f116 a h, leafCircuit_f117 a h, leafCircuit_f118 a h, leafCircuit_f119 a h, leafCircuit_f120 a h, leafCircuit_f121 a h, leafCircuit_f122 a h, leafCircuit_f123 a h, leafCircuit_f124 a h, leafCircuit_f125 a h, leafCircuit_f126 perm a h hp, leafCircuit_f127 a h⟩, ⟨leafCircuit_f128 a h, leafCircuit_f129 a h, leafCircuit_f130 a h, leafCircuit_f131 a h, leafCircuit_f132 a h, leafCircuit_f133 a h, leafCircuit_f134 a h, leafCircuit_f135 a h, leafCircuit_f136 a h, leafCircuit_f137 a h, leafCircuit_f138 a h, leafCircuit_f139 a h, leafCircuit_f140 a h, leafCircuit_f141 a h, leafCircuit_f142 a h, leafCircuit_f143 a h, leafCircuit_f144 a h, leafCircuit_f145 a h, leafCircuit_f146 a h, leafCircuit_f147 perm a h hp, leafCircuit_f148 a h, leafCircuit_f149 a h, leafCircuit_f150 a h, leafCircuit_f151 a h, leafCircuit_f152 a h, leafCircuit_f153 a h, leafCircuit_f154 a h, leafCircuit_f155 a h, leafCircuit_f156 a h, leafCircuit_f157 a h, leafCircuit_f158 a h, leafCircuit_f159 a h⟩, ⟨leafCircuit_f160 a h, leafCircuit_f161 a h, leafCircuit_f162 a h, leafCircuit_f163 a h, leafCircuit_f164 a h, leafCircuit_f165 a h, leafCircuit_f166 a h, leafCircuit_f167 a h, leafCircuit_f168 perm a h hp, leafCircuit_f169 a h, leafCircuit_f170 a h, leafCircuit_f171 a h, leafCircuit_f172 a h, leafCircuit_f173 a h, leafCircuit_f174 a h, leafCircuit_f175 a h, leafCircuit_f176 a h, leafCircuit_f177 a h, leafCircuit_f178 a h, leafCircuit_f179 a h, leafCircuit_f180 a h, leafCircuit_f181 a h, leafCircuit_f182 a h, leafCircuit_f183 a h, leafCircuit_f184 a h, leafCircuit_f185 a h, leafCircuit_f186 a h, leafCircuit_f187 a h, leafCircuit_f188 a h, leafCircuit_f189 perm a h hp, leafCircuit_f190 a h, leafCircuit_f191 a h⟩, ⟨leafCircuit_f192 a h, leafCircuit_f193 a h, leafCircuit_f194 a h, leafCircuit_f195 a h, leafCircuit_f196 a h, leafCircuit_f197 a h, leafCircuit_f198 a h, leafCircuit_f199 a h, leafCircuit_f200 a h, leafCircuit_f201 a h, leafCircuit_f202 a h, leafCircuit_f203 a h, leafCircuit_f204 a h, leafCircuit_f205 a h, leafCircuit_f206 a h, leafCircuit_f207 a h, leafCircuit_f208 a h, leafCircuit_f209 a h, leafCircuit_f210 perm a h hp, leafCircuit_f211 a h, leafCircuit_f212 a h, leafCircuit_f213 a h, leafCircuit_f214 a h, leafCircuit_f215 a h, leafCircuit_f216 a h, leafCircuit_f217 a h, leafCircuit_f218 a h, leafCircuit_f219 a h, leafCircuit_f220 a h, leafCircuit_f221 a h, leafCircuit_f222 a h, leafCircuit_f223 a h⟩, ⟨leafCircuit_f224 a h, leafCircuit_f225 a h, leafCircuit_f226 a h, leafCircuit_f227 a h, leafCircuit_f228 a h, leafCircuit_f229 a h, leafCircuit_f230 a h, leafCircuit_f231 perm a h hp, leafCircuit_f232 a h, leafCircuit_f233 a h, leafCircuit_f234 a h, leafCircuit_f235 a h, leafCircuit_f236 a h, leafCircuit_f237 a h, leafCircuit_f238 a h, leafCircuit_f239 a h, leafCircuit_f240 a h, leafCircuit_f241 a h, leafCircuit_f242 a h, leafCircuit_f243 a h, leafCircuit_f244 a h, leafCircuit_f245 a h, leafCircuit_f246 a h, leafCircuit_f247 a h, leafCircuit_f248 a h, leafCircuit_f249 a h, leafCircuit_f250 a h, leafCircuit_f251 a h, leafCircuit_f252 perm a h hp, leafCircuit_f253 a h, leafCircuit_f254 a h, leafCircuit_f255 a h⟩, ⟨leafCircuit_f256 a h, leafCircuit_f257 a h, leafCircuit_f258 a h, leafCircuit_f259 a h, leafCircuit_f260 a h, leafCircuit_f261 a h, leafCircuit_f262 a h, leafCircuit_f263 a h, leafCircuit_f264 a h, leafCircuit_f265 a h, leafCircuit_f266 a h, leafCircuit_f267 a h, leafCircuit_f268 a h, leafCircuit_f269 a h, leafCircuit_f270 a h, leafCircuit_f271 a h, leafCircuit_f272 a h, leafCircuit_f273 perm a h hp, leafCircuit_f274 a h, leafCircuit_f275 a h, leafCircuit_f276 a h, leafCircuit_f277 a h, leafCircuit_f278 a h, leafCircuit_f279 a h, leafCircuit_f280 a h, leafCircuit_f281 a h, leafCircuit_f282 a h, leafCircuit_f283 a h, leafCircuit_f284 a h, leafCircuit_f285 a h, leafCircuit_f286 a h, leafCircuit_f287 a h⟩, ⟨leafCircuit_f288 a h, leafCircuit_f289 a h, leafCircuit_f290 a h, leafCircuit_f291 a h, leafCircuit_f292 a h, leafCircuit_f293 a h, leafCircuit_f294 perm a h hp, leafCircuit_f295 a h, leafCircuit_f296 a h, leafCircuit_f297 a h, leafCircuit_f298 a h, leafCircuit_f299 a h, leafCircuit_f300 a h, leafCircuit_f301 a h, leafCircuit_f302 a h, leafCircuit_f303 a h, leafCircuit_f304 a h, leafCircuit_f305 a h, leafCircuit_f306 a h, leafCircuit_f307 a h, leafCircuit_f308 a h, leafCircuit_f309 a h, leafCircuit_f310 a h, leafCircuit_f311 a h, leafCircuit_f312 a h, leafCircuit_f313 a h, leafCircuit_f314 a h, leafCircuit_f315 perm a h hp, leafCircuit_f316 a h, leafCircuit_f317 a h, leafCircuit_f318 a h, leafCircuit_f319 a h⟩, ⟨leafCircuit_f320 a h, leafCircuit_f321 a h, leafCircuit_f322 a h, leafCircuit_f323 a h, leafCircuit_f324 a h, leafCircuit_f325 a h, leafCircuit_f326 a h, leafCircuit_f327 a h, leafCircuit_f328 a h, leafCircuit_f329 a h, leafCircuit_f330 a h, leafCircuit_f331 a h, leafCircuit_f332 a h, leafCircuit_f333 a h, leafCircuit_f334 a h, leafCircuit_f335 a h, leafCircuit_f336 perm a h hp, leafCircuit_f337 a h, leafCircuit_f338 a h, leafCircuit_f339 a h, leafCircuit_f340 a h, leafCircuit_f341 a h, leafCircuit_f342 a h, leafCircuit_f343 a h, leafCircuit_f344 a h, leafCircuit_f345 a h, leafCircuit_f346 a h, leafCircuit_f347 a h, leafCircuit_f348 a h, leafCircuit_f349 a h, leafCircuit_f350 a h, leafCircuit_f351 a h⟩, ⟨leafCircuit_f352 a h, leafCircuit_f353 a h, leafCircuit_f354 a h, leafCircuit_f355 a h, leafCircuit_f356 a h, leafCircuit_f357 perm a h hp, leafCircuit_f358 a h, leafCircuit_f359 a h, leafCircuit_f360 a h, leafCircuit_f361 a h, leafCircuit_f362 a h, leafCircuit_f363 a h, leafCircuit_f364 a h, leafCircuit_f365 a h, leafCircuit_f366 a h, leafCircuit_f367 a h, leafCircuit_f368 a h, leafCircuit_f369 a h, leafCircuit_f370 a h, leafCircuit_f371 a h, leafCircuit_f372 a h, leafCircuit_f373 a h, leafCircuit_f374 a h, leafCircuit_f375 a h, leafCircuit_f376 a h, leafCircuit_f377 a h, leafCircuit_f378 perm a h hp, leafCircuit_f379 a h, leafCircuit_f380 a h, leafCircuit_f381 a h, leafCircuit_f382 a h, leafCircuit_f383 a h⟩, ⟨leafCircuit_f384 a h, leafCircuit_f385 a h, leafCircuit_f386 a h, leafCircuit_f387 a h, leafCircuit_f388 a h, leafCircuit_f389 a h, leafCircuit_f390 a h, leafCircuit_f391 a h, leafCircuit_f392 a h, leafCircuit_f393 a h, leafCircuit_f394 a h, leafCircuit_f395 a h, leafCircuit_f396 a h, leafCircuit_f397 a h, leafCircuit_f398 a h, leafCircuit_f399 perm a h hp, leafCircuit_f400 a h, leafCircuit_f401 a h, leafCircuit_f402 a h, leafCircuit_f403 a h, leafCircuit_f404 a h, leafCircuit_f405 a h, leafCircuit_f406 a h, leafCircuit_f407 a h, leafCircuit_f408 a h, leafCircuit_f409 a h, leafCircuit_f410 a h, leafCircuit_f411 a h, leafCircuit_f412 a h, leafCircuit_f413 a h, leafCircuit_f414 a h, leafCircuit_f415 a h⟩, ⟨leafCircuit_f416 a h, leafCircuit_f417 a h, leafCircuit_f418 a h, leafCircuit_f419 a h, leafCircuit_f420 perm a h hp, leafCircuit_f421 a h, leafCircuit_f422 a h, leafCircuit_f423 a h, leafCircuit_f424 a h, leafCircuit_f425 a h, leafCircuit_f426 a h, leafCircuit_f427 a h, leafCircuit_f428 a h, leafCircuit_f429 a h, leafCircuit_f430 a h, leafCircuit_f431 a h, leafCircuit_f432 a h, leafCircuit_f433 a h, leafCircuit_f434 a h, leafCircuit_f435 a h, leafCircuit_f436 a h, leafCircuit_f437 a h, leafCircuit_f438 a h, leafCircuit_f439 a h, leafCircuit_f440 a h, leafCircuit_f441 a h, leafCircuit_f442 a h, leafCircuit_f443 a h, leafCircuit_f444 a h, leafCircuit_f445 a h, leafCircuit_f446 a h, leafCircuit_f447 a h⟩, ⟨leafCircuit_f448 a h, leafCircuit_f449 a h, leafCircuit_f450 perm a h hp, leafCircuit_f451 perm a h hp, leafCircuit_f452 a h, leafCircuit_f453 a h, leafCircuit_f454 a h, leafCircuit_f455 a h, leafCircuit_f456 a h, leafCircuit_f457 a h, leafCircuit_f458 a h, leafCircuit_f459 a h, leafCircuit_f460 a h, leafCircuit_f461 a h, leafCircuit_f462 a h, leafCircuit_f463 a h, leafCircuit_f464 perm a h hp, leafCircuit_f465 a h, leafCircuit_f466 a h, leafCircuit_f467 a h, leafCircuit_f468 a h, leafCircuit_f469 a h, leafCircuit_f470 a h, leafCircuit_f471 a h, leafCircuit_f472 a h, leafCircuit_f473 a h, leafCircuit_f474 a h, leafCircuit_f475 a h, leafCircuit_f476 a h, leafCircuit_f477 a h, leafCircuit_f478 a h, leafCircuit_f479 a h⟩, ⟨leafCircuit_f480 a h, leafCircuit_f481 a h, leafCircuit_f482 a h, leafCircuit_f483 a h, leafCircuit_f484 a h, leafCircuit_f485 a h, leafCircuit_f486 a h, leafCircuit_f487 a h, leafCircuit_f488 a h⟩⟩

end Plonky2Spec.Generated
