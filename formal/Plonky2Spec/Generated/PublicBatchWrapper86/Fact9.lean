/-
  AUTO-GENERATED — do not edit by hand.

  Part of `Plonky2Spec.Generated.PublicBatchWrapper86`, split out of the generated module
  so each Lean module elaborates in bounded memory.
  Regenerate with:

      cargo run -p qp-plonky2-constraint-exporter --bin export-constraints
-/
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.LinearCombination
import Plonky2Spec.WiringGadgets
import Plonky2Spec.Generated.PublicBatchWrapper86.CopyLemma

namespace Plonky2Spec.Generated

open Plonky2Spec.Wiring

set_option maxRecDepth 200000

set_option maxHeartbeats 0

set_option linter.all false

set_option Elab.async false

variable {p : ℕ} [Fact p.Prime]

theorem publicBatchWrapper86_f7826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 79) = a (.wire 31 75) * a (.virt 6112) := by
  have c36603 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36604 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36605 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_19
  simp only [← c36603, ← c36604, ← c36605] at e_578_19
  have hr := e_578_19
  linear_combination hr

theorem publicBatchWrapper86_f7827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 3) = a (.wire 31 75) * a (.virt 6113) := by
  have c36606 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36607 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36608 := (publicBatchWrapper86_copies1144 a h).1
  have e_579_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_0
  simp only [← c36606, ← c36607, ← c36608] at e_579_0
  have hr := e_579_0
  linear_combination hr

theorem publicBatchWrapper86_f7828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 7) = a (.wire 31 75) * a (.virt 6114) := by
  have c36609 := (publicBatchWrapper86_copies1144 a h).2.1
  have c36610 := (publicBatchWrapper86_copies1144 a h).2.2.1
  have c36611 := (publicBatchWrapper86_copies1144 a h).2.2.2.1
  have e_579_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_1
  simp only [← c36609, ← c36610, ← c36611] at e_579_1
  have hr := e_579_1
  linear_combination hr

theorem publicBatchWrapper86_f7829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 11) = a (.wire 31 75) * a (.virt 6115) := by
  have c36612 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.1
  have c36613 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.1
  have c36614 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.1
  have e_579_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_2
  simp only [← c36612, ← c36613, ← c36614] at e_579_2
  have hr := e_579_2
  linear_combination hr

theorem publicBatchWrapper86_f7830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 15) = a (.wire 31 75) * a (.virt 6116) := by
  have c36615 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.1
  have c36616 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.1
  have c36617 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.1
  have e_579_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_3
  simp only [← c36615, ← c36616, ← c36617] at e_579_3
  have hr := e_579_3
  linear_combination hr

theorem publicBatchWrapper86_f7831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 19) = a (.wire 31 75) * a (.virt 6117) := by
  have c36618 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36619 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36620 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_4
  simp only [← c36618, ← c36619, ← c36620] at e_579_4
  have hr := e_579_4
  linear_combination hr

theorem publicBatchWrapper86_f7832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 23) = a (.wire 31 75) * a (.virt 6118) := by
  have c36621 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36622 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36623 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_5
  simp only [← c36621, ← c36622, ← c36623] at e_579_5
  have hr := e_579_5
  linear_combination hr

theorem publicBatchWrapper86_f7833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 27) = a (.wire 31 75) * a (.virt 6119) := by
  have c36624 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36625 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36626 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_6
  simp only [← c36624, ← c36625, ← c36626] at e_579_6
  have hr := e_579_6
  linear_combination hr

theorem publicBatchWrapper86_f7834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 31) = a (.wire 31 75) * a (.virt 6120) := by
  have c36627 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36628 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36629 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_7
  simp only [← c36627, ← c36628, ← c36629] at e_579_7
  have hr := e_579_7
  linear_combination hr

theorem publicBatchWrapper86_f7835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 35) = a (.wire 31 75) * a (.virt 6121) := by
  have c36630 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36631 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36632 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_8
  simp only [← c36630, ← c36631, ← c36632] at e_579_8
  have hr := e_579_8
  linear_combination hr

theorem publicBatchWrapper86_f7836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 39) = a (.wire 31 75) * a (.virt 6122) := by
  have c36633 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36634 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36635 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_9
  simp only [← c36633, ← c36634, ← c36635] at e_579_9
  have hr := e_579_9
  linear_combination hr

theorem publicBatchWrapper86_f7837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 43) = a (.wire 31 75) * a (.virt 6123) := by
  have c36636 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36637 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36638 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_10
  simp only [← c36636, ← c36637, ← c36638] at e_579_10
  have hr := e_579_10
  linear_combination hr

theorem publicBatchWrapper86_f7838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 47) = a (.wire 31 75) * a (.virt 6124) := by
  have c36639 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36640 := (publicBatchWrapper86_copies1145 a h).1
  have c36641 := (publicBatchWrapper86_copies1145 a h).2.1
  have e_579_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_11
  simp only [← c36639, ← c36640, ← c36641] at e_579_11
  have hr := e_579_11
  linear_combination hr

theorem publicBatchWrapper86_f7839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 51) = a (.wire 31 75) * a (.virt 6125) := by
  have c36642 := (publicBatchWrapper86_copies1145 a h).2.2.1
  have c36643 := (publicBatchWrapper86_copies1145 a h).2.2.2.1
  have c36644 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.1
  have e_579_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_12
  simp only [← c36642, ← c36643, ← c36644] at e_579_12
  have hr := e_579_12
  linear_combination hr

theorem publicBatchWrapper86_f7840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 55) = a (.wire 31 75) * a (.virt 6126) := by
  have c36645 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.1
  have c36646 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.1
  have c36647 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.1
  have e_579_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_13
  simp only [← c36645, ← c36646, ← c36647] at e_579_13
  have hr := e_579_13
  linear_combination hr

theorem publicBatchWrapper86_f7841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 59) = a (.wire 31 75) * a (.virt 6127) := by
  have c36648 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.1
  have c36649 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.1
  have c36650 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_579_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_14
  simp only [← c36648, ← c36649, ← c36650] at e_579_14
  have hr := e_579_14
  linear_combination hr

theorem publicBatchWrapper86_f7842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 63) = a (.wire 31 75) * a (.virt 6128) := by
  have c36651 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36652 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36653 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_15
  simp only [← c36651, ← c36652, ← c36653] at e_579_15
  have hr := e_579_15
  linear_combination hr

theorem publicBatchWrapper86_f7843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 67) = a (.wire 31 75) * a (.virt 6129) := by
  have c36654 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36655 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36656 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_16
  simp only [← c36654, ← c36655, ← c36656] at e_579_16
  have hr := e_579_16
  linear_combination hr

theorem publicBatchWrapper86_f7844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 71) = a (.wire 31 75) * a (.virt 6130) := by
  have c36657 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36658 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36659 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_17
  simp only [← c36657, ← c36658, ← c36659] at e_579_17
  have hr := e_579_17
  linear_combination hr

theorem publicBatchWrapper86_f7845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 75) = a (.wire 31 75) * a (.virt 6131) := by
  have c36660 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36661 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36662 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_18
  simp only [← c36660, ← c36661, ← c36662] at e_579_18
  have hr := e_579_18
  linear_combination hr

theorem publicBatchWrapper86_f7846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 79) = a (.wire 31 75) * a (.virt 6132) := by
  have c36663 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36664 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36665 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_19
  simp only [← c36663, ← c36664, ← c36665] at e_579_19
  have hr := e_579_19
  linear_combination hr

theorem publicBatchWrapper86_f7847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 3) = a (.wire 31 75) * a (.virt 6133) := by
  have c36666 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36667 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36668 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_0
  simp only [← c36666, ← c36667, ← c36668] at e_580_0
  have hr := e_580_0
  linear_combination hr

theorem publicBatchWrapper86_f7848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 7) = a (.wire 31 75) * a (.virt 6134) := by
  have c36669 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36670 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36671 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_580_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_1
  simp only [← c36669, ← c36670, ← c36671] at e_580_1
  have hr := e_580_1
  linear_combination hr

theorem publicBatchWrapper86_f7849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 11) = a (.wire 31 75) * a (.virt 6135) := by
  have c36672 := (publicBatchWrapper86_copies1146 a h).1
  have c36673 := (publicBatchWrapper86_copies1146 a h).2.1
  have c36674 := (publicBatchWrapper86_copies1146 a h).2.2.1
  have e_580_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_2
  simp only [← c36672, ← c36673, ← c36674] at e_580_2
  have hr := e_580_2
  linear_combination hr

theorem publicBatchWrapper86_f7850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 15) = a (.wire 31 75) * a (.virt 6136) := by
  have c36675 := (publicBatchWrapper86_copies1146 a h).2.2.2.1
  have c36676 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.1
  have c36677 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.1
  have e_580_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_3
  simp only [← c36675, ← c36676, ← c36677] at e_580_3
  have hr := e_580_3
  linear_combination hr

theorem publicBatchWrapper86_f7851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 19) = a (.wire 31 75) * a (.virt 6137) := by
  have c36678 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.1
  have c36679 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.1
  have c36680 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.1
  have e_580_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_4
  simp only [← c36678, ← c36679, ← c36680] at e_580_4
  have hr := e_580_4
  linear_combination hr

theorem publicBatchWrapper86_f7852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 23) = a (.wire 31 75) * a (.virt 6138) := by
  have c36681 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.1
  have c36682 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36683 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_5
  simp only [← c36681, ← c36682, ← c36683] at e_580_5
  have hr := e_580_5
  linear_combination hr

theorem publicBatchWrapper86_f7853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 27) = a (.wire 31 75) * a (.virt 6139) := by
  have c36684 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36685 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36686 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_6
  simp only [← c36684, ← c36685, ← c36686] at e_580_6
  have hr := e_580_6
  linear_combination hr

theorem publicBatchWrapper86_f7854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 31) = a (.wire 31 75) * a (.virt 6140) := by
  have c36687 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36688 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36689 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_7
  simp only [← c36687, ← c36688, ← c36689] at e_580_7
  have hr := e_580_7
  linear_combination hr

theorem publicBatchWrapper86_f7855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 35) = a (.wire 31 75) * a (.virt 6141) := by
  have c36690 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36691 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36692 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_8
  simp only [← c36690, ← c36691, ← c36692] at e_580_8
  have hr := e_580_8
  linear_combination hr

theorem publicBatchWrapper86_f7856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 39) = a (.wire 31 75) * a (.virt 6142) := by
  have c36693 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36694 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36695 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_9
  simp only [← c36693, ← c36694, ← c36695] at e_580_9
  have hr := e_580_9
  linear_combination hr

theorem publicBatchWrapper86_f7857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 43) = a (.wire 31 75) * a (.virt 6143) := by
  have c36696 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36697 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36698 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_10
  simp only [← c36696, ← c36697, ← c36698] at e_580_10
  have hr := e_580_10
  linear_combination hr

theorem publicBatchWrapper86_f7858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 47) = a (.wire 31 75) * a (.virt 6144) := by
  have c36699 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36700 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36701 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_11
  simp only [← c36699, ← c36700, ← c36701] at e_580_11
  have hr := e_580_11
  linear_combination hr

theorem publicBatchWrapper86_f7859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 51) = a (.wire 31 75) * a (.virt 6145) := by
  have c36702 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36703 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36704 := (publicBatchWrapper86_copies1147 a h).1
  have e_580_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_12
  simp only [← c36702, ← c36703, ← c36704] at e_580_12
  have hr := e_580_12
  linear_combination hr

theorem publicBatchWrapper86_f7860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 55) = a (.wire 31 75) * a (.virt 6146) := by
  have c36705 := (publicBatchWrapper86_copies1147 a h).2.1
  have c36706 := (publicBatchWrapper86_copies1147 a h).2.2.1
  have c36707 := (publicBatchWrapper86_copies1147 a h).2.2.2.1
  have e_580_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_13
  simp only [← c36705, ← c36706, ← c36707] at e_580_13
  have hr := e_580_13
  linear_combination hr

theorem publicBatchWrapper86_f7861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 59) = a (.wire 31 75) * a (.virt 6147) := by
  have c36708 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.1
  have c36709 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.1
  have c36710 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.1
  have e_580_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_14
  simp only [← c36708, ← c36709, ← c36710] at e_580_14
  have hr := e_580_14
  linear_combination hr

theorem publicBatchWrapper86_f7862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 63) = a (.wire 31 75) * a (.virt 6148) := by
  have c36711 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.1
  have c36712 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.1
  have c36713 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.1
  have e_580_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_15
  simp only [← c36711, ← c36712, ← c36713] at e_580_15
  have hr := e_580_15
  linear_combination hr

theorem publicBatchWrapper86_f7863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 67) = a (.wire 31 75) * a (.virt 6149) := by
  have c36714 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36715 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36716 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_16
  simp only [← c36714, ← c36715, ← c36716] at e_580_16
  have hr := e_580_16
  linear_combination hr

theorem publicBatchWrapper86_f7864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 71) = a (.wire 31 75) * a (.virt 6150) := by
  have c36717 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36718 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36719 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_17
  simp only [← c36717, ← c36718, ← c36719] at e_580_17
  have hr := e_580_17
  linear_combination hr

theorem publicBatchWrapper86_f7865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 75) = a (.wire 31 75) * a (.virt 6151) := by
  have c36720 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36721 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36722 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_18
  simp only [← c36720, ← c36721, ← c36722] at e_580_18
  have hr := e_580_18
  linear_combination hr

theorem publicBatchWrapper86_f7866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 79) = a (.wire 31 75) * a (.virt 6152) := by
  have c36723 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36724 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36725 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_19
  simp only [← c36723, ← c36724, ← c36725] at e_580_19
  have hr := e_580_19
  linear_combination hr

theorem publicBatchWrapper86_f7867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 3) = a (.wire 31 75) * a (.virt 6153) := by
  have c36726 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36727 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36728 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_0
  simp only [← c36726, ← c36727, ← c36728] at e_581_0
  have hr := e_581_0
  linear_combination hr

theorem publicBatchWrapper86_f7868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 7) = a (.wire 31 75) * a (.virt 6154) := by
  have c36729 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36730 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36731 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_1
  simp only [← c36729, ← c36730, ← c36731] at e_581_1
  have hr := e_581_1
  linear_combination hr

theorem publicBatchWrapper86_f7869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 11) = a (.wire 31 75) * a (.virt 6155) := by
  have c36732 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36733 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36734 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_2
  simp only [← c36732, ← c36733, ← c36734] at e_581_2
  have hr := e_581_2
  linear_combination hr

theorem publicBatchWrapper86_f7870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 15) = a (.wire 31 75) * a (.virt 6156) := by
  have c36735 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36736 := (publicBatchWrapper86_copies1148 a h).1
  have c36737 := (publicBatchWrapper86_copies1148 a h).2.1
  have e_581_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_3
  simp only [← c36735, ← c36736, ← c36737] at e_581_3
  have hr := e_581_3
  linear_combination hr

theorem publicBatchWrapper86_f7871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 19) = a (.wire 31 75) * a (.virt 6157) := by
  have c36738 := (publicBatchWrapper86_copies1148 a h).2.2.1
  have c36739 := (publicBatchWrapper86_copies1148 a h).2.2.2.1
  have c36740 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.1
  have e_581_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_4
  simp only [← c36738, ← c36739, ← c36740] at e_581_4
  have hr := e_581_4
  linear_combination hr

theorem publicBatchWrapper86_f7872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 23) = a (.wire 31 75) * a (.virt 6158) := by
  have c36741 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.1
  have c36742 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.1
  have c36743 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.1
  have e_581_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_5
  simp only [← c36741, ← c36742, ← c36743] at e_581_5
  have hr := e_581_5
  linear_combination hr

theorem publicBatchWrapper86_f7873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 27) = a (.wire 31 75) * a (.virt 6159) := by
  have c36744 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.1
  have c36745 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.1
  have c36746 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_581_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_6
  simp only [← c36744, ← c36745, ← c36746] at e_581_6
  have hr := e_581_6
  linear_combination hr

theorem publicBatchWrapper86_f7874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 31) = a (.wire 31 75) * a (.virt 6160) := by
  have c36747 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36748 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36749 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_7
  simp only [← c36747, ← c36748, ← c36749] at e_581_7
  have hr := e_581_7
  linear_combination hr

theorem publicBatchWrapper86_f7875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 35) = a (.wire 31 75) * a (.virt 6161) := by
  have c36750 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36751 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36752 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_8
  simp only [← c36750, ← c36751, ← c36752] at e_581_8
  have hr := e_581_8
  linear_combination hr

theorem publicBatchWrapper86_f7876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 39) = a (.wire 31 75) * a (.virt 6162) := by
  have c36753 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36754 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36755 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_9
  simp only [← c36753, ← c36754, ← c36755] at e_581_9
  have hr := e_581_9
  linear_combination hr

theorem publicBatchWrapper86_f7877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 43) = a (.wire 31 75) * a (.virt 6163) := by
  have c36756 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36757 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36758 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_10
  simp only [← c36756, ← c36757, ← c36758] at e_581_10
  have hr := e_581_10
  linear_combination hr

theorem publicBatchWrapper86_f7878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 47) = a (.wire 31 75) * a (.virt 6164) := by
  have c36759 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36760 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36761 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_11
  simp only [← c36759, ← c36760, ← c36761] at e_581_11
  have hr := e_581_11
  linear_combination hr

theorem publicBatchWrapper86_f7879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 51) = a (.wire 31 75) * a (.virt 6165) := by
  have c36762 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36763 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36764 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_12
  simp only [← c36762, ← c36763, ← c36764] at e_581_12
  have hr := e_581_12
  linear_combination hr

theorem publicBatchWrapper86_f7880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 55) = a (.wire 31 75) * a (.virt 6166) := by
  have c36765 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36766 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36767 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_581_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_13
  simp only [← c36765, ← c36766, ← c36767] at e_581_13
  have hr := e_581_13
  linear_combination hr

theorem publicBatchWrapper86_f7881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 59) = a (.wire 31 75) * a (.virt 6167) := by
  have c36768 := (publicBatchWrapper86_copies1149 a h).1
  have c36769 := (publicBatchWrapper86_copies1149 a h).2.1
  have c36770 := (publicBatchWrapper86_copies1149 a h).2.2.1
  have e_581_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_14
  simp only [← c36768, ← c36769, ← c36770] at e_581_14
  have hr := e_581_14
  linear_combination hr

theorem publicBatchWrapper86_f7882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 63) = a (.wire 31 75) * a (.virt 6168) := by
  have c36771 := (publicBatchWrapper86_copies1149 a h).2.2.2.1
  have c36772 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.1
  have c36773 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.1
  have e_581_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_15
  simp only [← c36771, ← c36772, ← c36773] at e_581_15
  have hr := e_581_15
  linear_combination hr

theorem publicBatchWrapper86_f7883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 67) = a (.wire 31 75) * a (.virt 6169) := by
  have c36774 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.1
  have c36775 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.1
  have c36776 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.1
  have e_581_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_16
  simp only [← c36774, ← c36775, ← c36776] at e_581_16
  have hr := e_581_16
  linear_combination hr

theorem publicBatchWrapper86_f7884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 71) = a (.wire 33 31) * a (.virt 6210) := by
  have c36777 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.1
  have c36778 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36779 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_17
  simp only [← c36777, ← c36778, ← c36779] at e_581_17
  have hr := e_581_17
  linear_combination hr

theorem publicBatchWrapper86_f7885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 75) = a (.wire 33 31) * a (.virt 6211) := by
  have c36780 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36781 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36782 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_18
  simp only [← c36780, ← c36781, ← c36782] at e_581_18
  have hr := e_581_18
  linear_combination hr

theorem publicBatchWrapper86_f7886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 79) = a (.wire 33 31) * a (.virt 6212) := by
  have c36783 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36784 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36785 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_19
  simp only [← c36783, ← c36784, ← c36785] at e_581_19
  have hr := e_581_19
  linear_combination hr

theorem publicBatchWrapper86_f7887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 3) = a (.wire 33 31) * a (.virt 6213) := by
  have c36786 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36787 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36788 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_0
  simp only [← c36786, ← c36787, ← c36788] at e_582_0
  have hr := e_582_0
  linear_combination hr

theorem publicBatchWrapper86_f7888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 7) = a (.wire 33 31) * a (.virt 6214) := by
  have c36789 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36790 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36791 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_1
  simp only [← c36789, ← c36790, ← c36791] at e_582_1
  have hr := e_582_1
  linear_combination hr

theorem publicBatchWrapper86_f7889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 11) = a (.wire 33 31) * a (.virt 6215) := by
  have c36792 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36793 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36794 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_2
  simp only [← c36792, ← c36793, ← c36794] at e_582_2
  have hr := e_582_2
  linear_combination hr

theorem publicBatchWrapper86_f7890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 15) = a (.wire 33 31) * a (.virt 6216) := by
  have c36795 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36796 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36797 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_3
  simp only [← c36795, ← c36796, ← c36797] at e_582_3
  have hr := e_582_3
  linear_combination hr

theorem publicBatchWrapper86_f7891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 19) = a (.wire 33 31) * a (.virt 6217) := by
  have c36798 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36799 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36800 := (publicBatchWrapper86_copies1150 a h).1
  have e_582_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_4
  simp only [← c36798, ← c36799, ← c36800] at e_582_4
  have hr := e_582_4
  linear_combination hr

theorem publicBatchWrapper86_f7892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 23) = a (.wire 33 31) * a (.virt 6218) := by
  have c36801 := (publicBatchWrapper86_copies1150 a h).2.1
  have c36802 := (publicBatchWrapper86_copies1150 a h).2.2.1
  have c36803 := (publicBatchWrapper86_copies1150 a h).2.2.2.1
  have e_582_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_5
  simp only [← c36801, ← c36802, ← c36803] at e_582_5
  have hr := e_582_5
  linear_combination hr

theorem publicBatchWrapper86_f7893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 27) = a (.wire 33 31) * a (.virt 6219) := by
  have c36804 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.1
  have c36805 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.1
  have c36806 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.1
  have e_582_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_6
  simp only [← c36804, ← c36805, ← c36806] at e_582_6
  have hr := e_582_6
  linear_combination hr

theorem publicBatchWrapper86_f7894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 31) = a (.wire 33 31) * a (.virt 6220) := by
  have c36807 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.1
  have c36808 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.1
  have c36809 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.1
  have e_582_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_7
  simp only [← c36807, ← c36808, ← c36809] at e_582_7
  have hr := e_582_7
  linear_combination hr

theorem publicBatchWrapper86_f7895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 35) = a (.wire 33 31) * a (.virt 6221) := by
  have c36810 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36811 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36812 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_8
  simp only [← c36810, ← c36811, ← c36812] at e_582_8
  have hr := e_582_8
  linear_combination hr

theorem publicBatchWrapper86_f7896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 39) = a (.wire 33 31) * a (.virt 6222) := by
  have c36813 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36814 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36815 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_9
  simp only [← c36813, ← c36814, ← c36815] at e_582_9
  have hr := e_582_9
  linear_combination hr

theorem publicBatchWrapper86_f7897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 43) = a (.wire 33 31) * a (.virt 6223) := by
  have c36816 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36817 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36818 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_10
  simp only [← c36816, ← c36817, ← c36818] at e_582_10
  have hr := e_582_10
  linear_combination hr

theorem publicBatchWrapper86_f7898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 47) = a (.wire 33 31) * a (.virt 6224) := by
  have c36819 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36820 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36821 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_11
  simp only [← c36819, ← c36820, ← c36821] at e_582_11
  have hr := e_582_11
  linear_combination hr

theorem publicBatchWrapper86_f7899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 51) = a (.wire 33 31) * a (.virt 6225) := by
  have c36822 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36823 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36824 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_12
  simp only [← c36822, ← c36823, ← c36824] at e_582_12
  have hr := e_582_12
  linear_combination hr

theorem publicBatchWrapper86_f7900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 55) = a (.wire 33 31) * a (.virt 6226) := by
  have c36825 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36826 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36827 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_13
  simp only [← c36825, ← c36826, ← c36827] at e_582_13
  have hr := e_582_13
  linear_combination hr

theorem publicBatchWrapper86_f7901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 59) = a (.wire 33 31) * a (.virt 6227) := by
  have c36828 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36829 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36830 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_14
  simp only [← c36828, ← c36829, ← c36830] at e_582_14
  have hr := e_582_14
  linear_combination hr

theorem publicBatchWrapper86_f7902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 63) = a (.wire 33 31) * a (.virt 6228) := by
  have c36831 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36832 := (publicBatchWrapper86_copies1151 a h).1
  have c36833 := (publicBatchWrapper86_copies1151 a h).2.1
  have e_582_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_15
  simp only [← c36831, ← c36832, ← c36833] at e_582_15
  have hr := e_582_15
  linear_combination hr

theorem publicBatchWrapper86_f7903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 67) = a (.wire 33 31) * a (.virt 6229) := by
  have c36834 := (publicBatchWrapper86_copies1151 a h).2.2.1
  have c36835 := (publicBatchWrapper86_copies1151 a h).2.2.2.1
  have c36836 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.1
  have e_582_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_16
  simp only [← c36834, ← c36835, ← c36836] at e_582_16
  have hr := e_582_16
  linear_combination hr

theorem publicBatchWrapper86_f7904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 71) = a (.wire 33 31) * a (.virt 6230) := by
  have c36837 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.1
  have c36838 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.1
  have c36839 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.1
  have e_582_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_17
  simp only [← c36837, ← c36838, ← c36839] at e_582_17
  have hr := e_582_17
  linear_combination hr

theorem publicBatchWrapper86_f7905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 75) = a (.wire 33 31) * a (.virt 6231) := by
  have c36840 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.1
  have c36841 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.1
  have c36842 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_582_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_18
  simp only [← c36840, ← c36841, ← c36842] at e_582_18
  have hr := e_582_18
  linear_combination hr

theorem publicBatchWrapper86_f7906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 79) = a (.wire 33 31) * a (.virt 6232) := by
  have c36843 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36844 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36845 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_19
  simp only [← c36843, ← c36844, ← c36845] at e_582_19
  have hr := e_582_19
  linear_combination hr

theorem publicBatchWrapper86_f7907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 3) = a (.wire 33 31) * a (.virt 6233) := by
  have c36846 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36847 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36848 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_0
  simp only [← c36846, ← c36847, ← c36848] at e_583_0
  have hr := e_583_0
  linear_combination hr

theorem publicBatchWrapper86_f7908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 7) = a (.wire 33 31) * a (.virt 6234) := by
  have c36849 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36850 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36851 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_1
  simp only [← c36849, ← c36850, ← c36851] at e_583_1
  have hr := e_583_1
  linear_combination hr

theorem publicBatchWrapper86_f7909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 11) = a (.wire 33 31) * a (.virt 6235) := by
  have c36852 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36853 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36854 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_2
  simp only [← c36852, ← c36853, ← c36854] at e_583_2
  have hr := e_583_2
  linear_combination hr

theorem publicBatchWrapper86_f7910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 15) = a (.wire 33 31) * a (.virt 6236) := by
  have c36855 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36856 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36857 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_3
  simp only [← c36855, ← c36856, ← c36857] at e_583_3
  have hr := e_583_3
  linear_combination hr

theorem publicBatchWrapper86_f7911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 19) = a (.wire 33 31) * a (.virt 6237) := by
  have c36858 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36859 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36860 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_4
  simp only [← c36858, ← c36859, ← c36860] at e_583_4
  have hr := e_583_4
  linear_combination hr

theorem publicBatchWrapper86_f7912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 23) = a (.wire 33 31) * a (.virt 6238) := by
  have c36861 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36862 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36863 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_583_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_5
  simp only [← c36861, ← c36862, ← c36863] at e_583_5
  have hr := e_583_5
  linear_combination hr

theorem publicBatchWrapper86_f7913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 27) = a (.wire 33 31) * a (.virt 6239) := by
  have c36864 := (publicBatchWrapper86_copies1152 a h).1
  have c36865 := (publicBatchWrapper86_copies1152 a h).2.1
  have c36866 := (publicBatchWrapper86_copies1152 a h).2.2.1
  have e_583_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_6
  simp only [← c36864, ← c36865, ← c36866] at e_583_6
  have hr := e_583_6
  linear_combination hr

theorem publicBatchWrapper86_f7914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 31) = a (.wire 33 31) * a (.virt 6240) := by
  have c36867 := (publicBatchWrapper86_copies1152 a h).2.2.2.1
  have c36868 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.1
  have c36869 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.1
  have e_583_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_7
  simp only [← c36867, ← c36868, ← c36869] at e_583_7
  have hr := e_583_7
  linear_combination hr

theorem publicBatchWrapper86_f7915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 35) = a (.wire 33 31) * a (.virt 6241) := by
  have c36870 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.1
  have c36871 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.1
  have c36872 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.1
  have e_583_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_8
  simp only [← c36870, ← c36871, ← c36872] at e_583_8
  have hr := e_583_8
  linear_combination hr

theorem publicBatchWrapper86_f7916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 39) = a (.wire 33 31) * a (.virt 6242) := by
  have c36873 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.1
  have c36874 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36875 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_9
  simp only [← c36873, ← c36874, ← c36875] at e_583_9
  have hr := e_583_9
  linear_combination hr

theorem publicBatchWrapper86_f7917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 43) = a (.wire 33 31) * a (.virt 6243) := by
  have c36876 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36877 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36878 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_10
  simp only [← c36876, ← c36877, ← c36878] at e_583_10
  have hr := e_583_10
  linear_combination hr

theorem publicBatchWrapper86_f7918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 47) = a (.wire 33 31) * a (.virt 6244) := by
  have c36879 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36880 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36881 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_11
  simp only [← c36879, ← c36880, ← c36881] at e_583_11
  have hr := e_583_11
  linear_combination hr

theorem publicBatchWrapper86_f7919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 51) = a (.wire 33 31) * a (.virt 6245) := by
  have c36882 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36883 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36884 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_12
  simp only [← c36882, ← c36883, ← c36884] at e_583_12
  have hr := e_583_12
  linear_combination hr

theorem publicBatchWrapper86_f7920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 55) = a (.wire 33 31) * a (.virt 6246) := by
  have c36885 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36886 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36887 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_13
  simp only [← c36885, ← c36886, ← c36887] at e_583_13
  have hr := e_583_13
  linear_combination hr

theorem publicBatchWrapper86_f7921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 59) = a (.wire 33 31) * a (.virt 6247) := by
  have c36888 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36889 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36890 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_14
  simp only [← c36888, ← c36889, ← c36890] at e_583_14
  have hr := e_583_14
  linear_combination hr

theorem publicBatchWrapper86_f7922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 63) = a (.wire 33 31) * a (.virt 6248) := by
  have c36891 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36892 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36893 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_15
  simp only [← c36891, ← c36892, ← c36893] at e_583_15
  have hr := e_583_15
  linear_combination hr

theorem publicBatchWrapper86_f7923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 67) = a (.wire 33 31) * a (.virt 6249) := by
  have c36894 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36895 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36896 := (publicBatchWrapper86_copies1153 a h).1
  have e_583_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_16
  simp only [← c36894, ← c36895, ← c36896] at e_583_16
  have hr := e_583_16
  linear_combination hr

theorem publicBatchWrapper86_f7924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 71) = a (.wire 33 31) * a (.virt 6250) := by
  have c36897 := (publicBatchWrapper86_copies1153 a h).2.1
  have c36898 := (publicBatchWrapper86_copies1153 a h).2.2.1
  have c36899 := (publicBatchWrapper86_copies1153 a h).2.2.2.1
  have e_583_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_17
  simp only [← c36897, ← c36898, ← c36899] at e_583_17
  have hr := e_583_17
  linear_combination hr

theorem publicBatchWrapper86_f7925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 75) = a (.wire 33 31) * a (.virt 6251) := by
  have c36900 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.1
  have c36901 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.1
  have c36902 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.1
  have e_583_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_18
  simp only [← c36900, ← c36901, ← c36902] at e_583_18
  have hr := e_583_18
  linear_combination hr

theorem publicBatchWrapper86_f7926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 79) = a (.wire 33 31) * a (.virt 6252) := by
  have c36903 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.1
  have c36904 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.1
  have c36905 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.1
  have e_583_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_19
  simp only [← c36903, ← c36904, ← c36905] at e_583_19
  have hr := e_583_19
  linear_combination hr

theorem publicBatchWrapper86_f7927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 3) = a (.wire 33 31) * a (.virt 6253) := by
  have c36906 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36907 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36908 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_0
  simp only [← c36906, ← c36907, ← c36908] at e_584_0
  have hr := e_584_0
  linear_combination hr

theorem publicBatchWrapper86_f7928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 7) = a (.wire 33 31) * a (.virt 6254) := by
  have c36909 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36910 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36911 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_1
  simp only [← c36909, ← c36910, ← c36911] at e_584_1
  have hr := e_584_1
  linear_combination hr

theorem publicBatchWrapper86_f7929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 11) = a (.wire 33 31) * a (.virt 6255) := by
  have c36912 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36913 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36914 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_2
  simp only [← c36912, ← c36913, ← c36914] at e_584_2
  have hr := e_584_2
  linear_combination hr

theorem publicBatchWrapper86_f7930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 15) = a (.wire 33 31) * a (.virt 6256) := by
  have c36915 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36916 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36917 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_3
  simp only [← c36915, ← c36916, ← c36917] at e_584_3
  have hr := e_584_3
  linear_combination hr

theorem publicBatchWrapper86_f7931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 19) = a (.wire 33 31) * a (.virt 6257) := by
  have c36918 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36919 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36920 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_4
  simp only [← c36918, ← c36919, ← c36920] at e_584_4
  have hr := e_584_4
  linear_combination hr

theorem publicBatchWrapper86_f7932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 23) = a (.wire 33 31) * a (.virt 6258) := by
  have c36921 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36922 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36923 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_5
  simp only [← c36921, ← c36922, ← c36923] at e_584_5
  have hr := e_584_5
  linear_combination hr

theorem publicBatchWrapper86_f7933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 27) = a (.wire 33 31) * a (.virt 6259) := by
  have c36924 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36925 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36926 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_6
  simp only [← c36924, ← c36925, ← c36926] at e_584_6
  have hr := e_584_6
  linear_combination hr

theorem publicBatchWrapper86_f7934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 31) = a (.wire 33 31) * a (.virt 6260) := by
  have c36927 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36928 := (publicBatchWrapper86_copies1154 a h).1
  have c36929 := (publicBatchWrapper86_copies1154 a h).2.1
  have e_584_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_7
  simp only [← c36927, ← c36928, ← c36929] at e_584_7
  have hr := e_584_7
  linear_combination hr

theorem publicBatchWrapper86_f7935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 35) = a (.wire 33 31) * a (.virt 6261) := by
  have c36930 := (publicBatchWrapper86_copies1154 a h).2.2.1
  have c36931 := (publicBatchWrapper86_copies1154 a h).2.2.2.1
  have c36932 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.1
  have e_584_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_8
  simp only [← c36930, ← c36931, ← c36932] at e_584_8
  have hr := e_584_8
  linear_combination hr

theorem publicBatchWrapper86_f7936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 39) = a (.wire 33 31) * a (.virt 6262) := by
  have c36933 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.1
  have c36934 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.1
  have c36935 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.1
  have e_584_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_9
  simp only [← c36933, ← c36934, ← c36935] at e_584_9
  have hr := e_584_9
  linear_combination hr

theorem publicBatchWrapper86_f7937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 43) = a (.wire 33 31) * a (.virt 6263) := by
  have c36936 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.1
  have c36937 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.1
  have c36938 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_584_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_10
  simp only [← c36936, ← c36937, ← c36938] at e_584_10
  have hr := e_584_10
  linear_combination hr

theorem publicBatchWrapper86_f7938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 47) = a (.wire 33 31) * a (.virt 6264) := by
  have c36939 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36940 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36941 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_11
  simp only [← c36939, ← c36940, ← c36941] at e_584_11
  have hr := e_584_11
  linear_combination hr

theorem publicBatchWrapper86_f7939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 51) = a (.wire 33 31) * a (.virt 6265) := by
  have c36942 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36943 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36944 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_12
  simp only [← c36942, ← c36943, ← c36944] at e_584_12
  have hr := e_584_12
  linear_combination hr

theorem publicBatchWrapper86_f7940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 55) = a (.wire 33 31) * a (.virt 6266) := by
  have c36945 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36946 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36947 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_13
  simp only [← c36945, ← c36946, ← c36947] at e_584_13
  have hr := e_584_13
  linear_combination hr

theorem publicBatchWrapper86_f7941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 59) = a (.wire 33 31) * a (.virt 6267) := by
  have c36948 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36949 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36950 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_14
  simp only [← c36948, ← c36949, ← c36950] at e_584_14
  have hr := e_584_14
  linear_combination hr

theorem publicBatchWrapper86_f7942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 63) = a (.wire 33 31) * a (.virt 6268) := by
  have c36951 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36952 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36953 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_15
  simp only [← c36951, ← c36952, ← c36953] at e_584_15
  have hr := e_584_15
  linear_combination hr

theorem publicBatchWrapper86_f7943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 67) = a (.wire 33 31) * a (.virt 6269) := by
  have c36954 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36955 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36956 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_16
  simp only [← c36954, ← c36955, ← c36956] at e_584_16
  have hr := e_584_16
  linear_combination hr

theorem publicBatchWrapper86_f7944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 71) = a (.wire 33 31) * a (.virt 6270) := by
  have c36957 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36958 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36959 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_584_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_17
  simp only [← c36957, ← c36958, ← c36959] at e_584_17
  have hr := e_584_17
  linear_combination hr

theorem publicBatchWrapper86_f7945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 75) = a (.wire 33 31) * a (.virt 6271) := by
  have c36960 := (publicBatchWrapper86_copies1155 a h).1
  have c36961 := (publicBatchWrapper86_copies1155 a h).2.1
  have c36962 := (publicBatchWrapper86_copies1155 a h).2.2.1
  have e_584_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_18
  simp only [← c36960, ← c36961, ← c36962] at e_584_18
  have hr := e_584_18
  linear_combination hr

theorem publicBatchWrapper86_f7946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 79) = a (.wire 33 31) * a (.virt 6272) := by
  have c36963 := (publicBatchWrapper86_copies1155 a h).2.2.2.1
  have c36964 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.1
  have c36965 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.1
  have e_584_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_19
  simp only [← c36963, ← c36964, ← c36965] at e_584_19
  have hr := e_584_19
  linear_combination hr

theorem publicBatchWrapper86_f7947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 3) = a (.wire 33 31) * a (.virt 6273) := by
  have c36966 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.1
  have c36967 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.1
  have c36968 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.1
  have e_585_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_0
  simp only [← c36966, ← c36967, ← c36968] at e_585_0
  have hr := e_585_0
  linear_combination hr

theorem publicBatchWrapper86_f7948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 7) = a (.wire 33 31) * a (.virt 6274) := by
  have c36969 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.1
  have c36970 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36971 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_1
  simp only [← c36969, ← c36970, ← c36971] at e_585_1
  have hr := e_585_1
  linear_combination hr

theorem publicBatchWrapper86_f7949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 11) = a (.wire 33 31) * a (.virt 6275) := by
  have c36972 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36973 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36974 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_2
  simp only [← c36972, ← c36973, ← c36974] at e_585_2
  have hr := e_585_2
  linear_combination hr

theorem publicBatchWrapper86_f7950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 15) = a (.wire 33 31) * a (.virt 6276) := by
  have c36975 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36976 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36977 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_3
  simp only [← c36975, ← c36976, ← c36977] at e_585_3
  have hr := e_585_3
  linear_combination hr

theorem publicBatchWrapper86_f7951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 19) = a (.wire 33 31) * a (.virt 6277) := by
  have c36978 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36979 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36980 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_4
  simp only [← c36978, ← c36979, ← c36980] at e_585_4
  have hr := e_585_4
  linear_combination hr

theorem publicBatchWrapper86_f7952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 23) = a (.wire 33 31) * a (.virt 6278) := by
  have c36981 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36982 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36983 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_5
  simp only [← c36981, ← c36982, ← c36983] at e_585_5
  have hr := e_585_5
  linear_combination hr

theorem publicBatchWrapper86_f7953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 27) = a (.wire 33 31) * a (.virt 6279) := by
  have c36984 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36985 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36986 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_6
  simp only [← c36984, ← c36985, ← c36986] at e_585_6
  have hr := e_585_6
  linear_combination hr

theorem publicBatchWrapper86_f7954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 31) = a (.wire 33 31) * a (.virt 6280) := by
  have c36987 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36988 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36989 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_7
  simp only [← c36987, ← c36988, ← c36989] at e_585_7
  have hr := e_585_7
  linear_combination hr

theorem publicBatchWrapper86_f7955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 35) = a (.wire 33 31) * a (.virt 6281) := by
  have c36990 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36991 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36992 := (publicBatchWrapper86_copies1156 a h).1
  have e_585_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_8
  simp only [← c36990, ← c36991, ← c36992] at e_585_8
  have hr := e_585_8
  linear_combination hr

theorem publicBatchWrapper86_f7956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 39) = a (.wire 33 31) * a (.virt 6282) := by
  have c36993 := (publicBatchWrapper86_copies1156 a h).2.1
  have c36994 := (publicBatchWrapper86_copies1156 a h).2.2.1
  have c36995 := (publicBatchWrapper86_copies1156 a h).2.2.2.1
  have e_585_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_9
  simp only [← c36993, ← c36994, ← c36995] at e_585_9
  have hr := e_585_9
  linear_combination hr

theorem publicBatchWrapper86_f7957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 43) = a (.wire 33 31) * a (.virt 6283) := by
  have c36996 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.1
  have c36997 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.1
  have c36998 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.1
  have e_585_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_10
  simp only [← c36996, ← c36997, ← c36998] at e_585_10
  have hr := e_585_10
  linear_combination hr

theorem publicBatchWrapper86_f7958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 47) = a (.wire 33 31) * a (.virt 6284) := by
  have c36999 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.1
  have c37000 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.1
  have c37001 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.1
  have e_585_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_11
  simp only [← c36999, ← c37000, ← c37001] at e_585_11
  have hr := e_585_11
  linear_combination hr

theorem publicBatchWrapper86_f7959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 51) = a (.wire 33 31) * a (.virt 6285) := by
  have c37002 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37003 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37004 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_12
  simp only [← c37002, ← c37003, ← c37004] at e_585_12
  have hr := e_585_12
  linear_combination hr

theorem publicBatchWrapper86_f7960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 55) = a (.wire 33 31) * a (.virt 6286) := by
  have c37005 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37006 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37007 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_13
  simp only [← c37005, ← c37006, ← c37007] at e_585_13
  have hr := e_585_13
  linear_combination hr

theorem publicBatchWrapper86_f7961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 59) = a (.wire 33 31) * a (.virt 6287) := by
  have c37008 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37009 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37010 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_14
  simp only [← c37008, ← c37009, ← c37010] at e_585_14
  have hr := e_585_14
  linear_combination hr

theorem publicBatchWrapper86_f7962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 63) = a (.wire 33 31) * a (.virt 6288) := by
  have c37011 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37012 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37013 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_15
  simp only [← c37011, ← c37012, ← c37013] at e_585_15
  have hr := e_585_15
  linear_combination hr

theorem publicBatchWrapper86_f7963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 67) = a (.wire 33 31) * a (.virt 6289) := by
  have c37014 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37015 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37016 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_16
  simp only [← c37014, ← c37015, ← c37016] at e_585_16
  have hr := e_585_16
  linear_combination hr

theorem publicBatchWrapper86_f7964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 71) = a (.wire 33 31) * a (.virt 6290) := by
  have c37017 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37018 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37019 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_17
  simp only [← c37017, ← c37018, ← c37019] at e_585_17
  have hr := e_585_17
  linear_combination hr

theorem publicBatchWrapper86_f7965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 75) = a (.wire 33 31) * a (.virt 6291) := by
  have c37020 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37021 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37022 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_18
  simp only [← c37020, ← c37021, ← c37022] at e_585_18
  have hr := e_585_18
  linear_combination hr

theorem publicBatchWrapper86_f7966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 79) = a (.wire 33 31) * a (.virt 6292) := by
  have c37023 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37024 := (publicBatchWrapper86_copies1157 a h).1
  have c37025 := (publicBatchWrapper86_copies1157 a h).2.1
  have e_585_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_19
  simp only [← c37023, ← c37024, ← c37025] at e_585_19
  have hr := e_585_19
  linear_combination hr

theorem publicBatchWrapper86_f7967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 3) = a (.wire 33 31) * a (.virt 6293) := by
  have c37026 := (publicBatchWrapper86_copies1157 a h).2.2.1
  have c37027 := (publicBatchWrapper86_copies1157 a h).2.2.2.1
  have c37028 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.1
  have e_586_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_0
  simp only [← c37026, ← c37027, ← c37028] at e_586_0
  have hr := e_586_0
  linear_combination hr

theorem publicBatchWrapper86_f7968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 7) = a (.wire 33 31) * a (.virt 6294) := by
  have c37029 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.1
  have c37030 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.1
  have c37031 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.1
  have e_586_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_1
  simp only [← c37029, ← c37030, ← c37031] at e_586_1
  have hr := e_586_1
  linear_combination hr

theorem publicBatchWrapper86_f7969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 11) = a (.wire 33 31) * a (.virt 6295) := by
  have c37032 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.1
  have c37033 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.1
  have c37034 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_586_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_2
  simp only [← c37032, ← c37033, ← c37034] at e_586_2
  have hr := e_586_2
  linear_combination hr

theorem publicBatchWrapper86_f7970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 15) = a (.wire 33 31) * a (.virt 6296) := by
  have c37035 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37036 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37037 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_3
  simp only [← c37035, ← c37036, ← c37037] at e_586_3
  have hr := e_586_3
  linear_combination hr

theorem publicBatchWrapper86_f7971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 19) = a (.wire 33 31) * a (.virt 6297) := by
  have c37038 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37039 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37040 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_4
  simp only [← c37038, ← c37039, ← c37040] at e_586_4
  have hr := e_586_4
  linear_combination hr

theorem publicBatchWrapper86_f7972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 23) = a (.wire 33 31) * a (.virt 6298) := by
  have c37041 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37042 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37043 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_5
  simp only [← c37041, ← c37042, ← c37043] at e_586_5
  have hr := e_586_5
  linear_combination hr

theorem publicBatchWrapper86_f7973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 27) = a (.wire 33 31) * a (.virt 6299) := by
  have c37044 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37045 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37046 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_6
  simp only [← c37044, ← c37045, ← c37046] at e_586_6
  have hr := e_586_6
  linear_combination hr

theorem publicBatchWrapper86_f7974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 31) = a (.wire 33 31) * a (.virt 6300) := by
  have c37047 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37048 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37049 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_7
  simp only [← c37047, ← c37048, ← c37049] at e_586_7
  have hr := e_586_7
  linear_combination hr

theorem publicBatchWrapper86_f7975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 35) = a (.wire 33 31) * a (.virt 6301) := by
  have c37050 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37051 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37052 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_8
  simp only [← c37050, ← c37051, ← c37052] at e_586_8
  have hr := e_586_8
  linear_combination hr

theorem publicBatchWrapper86_f7976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 39) = a (.wire 33 31) * a (.virt 6302) := by
  have c37053 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37054 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37055 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_586_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_9
  simp only [← c37053, ← c37054, ← c37055] at e_586_9
  have hr := e_586_9
  linear_combination hr

theorem publicBatchWrapper86_f7977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 43) = a (.wire 33 31) * a (.virt 6303) := by
  have c37056 := (publicBatchWrapper86_copies1158 a h).1
  have c37057 := (publicBatchWrapper86_copies1158 a h).2.1
  have c37058 := (publicBatchWrapper86_copies1158 a h).2.2.1
  have e_586_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_10
  simp only [← c37056, ← c37057, ← c37058] at e_586_10
  have hr := e_586_10
  linear_combination hr

theorem publicBatchWrapper86_f7978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 47) = a (.wire 33 31) * a (.virt 6304) := by
  have c37059 := (publicBatchWrapper86_copies1158 a h).2.2.2.1
  have c37060 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.1
  have c37061 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.1
  have e_586_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_11
  simp only [← c37059, ← c37060, ← c37061] at e_586_11
  have hr := e_586_11
  linear_combination hr

theorem publicBatchWrapper86_f7979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 51) = a (.wire 33 31) * a (.virt 6305) := by
  have c37062 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.1
  have c37063 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.1
  have c37064 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.1
  have e_586_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_12
  simp only [← c37062, ← c37063, ← c37064] at e_586_12
  have hr := e_586_12
  linear_combination hr

theorem publicBatchWrapper86_f7980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 55) = a (.wire 33 31) * a (.virt 6306) := by
  have c37065 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.1
  have c37066 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37067 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_13
  simp only [← c37065, ← c37066, ← c37067] at e_586_13
  have hr := e_586_13
  linear_combination hr

theorem publicBatchWrapper86_f7981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 59) = a (.wire 33 31) * a (.virt 6307) := by
  have c37068 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37069 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37070 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_14
  simp only [← c37068, ← c37069, ← c37070] at e_586_14
  have hr := e_586_14
  linear_combination hr

theorem publicBatchWrapper86_f7982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 63) = a (.wire 33 31) * a (.virt 6308) := by
  have c37071 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37072 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37073 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_15
  simp only [← c37071, ← c37072, ← c37073] at e_586_15
  have hr := e_586_15
  linear_combination hr

theorem publicBatchWrapper86_f7983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 67) = a (.wire 33 31) * a (.virt 6309) := by
  have c37074 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37075 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37076 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_16
  simp only [← c37074, ← c37075, ← c37076] at e_586_16
  have hr := e_586_16
  linear_combination hr

theorem publicBatchWrapper86_f7984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 71) = a (.wire 33 31) * a (.virt 6310) := by
  have c37077 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37078 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37079 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_17
  simp only [← c37077, ← c37078, ← c37079] at e_586_17
  have hr := e_586_17
  linear_combination hr

theorem publicBatchWrapper86_f7985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 75) = a (.wire 33 31) * a (.virt 6311) := by
  have c37080 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37081 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37082 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_18
  simp only [← c37080, ← c37081, ← c37082] at e_586_18
  have hr := e_586_18
  linear_combination hr

theorem publicBatchWrapper86_f7986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 79) = a (.wire 33 31) * a (.virt 6312) := by
  have c37083 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37084 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37085 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_19
  simp only [← c37083, ← c37084, ← c37085] at e_586_19
  have hr := e_586_19
  linear_combination hr

theorem publicBatchWrapper86_f7987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 3) = a (.wire 33 31) * a (.virt 6313) := by
  have c37086 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37087 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37088 := (publicBatchWrapper86_copies1159 a h).1
  have e_587_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_0
  simp only [← c37086, ← c37087, ← c37088] at e_587_0
  have hr := e_587_0
  linear_combination hr

theorem publicBatchWrapper86_f7988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 7) = a (.wire 33 31) * a (.virt 6314) := by
  have c37089 := (publicBatchWrapper86_copies1159 a h).2.1
  have c37090 := (publicBatchWrapper86_copies1159 a h).2.2.1
  have c37091 := (publicBatchWrapper86_copies1159 a h).2.2.2.1
  have e_587_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_1
  simp only [← c37089, ← c37090, ← c37091] at e_587_1
  have hr := e_587_1
  linear_combination hr

theorem publicBatchWrapper86_f7989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 11) = a (.wire 33 31) * a (.virt 6315) := by
  have c37092 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.1
  have c37093 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.1
  have c37094 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.1
  have e_587_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_2
  simp only [← c37092, ← c37093, ← c37094] at e_587_2
  have hr := e_587_2
  linear_combination hr

theorem publicBatchWrapper86_f7990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 15) = a (.wire 33 31) * a (.virt 6316) := by
  have c37095 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.1
  have c37096 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.1
  have c37097 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.1
  have e_587_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_3
  simp only [← c37095, ← c37096, ← c37097] at e_587_3
  have hr := e_587_3
  linear_combination hr

theorem publicBatchWrapper86_f7991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 19) = a (.wire 33 31) * a (.virt 6317) := by
  have c37098 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37099 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37100 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_4
  simp only [← c37098, ← c37099, ← c37100] at e_587_4
  have hr := e_587_4
  linear_combination hr

theorem publicBatchWrapper86_f7992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 23) = a (.wire 33 31) * a (.virt 6318) := by
  have c37101 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37102 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37103 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_5
  simp only [← c37101, ← c37102, ← c37103] at e_587_5
  have hr := e_587_5
  linear_combination hr

theorem publicBatchWrapper86_f7993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 27) = a (.wire 33 31) * a (.virt 6319) := by
  have c37104 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37105 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37106 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_6
  simp only [← c37104, ← c37105, ← c37106] at e_587_6
  have hr := e_587_6
  linear_combination hr

theorem publicBatchWrapper86_f7994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 31) = a (.wire 33 31) * a (.virt 6320) := by
  have c37107 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37108 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37109 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_7
  simp only [← c37107, ← c37108, ← c37109] at e_587_7
  have hr := e_587_7
  linear_combination hr

theorem publicBatchWrapper86_f7995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 35) = a (.wire 33 31) * a (.virt 6321) := by
  have c37110 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37111 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37112 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_8
  simp only [← c37110, ← c37111, ← c37112] at e_587_8
  have hr := e_587_8
  linear_combination hr

theorem publicBatchWrapper86_f7996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 39) = a (.wire 33 31) * a (.virt 6322) := by
  have c37113 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37114 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37115 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_9
  simp only [← c37113, ← c37114, ← c37115] at e_587_9
  have hr := e_587_9
  linear_combination hr

theorem publicBatchWrapper86_f7997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 43) = a (.wire 33 31) * a (.virt 6323) := by
  have c37116 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37117 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37118 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_10
  simp only [← c37116, ← c37117, ← c37118] at e_587_10
  have hr := e_587_10
  linear_combination hr

theorem publicBatchWrapper86_f7998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 47) = a (.wire 33 31) * a (.virt 6324) := by
  have c37119 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37120 := (publicBatchWrapper86_copies1160 a h).1
  have c37121 := (publicBatchWrapper86_copies1160 a h).2.1
  have e_587_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_11
  simp only [← c37119, ← c37120, ← c37121] at e_587_11
  have hr := e_587_11
  linear_combination hr

theorem publicBatchWrapper86_f7999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 51) = a (.wire 33 31) * a (.virt 6325) := by
  have c37122 := (publicBatchWrapper86_copies1160 a h).2.2.1
  have c37123 := (publicBatchWrapper86_copies1160 a h).2.2.2.1
  have c37124 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.1
  have e_587_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_12
  simp only [← c37122, ← c37123, ← c37124] at e_587_12
  have hr := e_587_12
  linear_combination hr

theorem publicBatchWrapper86_f8000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 55) = a (.wire 33 31) * a (.virt 6326) := by
  have c37125 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.1
  have c37126 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.1
  have c37127 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.1
  have e_587_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_13
  simp only [← c37125, ← c37126, ← c37127] at e_587_13
  have hr := e_587_13
  linear_combination hr

theorem publicBatchWrapper86_f8001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 59) = a (.wire 33 31) * a (.virt 6327) := by
  have c37128 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.1
  have c37129 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.1
  have c37130 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_587_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_14
  simp only [← c37128, ← c37129, ← c37130] at e_587_14
  have hr := e_587_14
  linear_combination hr

theorem publicBatchWrapper86_f8002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 63) = a (.wire 33 31) * a (.virt 6328) := by
  have c37131 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37132 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37133 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_15
  simp only [← c37131, ← c37132, ← c37133] at e_587_15
  have hr := e_587_15
  linear_combination hr

theorem publicBatchWrapper86_f8003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 67) = a (.wire 33 31) * a (.virt 6329) := by
  have c37134 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37135 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37136 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_16
  simp only [← c37134, ← c37135, ← c37136] at e_587_16
  have hr := e_587_16
  linear_combination hr

theorem publicBatchWrapper86_f8004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 71) = a (.wire 33 31) * a (.virt 6330) := by
  have c37137 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37138 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37139 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_17
  simp only [← c37137, ← c37138, ← c37139] at e_587_17
  have hr := e_587_17
  linear_combination hr

theorem publicBatchWrapper86_f8005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 75) = a (.wire 33 31) * a (.virt 6331) := by
  have c37140 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37141 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37142 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_18
  simp only [← c37140, ← c37141, ← c37142] at e_587_18
  have hr := e_587_18
  linear_combination hr

theorem publicBatchWrapper86_f8006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 79) = a (.wire 33 31) * a (.virt 6332) := by
  have c37143 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37144 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37145 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_19
  simp only [← c37143, ← c37144, ← c37145] at e_587_19
  have hr := e_587_19
  linear_combination hr

theorem publicBatchWrapper86_f8007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 3) = a (.wire 33 31) * a (.virt 6333) := by
  have c37146 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37147 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37148 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_0
  simp only [← c37146, ← c37147, ← c37148] at e_588_0
  have hr := e_588_0
  linear_combination hr

theorem publicBatchWrapper86_f8008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 7) = a (.wire 33 31) * a (.virt 6334) := by
  have c37149 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37150 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37151 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_588_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_1
  simp only [← c37149, ← c37150, ← c37151] at e_588_1
  have hr := e_588_1
  linear_combination hr

theorem publicBatchWrapper86_f8009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 11) = a (.wire 33 31) * a (.virt 6335) := by
  have c37152 := (publicBatchWrapper86_copies1161 a h).1
  have c37153 := (publicBatchWrapper86_copies1161 a h).2.1
  have c37154 := (publicBatchWrapper86_copies1161 a h).2.2.1
  have e_588_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_2
  simp only [← c37152, ← c37153, ← c37154] at e_588_2
  have hr := e_588_2
  linear_combination hr

theorem publicBatchWrapper86_f8010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 15) = a (.wire 33 31) * a (.virt 6336) := by
  have c37155 := (publicBatchWrapper86_copies1161 a h).2.2.2.1
  have c37156 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.1
  have c37157 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.1
  have e_588_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_3
  simp only [← c37155, ← c37156, ← c37157] at e_588_3
  have hr := e_588_3
  linear_combination hr

theorem publicBatchWrapper86_f8011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 19) = a (.wire 33 31) * a (.virt 6337) := by
  have c37158 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.1
  have c37159 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.1
  have c37160 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.1
  have e_588_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_4
  simp only [← c37158, ← c37159, ← c37160] at e_588_4
  have hr := e_588_4
  linear_combination hr

theorem publicBatchWrapper86_f8012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 23) = a (.wire 33 31) * a (.virt 6338) := by
  have c37161 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.1
  have c37162 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37163 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_5
  simp only [← c37161, ← c37162, ← c37163] at e_588_5
  have hr := e_588_5
  linear_combination hr

theorem publicBatchWrapper86_f8013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 27) = a (.wire 33 31) * a (.virt 6339) := by
  have c37164 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37165 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37166 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_6
  simp only [← c37164, ← c37165, ← c37166] at e_588_6
  have hr := e_588_6
  linear_combination hr

theorem publicBatchWrapper86_f8014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 31) = a (.wire 33 31) * a (.virt 6340) := by
  have c37167 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37168 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37169 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_7
  simp only [← c37167, ← c37168, ← c37169] at e_588_7
  have hr := e_588_7
  linear_combination hr

theorem publicBatchWrapper86_f8015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 35) = a (.wire 33 31) * a (.virt 6341) := by
  have c37170 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37171 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37172 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_8
  simp only [← c37170, ← c37171, ← c37172] at e_588_8
  have hr := e_588_8
  linear_combination hr

theorem publicBatchWrapper86_f8016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 39) = a (.wire 33 31) * a (.virt 6342) := by
  have c37173 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37174 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37175 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_9
  simp only [← c37173, ← c37174, ← c37175] at e_588_9
  have hr := e_588_9
  linear_combination hr

theorem publicBatchWrapper86_f8017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 43) = a (.wire 33 31) * a (.virt 6343) := by
  have c37176 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37177 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37178 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_10
  simp only [← c37176, ← c37177, ← c37178] at e_588_10
  have hr := e_588_10
  linear_combination hr

theorem publicBatchWrapper86_f8018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 47) = a (.wire 33 31) * a (.virt 6344) := by
  have c37179 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37180 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37181 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_11
  simp only [← c37179, ← c37180, ← c37181] at e_588_11
  have hr := e_588_11
  linear_combination hr

theorem publicBatchWrapper86_f8019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 51) = a (.wire 33 31) * a (.virt 6345) := by
  have c37182 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37183 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37184 := (publicBatchWrapper86_copies1162 a h).1
  have e_588_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_12
  simp only [← c37182, ← c37183, ← c37184] at e_588_12
  have hr := e_588_12
  linear_combination hr

theorem publicBatchWrapper86_f8020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 55) = a (.wire 33 31) * a (.virt 6346) := by
  have c37185 := (publicBatchWrapper86_copies1162 a h).2.1
  have c37186 := (publicBatchWrapper86_copies1162 a h).2.2.1
  have c37187 := (publicBatchWrapper86_copies1162 a h).2.2.2.1
  have e_588_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_13
  simp only [← c37185, ← c37186, ← c37187] at e_588_13
  have hr := e_588_13
  linear_combination hr

theorem publicBatchWrapper86_f8021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 59) = a (.wire 33 31) * a (.virt 6347) := by
  have c37188 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.1
  have c37189 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.1
  have c37190 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.1
  have e_588_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_14
  simp only [← c37188, ← c37189, ← c37190] at e_588_14
  have hr := e_588_14
  linear_combination hr

theorem publicBatchWrapper86_f8022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 63) = a (.wire 33 31) * a (.virt 6348) := by
  have c37191 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.1
  have c37192 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.1
  have c37193 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.1
  have e_588_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_15
  simp only [← c37191, ← c37192, ← c37193] at e_588_15
  have hr := e_588_15
  linear_combination hr

theorem publicBatchWrapper86_f8023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 67) = a (.wire 33 31) * a (.virt 6349) := by
  have c37194 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37195 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37196 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_16
  simp only [← c37194, ← c37195, ← c37196] at e_588_16
  have hr := e_588_16
  linear_combination hr

theorem publicBatchWrapper86_f8024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 71) = a (.wire 33 31) * a (.virt 6350) := by
  have c37197 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37198 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37199 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_17
  simp only [← c37197, ← c37198, ← c37199] at e_588_17
  have hr := e_588_17
  linear_combination hr

theorem publicBatchWrapper86_f8025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 75) = a (.wire 33 31) * a (.virt 6351) := by
  have c37200 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37201 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37202 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_18
  simp only [← c37200, ← c37201, ← c37202] at e_588_18
  have hr := e_588_18
  linear_combination hr

theorem publicBatchWrapper86_f8026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 79) = a (.wire 33 31) * a (.virt 6352) := by
  have c37203 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37204 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37205 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_19
  simp only [← c37203, ← c37204, ← c37205] at e_588_19
  have hr := e_588_19
  linear_combination hr

theorem publicBatchWrapper86_f8027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 3) = a (.wire 33 31) * a (.virt 6353) := by
  have c37206 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37207 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37208 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_0
  simp only [← c37206, ← c37207, ← c37208] at e_589_0
  have hr := e_589_0
  linear_combination hr

theorem publicBatchWrapper86_f8028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 7) = a (.wire 33 31) * a (.virt 6354) := by
  have c37209 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37210 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37211 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_1
  simp only [← c37209, ← c37210, ← c37211] at e_589_1
  have hr := e_589_1
  linear_combination hr

theorem publicBatchWrapper86_f8029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 11) = a (.wire 33 31) * a (.virt 6355) := by
  have c37212 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37213 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37214 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_2
  simp only [← c37212, ← c37213, ← c37214] at e_589_2
  have hr := e_589_2
  linear_combination hr

theorem publicBatchWrapper86_f8030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 15) = a (.wire 33 31) * a (.virt 6356) := by
  have c37215 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37216 := (publicBatchWrapper86_copies1163 a h).1
  have c37217 := (publicBatchWrapper86_copies1163 a h).2.1
  have e_589_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_3
  simp only [← c37215, ← c37216, ← c37217] at e_589_3
  have hr := e_589_3
  linear_combination hr

theorem publicBatchWrapper86_f8031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 19) = a (.wire 33 31) * a (.virt 6357) := by
  have c37218 := (publicBatchWrapper86_copies1163 a h).2.2.1
  have c37219 := (publicBatchWrapper86_copies1163 a h).2.2.2.1
  have c37220 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.1
  have e_589_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_4
  simp only [← c37218, ← c37219, ← c37220] at e_589_4
  have hr := e_589_4
  linear_combination hr

theorem publicBatchWrapper86_f8032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 23) = a (.wire 33 31) * a (.virt 6358) := by
  have c37221 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.1
  have c37222 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.1
  have c37223 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.1
  have e_589_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_5
  simp only [← c37221, ← c37222, ← c37223] at e_589_5
  have hr := e_589_5
  linear_combination hr

theorem publicBatchWrapper86_f8033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 27) = a (.wire 33 31) * a (.virt 6359) := by
  have c37224 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.1
  have c37225 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.1
  have c37226 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_589_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_6
  simp only [← c37224, ← c37225, ← c37226] at e_589_6
  have hr := e_589_6
  linear_combination hr

theorem publicBatchWrapper86_f8034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 31) = a (.wire 33 31) * a (.virt 6360) := by
  have c37227 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37228 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37229 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_7
  simp only [← c37227, ← c37228, ← c37229] at e_589_7
  have hr := e_589_7
  linear_combination hr

theorem publicBatchWrapper86_f8035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 35) = a (.wire 33 31) * a (.virt 6361) := by
  have c37230 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37231 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37232 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_8
  simp only [← c37230, ← c37231, ← c37232] at e_589_8
  have hr := e_589_8
  linear_combination hr

theorem publicBatchWrapper86_f8036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 39) = a (.wire 33 31) * a (.virt 6362) := by
  have c37233 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37234 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37235 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_9
  simp only [← c37233, ← c37234, ← c37235] at e_589_9
  have hr := e_589_9
  linear_combination hr

theorem publicBatchWrapper86_f8037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 43) = a (.wire 33 31) * a (.virt 6363) := by
  have c37236 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37237 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37238 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_10
  simp only [← c37236, ← c37237, ← c37238] at e_589_10
  have hr := e_589_10
  linear_combination hr

theorem publicBatchWrapper86_f8038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 47) = a (.wire 33 31) * a (.virt 6364) := by
  have c37239 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37240 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37241 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_11
  simp only [← c37239, ← c37240, ← c37241] at e_589_11
  have hr := e_589_11
  linear_combination hr

theorem publicBatchWrapper86_f8039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 51) = a (.wire 33 31) * a (.virt 6365) := by
  have c37242 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37243 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37244 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_12
  simp only [← c37242, ← c37243, ← c37244] at e_589_12
  have hr := e_589_12
  linear_combination hr

theorem publicBatchWrapper86_f8040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 55) = a (.wire 33 31) * a (.virt 6366) := by
  have c37245 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37246 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37247 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_589_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_13
  simp only [← c37245, ← c37246, ← c37247] at e_589_13
  have hr := e_589_13
  linear_combination hr

theorem publicBatchWrapper86_f8041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 59) = a (.wire 33 31) * a (.virt 6367) := by
  have c37248 := (publicBatchWrapper86_copies1164 a h).1
  have c37249 := (publicBatchWrapper86_copies1164 a h).2.1
  have c37250 := (publicBatchWrapper86_copies1164 a h).2.2.1
  have e_589_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_14
  simp only [← c37248, ← c37249, ← c37250] at e_589_14
  have hr := e_589_14
  linear_combination hr

theorem publicBatchWrapper86_f8042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 63) = a (.wire 33 31) * a (.virt 6368) := by
  have c37251 := (publicBatchWrapper86_copies1164 a h).2.2.2.1
  have c37252 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.1
  have c37253 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.1
  have e_589_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_15
  simp only [← c37251, ← c37252, ← c37253] at e_589_15
  have hr := e_589_15
  linear_combination hr

theorem publicBatchWrapper86_f8043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 67) = a (.wire 33 31) * a (.virt 6369) := by
  have c37254 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.1
  have c37255 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.1
  have c37256 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.1
  have e_589_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_16
  simp only [← c37254, ← c37255, ← c37256] at e_589_16
  have hr := e_589_16
  linear_combination hr

theorem publicBatchWrapper86_f8044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 71) = a (.wire 33 67) * a (.virt 6410) := by
  have c37257 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.1
  have c37258 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37259 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_17
  simp only [← c37257, ← c37258, ← c37259] at e_589_17
  have hr := e_589_17
  linear_combination hr

theorem publicBatchWrapper86_f8045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 75) = a (.wire 33 67) * a (.virt 6411) := by
  have c37260 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37261 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37262 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_18
  simp only [← c37260, ← c37261, ← c37262] at e_589_18
  have hr := e_589_18
  linear_combination hr

theorem publicBatchWrapper86_f8046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 79) = a (.wire 33 67) * a (.virt 6412) := by
  have c37263 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37264 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37265 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_19
  simp only [← c37263, ← c37264, ← c37265] at e_589_19
  have hr := e_589_19
  linear_combination hr

theorem publicBatchWrapper86_f8047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 3) = a (.wire 33 67) * a (.virt 6413) := by
  have c37266 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37267 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37268 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_0
  simp only [← c37266, ← c37267, ← c37268] at e_590_0
  have hr := e_590_0
  linear_combination hr

theorem publicBatchWrapper86_f8048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 7) = a (.wire 33 67) * a (.virt 6414) := by
  have c37269 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37270 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37271 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_1
  simp only [← c37269, ← c37270, ← c37271] at e_590_1
  have hr := e_590_1
  linear_combination hr

theorem publicBatchWrapper86_f8049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 11) = a (.wire 33 67) * a (.virt 6415) := by
  have c37272 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37273 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37274 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_2
  simp only [← c37272, ← c37273, ← c37274] at e_590_2
  have hr := e_590_2
  linear_combination hr

theorem publicBatchWrapper86_f8050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 15) = a (.wire 33 67) * a (.virt 6416) := by
  have c37275 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37276 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37277 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_3
  simp only [← c37275, ← c37276, ← c37277] at e_590_3
  have hr := e_590_3
  linear_combination hr

theorem publicBatchWrapper86_f8051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 19) = a (.wire 33 67) * a (.virt 6417) := by
  have c37278 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37279 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37280 := (publicBatchWrapper86_copies1165 a h).1
  have e_590_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_4
  simp only [← c37278, ← c37279, ← c37280] at e_590_4
  have hr := e_590_4
  linear_combination hr

theorem publicBatchWrapper86_f8052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 23) = a (.wire 33 67) * a (.virt 6418) := by
  have c37281 := (publicBatchWrapper86_copies1165 a h).2.1
  have c37282 := (publicBatchWrapper86_copies1165 a h).2.2.1
  have c37283 := (publicBatchWrapper86_copies1165 a h).2.2.2.1
  have e_590_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_5
  simp only [← c37281, ← c37282, ← c37283] at e_590_5
  have hr := e_590_5
  linear_combination hr

theorem publicBatchWrapper86_f8053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 27) = a (.wire 33 67) * a (.virt 6419) := by
  have c37284 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.1
  have c37285 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.1
  have c37286 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.1
  have e_590_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_6
  simp only [← c37284, ← c37285, ← c37286] at e_590_6
  have hr := e_590_6
  linear_combination hr

theorem publicBatchWrapper86_f8054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 31) = a (.wire 33 67) * a (.virt 6420) := by
  have c37287 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.1
  have c37288 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.1
  have c37289 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.1
  have e_590_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_7
  simp only [← c37287, ← c37288, ← c37289] at e_590_7
  have hr := e_590_7
  linear_combination hr

theorem publicBatchWrapper86_f8055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 35) = a (.wire 33 67) * a (.virt 6421) := by
  have c37290 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37291 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37292 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_8
  simp only [← c37290, ← c37291, ← c37292] at e_590_8
  have hr := e_590_8
  linear_combination hr

theorem publicBatchWrapper86_f8056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 39) = a (.wire 33 67) * a (.virt 6422) := by
  have c37293 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37294 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37295 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_9
  simp only [← c37293, ← c37294, ← c37295] at e_590_9
  have hr := e_590_9
  linear_combination hr

theorem publicBatchWrapper86_f8057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 43) = a (.wire 33 67) * a (.virt 6423) := by
  have c37296 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37297 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37298 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_10
  simp only [← c37296, ← c37297, ← c37298] at e_590_10
  have hr := e_590_10
  linear_combination hr

theorem publicBatchWrapper86_f8058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 47) = a (.wire 33 67) * a (.virt 6424) := by
  have c37299 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37300 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37301 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_11
  simp only [← c37299, ← c37300, ← c37301] at e_590_11
  have hr := e_590_11
  linear_combination hr

theorem publicBatchWrapper86_f8059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 51) = a (.wire 33 67) * a (.virt 6425) := by
  have c37302 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37303 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37304 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_12
  simp only [← c37302, ← c37303, ← c37304] at e_590_12
  have hr := e_590_12
  linear_combination hr

theorem publicBatchWrapper86_f8060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 55) = a (.wire 33 67) * a (.virt 6426) := by
  have c37305 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37306 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37307 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_13
  simp only [← c37305, ← c37306, ← c37307] at e_590_13
  have hr := e_590_13
  linear_combination hr

theorem publicBatchWrapper86_f8061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 59) = a (.wire 33 67) * a (.virt 6427) := by
  have c37308 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37309 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37310 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_14
  simp only [← c37308, ← c37309, ← c37310] at e_590_14
  have hr := e_590_14
  linear_combination hr

theorem publicBatchWrapper86_f8062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 63) = a (.wire 33 67) * a (.virt 6428) := by
  have c37311 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37312 := (publicBatchWrapper86_copies1166 a h).1
  have c37313 := (publicBatchWrapper86_copies1166 a h).2.1
  have e_590_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_15
  simp only [← c37311, ← c37312, ← c37313] at e_590_15
  have hr := e_590_15
  linear_combination hr

theorem publicBatchWrapper86_f8063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 67) = a (.wire 33 67) * a (.virt 6429) := by
  have c37314 := (publicBatchWrapper86_copies1166 a h).2.2.1
  have c37315 := (publicBatchWrapper86_copies1166 a h).2.2.2.1
  have c37316 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.1
  have e_590_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_16
  simp only [← c37314, ← c37315, ← c37316] at e_590_16
  have hr := e_590_16
  linear_combination hr

theorem publicBatchWrapper86_f8064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 71) = a (.wire 33 67) * a (.virt 6430) := by
  have c37317 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.1
  have c37318 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.1
  have c37319 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.1
  have e_590_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_17
  simp only [← c37317, ← c37318, ← c37319] at e_590_17
  have hr := e_590_17
  linear_combination hr

theorem publicBatchWrapper86_f8065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 75) = a (.wire 33 67) * a (.virt 6431) := by
  have c37320 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.1
  have c37321 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.1
  have c37322 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_590_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_18
  simp only [← c37320, ← c37321, ← c37322] at e_590_18
  have hr := e_590_18
  linear_combination hr

theorem publicBatchWrapper86_f8066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 79) = a (.wire 33 67) * a (.virt 6432) := by
  have c37323 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37324 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37325 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_19
  simp only [← c37323, ← c37324, ← c37325] at e_590_19
  have hr := e_590_19
  linear_combination hr

theorem publicBatchWrapper86_f8067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 3) = a (.wire 33 67) * a (.virt 6433) := by
  have c37326 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37327 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37328 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_0
  simp only [← c37326, ← c37327, ← c37328] at e_591_0
  have hr := e_591_0
  linear_combination hr

theorem publicBatchWrapper86_f8068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 7) = a (.wire 33 67) * a (.virt 6434) := by
  have c37329 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37330 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37331 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_1
  simp only [← c37329, ← c37330, ← c37331] at e_591_1
  have hr := e_591_1
  linear_combination hr

theorem publicBatchWrapper86_f8069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 11) = a (.wire 33 67) * a (.virt 6435) := by
  have c37332 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37333 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37334 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_2
  simp only [← c37332, ← c37333, ← c37334] at e_591_2
  have hr := e_591_2
  linear_combination hr

theorem publicBatchWrapper86_f8070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 15) = a (.wire 33 67) * a (.virt 6436) := by
  have c37335 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37336 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37337 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_3
  simp only [← c37335, ← c37336, ← c37337] at e_591_3
  have hr := e_591_3
  linear_combination hr

theorem publicBatchWrapper86_f8071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 19) = a (.wire 33 67) * a (.virt 6437) := by
  have c37338 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37339 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37340 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_4
  simp only [← c37338, ← c37339, ← c37340] at e_591_4
  have hr := e_591_4
  linear_combination hr

theorem publicBatchWrapper86_f8072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 23) = a (.wire 33 67) * a (.virt 6438) := by
  have c37341 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37342 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37343 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_591_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_5
  simp only [← c37341, ← c37342, ← c37343] at e_591_5
  have hr := e_591_5
  linear_combination hr

theorem publicBatchWrapper86_f8073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 27) = a (.wire 33 67) * a (.virt 6439) := by
  have c37344 := (publicBatchWrapper86_copies1167 a h).1
  have c37345 := (publicBatchWrapper86_copies1167 a h).2.1
  have c37346 := (publicBatchWrapper86_copies1167 a h).2.2.1
  have e_591_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_6
  simp only [← c37344, ← c37345, ← c37346] at e_591_6
  have hr := e_591_6
  linear_combination hr

theorem publicBatchWrapper86_f8074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 31) = a (.wire 33 67) * a (.virt 6440) := by
  have c37347 := (publicBatchWrapper86_copies1167 a h).2.2.2.1
  have c37348 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.1
  have c37349 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.1
  have e_591_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_7
  simp only [← c37347, ← c37348, ← c37349] at e_591_7
  have hr := e_591_7
  linear_combination hr

theorem publicBatchWrapper86_f8075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 35) = a (.wire 33 67) * a (.virt 6441) := by
  have c37350 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.1
  have c37351 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.1
  have c37352 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.1
  have e_591_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_8
  simp only [← c37350, ← c37351, ← c37352] at e_591_8
  have hr := e_591_8
  linear_combination hr

theorem publicBatchWrapper86_f8076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 39) = a (.wire 33 67) * a (.virt 6442) := by
  have c37353 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.1
  have c37354 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37355 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_9
  simp only [← c37353, ← c37354, ← c37355] at e_591_9
  have hr := e_591_9
  linear_combination hr

theorem publicBatchWrapper86_f8077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 43) = a (.wire 33 67) * a (.virt 6443) := by
  have c37356 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37357 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37358 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_10
  simp only [← c37356, ← c37357, ← c37358] at e_591_10
  have hr := e_591_10
  linear_combination hr

theorem publicBatchWrapper86_f8078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 47) = a (.wire 33 67) * a (.virt 6444) := by
  have c37359 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37360 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37361 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_11
  simp only [← c37359, ← c37360, ← c37361] at e_591_11
  have hr := e_591_11
  linear_combination hr

theorem publicBatchWrapper86_f8079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 51) = a (.wire 33 67) * a (.virt 6445) := by
  have c37362 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37363 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37364 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_12
  simp only [← c37362, ← c37363, ← c37364] at e_591_12
  have hr := e_591_12
  linear_combination hr

theorem publicBatchWrapper86_f8080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 55) = a (.wire 33 67) * a (.virt 6446) := by
  have c37365 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37366 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37367 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_13
  simp only [← c37365, ← c37366, ← c37367] at e_591_13
  have hr := e_591_13
  linear_combination hr

theorem publicBatchWrapper86_f8081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 59) = a (.wire 33 67) * a (.virt 6447) := by
  have c37368 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37369 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37370 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_14
  simp only [← c37368, ← c37369, ← c37370] at e_591_14
  have hr := e_591_14
  linear_combination hr

theorem publicBatchWrapper86_f8082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 63) = a (.wire 33 67) * a (.virt 6448) := by
  have c37371 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37372 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37373 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_15
  simp only [← c37371, ← c37372, ← c37373] at e_591_15
  have hr := e_591_15
  linear_combination hr

theorem publicBatchWrapper86_f8083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 67) = a (.wire 33 67) * a (.virt 6449) := by
  have c37374 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37375 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37376 := (publicBatchWrapper86_copies1168 a h).1
  have e_591_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_16
  simp only [← c37374, ← c37375, ← c37376] at e_591_16
  have hr := e_591_16
  linear_combination hr

theorem publicBatchWrapper86_f8084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 71) = a (.wire 33 67) * a (.virt 6450) := by
  have c37377 := (publicBatchWrapper86_copies1168 a h).2.1
  have c37378 := (publicBatchWrapper86_copies1168 a h).2.2.1
  have c37379 := (publicBatchWrapper86_copies1168 a h).2.2.2.1
  have e_591_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_17
  simp only [← c37377, ← c37378, ← c37379] at e_591_17
  have hr := e_591_17
  linear_combination hr

theorem publicBatchWrapper86_f8085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 75) = a (.wire 33 67) * a (.virt 6451) := by
  have c37380 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.1
  have c37381 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.1
  have c37382 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.1
  have e_591_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_18
  simp only [← c37380, ← c37381, ← c37382] at e_591_18
  have hr := e_591_18
  linear_combination hr

theorem publicBatchWrapper86_f8086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 79) = a (.wire 33 67) * a (.virt 6452) := by
  have c37383 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.1
  have c37384 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.1
  have c37385 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.1
  have e_591_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_19
  simp only [← c37383, ← c37384, ← c37385] at e_591_19
  have hr := e_591_19
  linear_combination hr

theorem publicBatchWrapper86_f8087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 3) = a (.wire 33 67) * a (.virt 6453) := by
  have c37386 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37387 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37388 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_0
  simp only [← c37386, ← c37387, ← c37388] at e_592_0
  have hr := e_592_0
  linear_combination hr

theorem publicBatchWrapper86_f8088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 7) = a (.wire 33 67) * a (.virt 6454) := by
  have c37389 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37390 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37391 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_1
  simp only [← c37389, ← c37390, ← c37391] at e_592_1
  have hr := e_592_1
  linear_combination hr

theorem publicBatchWrapper86_f8089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 11) = a (.wire 33 67) * a (.virt 6455) := by
  have c37392 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37393 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37394 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_2
  simp only [← c37392, ← c37393, ← c37394] at e_592_2
  have hr := e_592_2
  linear_combination hr

theorem publicBatchWrapper86_f8090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 15) = a (.wire 33 67) * a (.virt 6456) := by
  have c37395 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37396 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37397 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_3
  simp only [← c37395, ← c37396, ← c37397] at e_592_3
  have hr := e_592_3
  linear_combination hr

theorem publicBatchWrapper86_f8091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 19) = a (.wire 33 67) * a (.virt 6457) := by
  have c37398 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37399 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37400 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_4
  simp only [← c37398, ← c37399, ← c37400] at e_592_4
  have hr := e_592_4
  linear_combination hr

theorem publicBatchWrapper86_f8092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 23) = a (.wire 33 67) * a (.virt 6458) := by
  have c37401 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37402 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37403 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_5
  simp only [← c37401, ← c37402, ← c37403] at e_592_5
  have hr := e_592_5
  linear_combination hr

theorem publicBatchWrapper86_f8093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 27) = a (.wire 33 67) * a (.virt 6459) := by
  have c37404 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37405 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37406 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_6
  simp only [← c37404, ← c37405, ← c37406] at e_592_6
  have hr := e_592_6
  linear_combination hr

theorem publicBatchWrapper86_f8094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 31) = a (.wire 33 67) * a (.virt 6460) := by
  have c37407 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37408 := (publicBatchWrapper86_copies1169 a h).1
  have c37409 := (publicBatchWrapper86_copies1169 a h).2.1
  have e_592_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_7
  simp only [← c37407, ← c37408, ← c37409] at e_592_7
  have hr := e_592_7
  linear_combination hr

theorem publicBatchWrapper86_f8095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 35) = a (.wire 33 67) * a (.virt 6461) := by
  have c37410 := (publicBatchWrapper86_copies1169 a h).2.2.1
  have c37411 := (publicBatchWrapper86_copies1169 a h).2.2.2.1
  have c37412 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.1
  have e_592_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_8
  simp only [← c37410, ← c37411, ← c37412] at e_592_8
  have hr := e_592_8
  linear_combination hr

theorem publicBatchWrapper86_f8096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 39) = a (.wire 33 67) * a (.virt 6462) := by
  have c37413 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.1
  have c37414 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.1
  have c37415 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.1
  have e_592_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_9
  simp only [← c37413, ← c37414, ← c37415] at e_592_9
  have hr := e_592_9
  linear_combination hr

theorem publicBatchWrapper86_f8097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 43) = a (.wire 33 67) * a (.virt 6463) := by
  have c37416 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.1
  have c37417 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.1
  have c37418 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_592_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_10
  simp only [← c37416, ← c37417, ← c37418] at e_592_10
  have hr := e_592_10
  linear_combination hr

theorem publicBatchWrapper86_f8098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 47) = a (.wire 33 67) * a (.virt 6464) := by
  have c37419 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37420 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37421 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_11
  simp only [← c37419, ← c37420, ← c37421] at e_592_11
  have hr := e_592_11
  linear_combination hr

theorem publicBatchWrapper86_f8099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 51) = a (.wire 33 67) * a (.virt 6465) := by
  have c37422 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37423 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37424 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_12
  simp only [← c37422, ← c37423, ← c37424] at e_592_12
  have hr := e_592_12
  linear_combination hr

theorem publicBatchWrapper86_f8100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 55) = a (.wire 33 67) * a (.virt 6466) := by
  have c37425 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37426 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37427 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_13
  simp only [← c37425, ← c37426, ← c37427] at e_592_13
  have hr := e_592_13
  linear_combination hr

theorem publicBatchWrapper86_f8101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 59) = a (.wire 33 67) * a (.virt 6467) := by
  have c37428 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37429 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37430 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_14
  simp only [← c37428, ← c37429, ← c37430] at e_592_14
  have hr := e_592_14
  linear_combination hr

theorem publicBatchWrapper86_f8102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 63) = a (.wire 33 67) * a (.virt 6468) := by
  have c37431 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37432 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37433 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_15
  simp only [← c37431, ← c37432, ← c37433] at e_592_15
  have hr := e_592_15
  linear_combination hr

theorem publicBatchWrapper86_f8103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 67) = a (.wire 33 67) * a (.virt 6469) := by
  have c37434 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37435 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37436 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_16
  simp only [← c37434, ← c37435, ← c37436] at e_592_16
  have hr := e_592_16
  linear_combination hr

theorem publicBatchWrapper86_f8104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 71) = a (.wire 33 67) * a (.virt 6470) := by
  have c37437 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37438 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37439 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_592_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_17
  simp only [← c37437, ← c37438, ← c37439] at e_592_17
  have hr := e_592_17
  linear_combination hr

theorem publicBatchWrapper86_f8105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 75) = a (.wire 33 67) * a (.virt 6471) := by
  have c37440 := (publicBatchWrapper86_copies1170 a h).1
  have c37441 := (publicBatchWrapper86_copies1170 a h).2.1
  have c37442 := (publicBatchWrapper86_copies1170 a h).2.2.1
  have e_592_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_18
  simp only [← c37440, ← c37441, ← c37442] at e_592_18
  have hr := e_592_18
  linear_combination hr

theorem publicBatchWrapper86_f8106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 79) = a (.wire 33 67) * a (.virt 6472) := by
  have c37443 := (publicBatchWrapper86_copies1170 a h).2.2.2.1
  have c37444 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.1
  have c37445 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.1
  have e_592_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_19
  simp only [← c37443, ← c37444, ← c37445] at e_592_19
  have hr := e_592_19
  linear_combination hr

theorem publicBatchWrapper86_f8107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 3) = a (.wire 33 67) * a (.virt 6473) := by
  have c37446 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.1
  have c37447 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.1
  have c37448 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.1
  have e_593_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_0
  simp only [← c37446, ← c37447, ← c37448] at e_593_0
  have hr := e_593_0
  linear_combination hr

theorem publicBatchWrapper86_f8108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 7) = a (.wire 33 67) * a (.virt 6474) := by
  have c37449 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.1
  have c37450 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37451 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_1
  simp only [← c37449, ← c37450, ← c37451] at e_593_1
  have hr := e_593_1
  linear_combination hr

theorem publicBatchWrapper86_f8109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 11) = a (.wire 33 67) * a (.virt 6475) := by
  have c37452 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37453 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37454 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_2
  simp only [← c37452, ← c37453, ← c37454] at e_593_2
  have hr := e_593_2
  linear_combination hr

theorem publicBatchWrapper86_f8110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 15) = a (.wire 33 67) * a (.virt 6476) := by
  have c37455 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37456 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37457 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_3
  simp only [← c37455, ← c37456, ← c37457] at e_593_3
  have hr := e_593_3
  linear_combination hr

theorem publicBatchWrapper86_f8111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 19) = a (.wire 33 67) * a (.virt 6477) := by
  have c37458 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37459 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37460 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_4
  simp only [← c37458, ← c37459, ← c37460] at e_593_4
  have hr := e_593_4
  linear_combination hr

theorem publicBatchWrapper86_f8112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 23) = a (.wire 33 67) * a (.virt 6478) := by
  have c37461 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37462 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37463 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_5
  simp only [← c37461, ← c37462, ← c37463] at e_593_5
  have hr := e_593_5
  linear_combination hr

theorem publicBatchWrapper86_f8113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 27) = a (.wire 33 67) * a (.virt 6479) := by
  have c37464 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37465 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37466 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_6
  simp only [← c37464, ← c37465, ← c37466] at e_593_6
  have hr := e_593_6
  linear_combination hr

theorem publicBatchWrapper86_f8114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 31) = a (.wire 33 67) * a (.virt 6480) := by
  have c37467 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37468 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37469 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_7
  simp only [← c37467, ← c37468, ← c37469] at e_593_7
  have hr := e_593_7
  linear_combination hr

theorem publicBatchWrapper86_f8115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 35) = a (.wire 33 67) * a (.virt 6481) := by
  have c37470 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37471 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37472 := (publicBatchWrapper86_copies1171 a h).1
  have e_593_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_8
  simp only [← c37470, ← c37471, ← c37472] at e_593_8
  have hr := e_593_8
  linear_combination hr

theorem publicBatchWrapper86_f8116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 39) = a (.wire 33 67) * a (.virt 6482) := by
  have c37473 := (publicBatchWrapper86_copies1171 a h).2.1
  have c37474 := (publicBatchWrapper86_copies1171 a h).2.2.1
  have c37475 := (publicBatchWrapper86_copies1171 a h).2.2.2.1
  have e_593_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_9
  simp only [← c37473, ← c37474, ← c37475] at e_593_9
  have hr := e_593_9
  linear_combination hr

theorem publicBatchWrapper86_f8117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 43) = a (.wire 33 67) * a (.virt 6483) := by
  have c37476 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.1
  have c37477 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.1
  have c37478 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.1
  have e_593_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_10
  simp only [← c37476, ← c37477, ← c37478] at e_593_10
  have hr := e_593_10
  linear_combination hr

theorem publicBatchWrapper86_f8118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 47) = a (.wire 33 67) * a (.virt 6484) := by
  have c37479 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.1
  have c37480 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.1
  have c37481 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.1
  have e_593_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_11
  simp only [← c37479, ← c37480, ← c37481] at e_593_11
  have hr := e_593_11
  linear_combination hr

theorem publicBatchWrapper86_f8119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 51) = a (.wire 33 67) * a (.virt 6485) := by
  have c37482 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37483 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37484 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_12
  simp only [← c37482, ← c37483, ← c37484] at e_593_12
  have hr := e_593_12
  linear_combination hr

theorem publicBatchWrapper86_f8120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 55) = a (.wire 33 67) * a (.virt 6486) := by
  have c37485 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37486 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37487 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_13
  simp only [← c37485, ← c37486, ← c37487] at e_593_13
  have hr := e_593_13
  linear_combination hr

theorem publicBatchWrapper86_f8121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 59) = a (.wire 33 67) * a (.virt 6487) := by
  have c37488 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37489 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37490 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_14
  simp only [← c37488, ← c37489, ← c37490] at e_593_14
  have hr := e_593_14
  linear_combination hr

theorem publicBatchWrapper86_f8122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 63) = a (.wire 33 67) * a (.virt 6488) := by
  have c37491 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37492 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37493 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_15
  simp only [← c37491, ← c37492, ← c37493] at e_593_15
  have hr := e_593_15
  linear_combination hr

theorem publicBatchWrapper86_f8123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 67) = a (.wire 33 67) * a (.virt 6489) := by
  have c37494 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37495 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37496 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_16
  simp only [← c37494, ← c37495, ← c37496] at e_593_16
  have hr := e_593_16
  linear_combination hr

theorem publicBatchWrapper86_f8124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 71) = a (.wire 33 67) * a (.virt 6490) := by
  have c37497 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37498 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37499 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_17
  simp only [← c37497, ← c37498, ← c37499] at e_593_17
  have hr := e_593_17
  linear_combination hr

theorem publicBatchWrapper86_f8125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 75) = a (.wire 33 67) * a (.virt 6491) := by
  have c37500 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37501 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37502 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_18
  simp only [← c37500, ← c37501, ← c37502] at e_593_18
  have hr := e_593_18
  linear_combination hr

theorem publicBatchWrapper86_f8126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 79) = a (.wire 33 67) * a (.virt 6492) := by
  have c37503 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37504 := (publicBatchWrapper86_copies1172 a h).1
  have c37505 := (publicBatchWrapper86_copies1172 a h).2.1
  have e_593_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_19
  simp only [← c37503, ← c37504, ← c37505] at e_593_19
  have hr := e_593_19
  linear_combination hr

theorem publicBatchWrapper86_f8127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 3) = a (.wire 33 67) * a (.virt 6493) := by
  have c37506 := (publicBatchWrapper86_copies1172 a h).2.2.1
  have c37507 := (publicBatchWrapper86_copies1172 a h).2.2.2.1
  have c37508 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.1
  have e_594_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_0
  simp only [← c37506, ← c37507, ← c37508] at e_594_0
  have hr := e_594_0
  linear_combination hr

theorem publicBatchWrapper86_f8128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 7) = a (.wire 33 67) * a (.virt 6494) := by
  have c37509 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.1
  have c37510 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.1
  have c37511 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.1
  have e_594_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_1
  simp only [← c37509, ← c37510, ← c37511] at e_594_1
  have hr := e_594_1
  linear_combination hr

theorem publicBatchWrapper86_f8129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 11) = a (.wire 33 67) * a (.virt 6495) := by
  have c37512 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.1
  have c37513 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.1
  have c37514 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_594_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_2
  simp only [← c37512, ← c37513, ← c37514] at e_594_2
  have hr := e_594_2
  linear_combination hr

theorem publicBatchWrapper86_f8130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 15) = a (.wire 33 67) * a (.virt 6496) := by
  have c37515 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37516 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37517 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_3
  simp only [← c37515, ← c37516, ← c37517] at e_594_3
  have hr := e_594_3
  linear_combination hr

theorem publicBatchWrapper86_f8131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 19) = a (.wire 33 67) * a (.virt 6497) := by
  have c37518 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37519 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37520 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_4
  simp only [← c37518, ← c37519, ← c37520] at e_594_4
  have hr := e_594_4
  linear_combination hr

theorem publicBatchWrapper86_f8132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 23) = a (.wire 33 67) * a (.virt 6498) := by
  have c37521 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37522 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37523 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_5
  simp only [← c37521, ← c37522, ← c37523] at e_594_5
  have hr := e_594_5
  linear_combination hr

theorem publicBatchWrapper86_f8133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 27) = a (.wire 33 67) * a (.virt 6499) := by
  have c37524 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37525 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37526 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_6
  simp only [← c37524, ← c37525, ← c37526] at e_594_6
  have hr := e_594_6
  linear_combination hr

theorem publicBatchWrapper86_f8134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 31) = a (.wire 33 67) * a (.virt 6500) := by
  have c37527 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37528 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37529 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_7
  simp only [← c37527, ← c37528, ← c37529] at e_594_7
  have hr := e_594_7
  linear_combination hr

theorem publicBatchWrapper86_f8135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 35) = a (.wire 33 67) * a (.virt 6501) := by
  have c37530 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37531 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37532 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_8
  simp only [← c37530, ← c37531, ← c37532] at e_594_8
  have hr := e_594_8
  linear_combination hr

theorem publicBatchWrapper86_f8136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 39) = a (.wire 33 67) * a (.virt 6502) := by
  have c37533 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37534 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37535 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_594_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_9
  simp only [← c37533, ← c37534, ← c37535] at e_594_9
  have hr := e_594_9
  linear_combination hr

theorem publicBatchWrapper86_f8137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 43) = a (.wire 33 67) * a (.virt 6503) := by
  have c37536 := (publicBatchWrapper86_copies1173 a h).1
  have c37537 := (publicBatchWrapper86_copies1173 a h).2.1
  have c37538 := (publicBatchWrapper86_copies1173 a h).2.2.1
  have e_594_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_10
  simp only [← c37536, ← c37537, ← c37538] at e_594_10
  have hr := e_594_10
  linear_combination hr

theorem publicBatchWrapper86_f8138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 47) = a (.wire 33 67) * a (.virt 6504) := by
  have c37539 := (publicBatchWrapper86_copies1173 a h).2.2.2.1
  have c37540 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.1
  have c37541 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.1
  have e_594_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_11
  simp only [← c37539, ← c37540, ← c37541] at e_594_11
  have hr := e_594_11
  linear_combination hr

theorem publicBatchWrapper86_f8139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 51) = a (.wire 33 67) * a (.virt 6505) := by
  have c37542 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.1
  have c37543 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.1
  have c37544 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.1
  have e_594_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_12
  simp only [← c37542, ← c37543, ← c37544] at e_594_12
  have hr := e_594_12
  linear_combination hr

theorem publicBatchWrapper86_f8140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 55) = a (.wire 33 67) * a (.virt 6506) := by
  have c37545 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.1
  have c37546 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37547 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_13
  simp only [← c37545, ← c37546, ← c37547] at e_594_13
  have hr := e_594_13
  linear_combination hr

theorem publicBatchWrapper86_f8141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 59) = a (.wire 33 67) * a (.virt 6507) := by
  have c37548 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37549 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37550 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_14
  simp only [← c37548, ← c37549, ← c37550] at e_594_14
  have hr := e_594_14
  linear_combination hr

theorem publicBatchWrapper86_f8142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 63) = a (.wire 33 67) * a (.virt 6508) := by
  have c37551 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37552 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37553 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_15
  simp only [← c37551, ← c37552, ← c37553] at e_594_15
  have hr := e_594_15
  linear_combination hr

theorem publicBatchWrapper86_f8143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 67) = a (.wire 33 67) * a (.virt 6509) := by
  have c37554 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37555 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37556 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_16
  simp only [← c37554, ← c37555, ← c37556] at e_594_16
  have hr := e_594_16
  linear_combination hr

theorem publicBatchWrapper86_f8144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 71) = a (.wire 33 67) * a (.virt 6510) := by
  have c37557 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37558 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37559 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_17
  simp only [← c37557, ← c37558, ← c37559] at e_594_17
  have hr := e_594_17
  linear_combination hr

theorem publicBatchWrapper86_f8145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 75) = a (.wire 33 67) * a (.virt 6511) := by
  have c37560 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37561 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37562 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_18
  simp only [← c37560, ← c37561, ← c37562] at e_594_18
  have hr := e_594_18
  linear_combination hr

theorem publicBatchWrapper86_f8146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 79) = a (.wire 33 67) * a (.virt 6512) := by
  have c37563 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37564 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37565 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_19
  simp only [← c37563, ← c37564, ← c37565] at e_594_19
  have hr := e_594_19
  linear_combination hr

theorem publicBatchWrapper86_f8147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 3) = a (.wire 33 67) * a (.virt 6513) := by
  have c37566 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37567 := (publicBatchWrapper86_copies1173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37568 := (publicBatchWrapper86_copies1174 a h).1
  have e_595_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_0
  simp only [← c37566, ← c37567, ← c37568] at e_595_0
  have hr := e_595_0
  linear_combination hr

theorem publicBatchWrapper86_f8148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 7) = a (.wire 33 67) * a (.virt 6514) := by
  have c37569 := (publicBatchWrapper86_copies1174 a h).2.1
  have c37570 := (publicBatchWrapper86_copies1174 a h).2.2.1
  have c37571 := (publicBatchWrapper86_copies1174 a h).2.2.2.1
  have e_595_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_1
  simp only [← c37569, ← c37570, ← c37571] at e_595_1
  have hr := e_595_1
  linear_combination hr

theorem publicBatchWrapper86_f8149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 11) = a (.wire 33 67) * a (.virt 6515) := by
  have c37572 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.1
  have c37573 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.1
  have c37574 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.1
  have e_595_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_2
  simp only [← c37572, ← c37573, ← c37574] at e_595_2
  have hr := e_595_2
  linear_combination hr

theorem publicBatchWrapper86_f8150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 15) = a (.wire 33 67) * a (.virt 6516) := by
  have c37575 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.1
  have c37576 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.1
  have c37577 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.1
  have e_595_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_3
  simp only [← c37575, ← c37576, ← c37577] at e_595_3
  have hr := e_595_3
  linear_combination hr

theorem publicBatchWrapper86_f8151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 19) = a (.wire 33 67) * a (.virt 6517) := by
  have c37578 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37579 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37580 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_4
  simp only [← c37578, ← c37579, ← c37580] at e_595_4
  have hr := e_595_4
  linear_combination hr

theorem publicBatchWrapper86_f8152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 23) = a (.wire 33 67) * a (.virt 6518) := by
  have c37581 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37582 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37583 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_5
  simp only [← c37581, ← c37582, ← c37583] at e_595_5
  have hr := e_595_5
  linear_combination hr

theorem publicBatchWrapper86_f8153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 27) = a (.wire 33 67) * a (.virt 6519) := by
  have c37584 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37585 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37586 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_6
  simp only [← c37584, ← c37585, ← c37586] at e_595_6
  have hr := e_595_6
  linear_combination hr

theorem publicBatchWrapper86_f8154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 31) = a (.wire 33 67) * a (.virt 6520) := by
  have c37587 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37588 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37589 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_7
  simp only [← c37587, ← c37588, ← c37589] at e_595_7
  have hr := e_595_7
  linear_combination hr

theorem publicBatchWrapper86_f8155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 35) = a (.wire 33 67) * a (.virt 6521) := by
  have c37590 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37591 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37592 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_8
  simp only [← c37590, ← c37591, ← c37592] at e_595_8
  have hr := e_595_8
  linear_combination hr

theorem publicBatchWrapper86_f8156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 39) = a (.wire 33 67) * a (.virt 6522) := by
  have c37593 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37594 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37595 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_9
  simp only [← c37593, ← c37594, ← c37595] at e_595_9
  have hr := e_595_9
  linear_combination hr

theorem publicBatchWrapper86_f8157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 43) = a (.wire 33 67) * a (.virt 6523) := by
  have c37596 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37597 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37598 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_10
  simp only [← c37596, ← c37597, ← c37598] at e_595_10
  have hr := e_595_10
  linear_combination hr

theorem publicBatchWrapper86_f8158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 47) = a (.wire 33 67) * a (.virt 6524) := by
  have c37599 := (publicBatchWrapper86_copies1174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37600 := (publicBatchWrapper86_copies1175 a h).1
  have c37601 := (publicBatchWrapper86_copies1175 a h).2.1
  have e_595_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_11
  simp only [← c37599, ← c37600, ← c37601] at e_595_11
  have hr := e_595_11
  linear_combination hr

theorem publicBatchWrapper86_f8159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 51) = a (.wire 33 67) * a (.virt 6525) := by
  have c37602 := (publicBatchWrapper86_copies1175 a h).2.2.1
  have c37603 := (publicBatchWrapper86_copies1175 a h).2.2.2.1
  have c37604 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.1
  have e_595_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_12
  simp only [← c37602, ← c37603, ← c37604] at e_595_12
  have hr := e_595_12
  linear_combination hr

theorem publicBatchWrapper86_f8160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 55) = a (.wire 33 67) * a (.virt 6526) := by
  have c37605 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.1
  have c37606 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.1
  have c37607 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.1
  have e_595_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_13
  simp only [← c37605, ← c37606, ← c37607] at e_595_13
  have hr := e_595_13
  linear_combination hr

theorem publicBatchWrapper86_f8161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 59) = a (.wire 33 67) * a (.virt 6527) := by
  have c37608 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.1
  have c37609 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.1
  have c37610 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_595_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_14
  simp only [← c37608, ← c37609, ← c37610] at e_595_14
  have hr := e_595_14
  linear_combination hr

theorem publicBatchWrapper86_f8162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 63) = a (.wire 33 67) * a (.virt 6528) := by
  have c37611 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37612 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37613 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_15
  simp only [← c37611, ← c37612, ← c37613] at e_595_15
  have hr := e_595_15
  linear_combination hr

theorem publicBatchWrapper86_f8163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 67) = a (.wire 33 67) * a (.virt 6529) := by
  have c37614 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37615 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37616 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_16
  simp only [← c37614, ← c37615, ← c37616] at e_595_16
  have hr := e_595_16
  linear_combination hr

theorem publicBatchWrapper86_f8164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 71) = a (.wire 33 67) * a (.virt 6530) := by
  have c37617 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37618 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37619 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_17
  simp only [← c37617, ← c37618, ← c37619] at e_595_17
  have hr := e_595_17
  linear_combination hr

theorem publicBatchWrapper86_f8165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 75) = a (.wire 33 67) * a (.virt 6531) := by
  have c37620 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37621 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37622 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_18
  simp only [← c37620, ← c37621, ← c37622] at e_595_18
  have hr := e_595_18
  linear_combination hr

theorem publicBatchWrapper86_f8166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 79) = a (.wire 33 67) * a (.virt 6532) := by
  have c37623 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37624 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37625 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_19
  simp only [← c37623, ← c37624, ← c37625] at e_595_19
  have hr := e_595_19
  linear_combination hr

theorem publicBatchWrapper86_f8167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 3) = a (.wire 33 67) * a (.virt 6533) := by
  have c37626 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37627 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37628 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_0
  simp only [← c37626, ← c37627, ← c37628] at e_596_0
  have hr := e_596_0
  linear_combination hr

theorem publicBatchWrapper86_f8168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 7) = a (.wire 33 67) * a (.virt 6534) := by
  have c37629 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37630 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37631 := (publicBatchWrapper86_copies1175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_596_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_1
  simp only [← c37629, ← c37630, ← c37631] at e_596_1
  have hr := e_596_1
  linear_combination hr

theorem publicBatchWrapper86_f8169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 11) = a (.wire 33 67) * a (.virt 6535) := by
  have c37632 := (publicBatchWrapper86_copies1176 a h).1
  have c37633 := (publicBatchWrapper86_copies1176 a h).2.1
  have c37634 := (publicBatchWrapper86_copies1176 a h).2.2.1
  have e_596_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_2
  simp only [← c37632, ← c37633, ← c37634] at e_596_2
  have hr := e_596_2
  linear_combination hr

theorem publicBatchWrapper86_f8170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 15) = a (.wire 33 67) * a (.virt 6536) := by
  have c37635 := (publicBatchWrapper86_copies1176 a h).2.2.2.1
  have c37636 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.1
  have c37637 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.1
  have e_596_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_3
  simp only [← c37635, ← c37636, ← c37637] at e_596_3
  have hr := e_596_3
  linear_combination hr

theorem publicBatchWrapper86_f8171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 19) = a (.wire 33 67) * a (.virt 6537) := by
  have c37638 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.1
  have c37639 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.1
  have c37640 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.1
  have e_596_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_4
  simp only [← c37638, ← c37639, ← c37640] at e_596_4
  have hr := e_596_4
  linear_combination hr

theorem publicBatchWrapper86_f8172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 23) = a (.wire 33 67) * a (.virt 6538) := by
  have c37641 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.1
  have c37642 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37643 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_5
  simp only [← c37641, ← c37642, ← c37643] at e_596_5
  have hr := e_596_5
  linear_combination hr

theorem publicBatchWrapper86_f8173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 27) = a (.wire 33 67) * a (.virt 6539) := by
  have c37644 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37645 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37646 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_6
  simp only [← c37644, ← c37645, ← c37646] at e_596_6
  have hr := e_596_6
  linear_combination hr

theorem publicBatchWrapper86_f8174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 31) = a (.wire 33 67) * a (.virt 6540) := by
  have c37647 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37648 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37649 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_7
  simp only [← c37647, ← c37648, ← c37649] at e_596_7
  have hr := e_596_7
  linear_combination hr

theorem publicBatchWrapper86_f8175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 35) = a (.wire 33 67) * a (.virt 6541) := by
  have c37650 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37651 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37652 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_8
  simp only [← c37650, ← c37651, ← c37652] at e_596_8
  have hr := e_596_8
  linear_combination hr

theorem publicBatchWrapper86_f8176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 39) = a (.wire 33 67) * a (.virt 6542) := by
  have c37653 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37654 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37655 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_9
  simp only [← c37653, ← c37654, ← c37655] at e_596_9
  have hr := e_596_9
  linear_combination hr

theorem publicBatchWrapper86_f8177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 43) = a (.wire 33 67) * a (.virt 6543) := by
  have c37656 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37657 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37658 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_10
  simp only [← c37656, ← c37657, ← c37658] at e_596_10
  have hr := e_596_10
  linear_combination hr

theorem publicBatchWrapper86_f8178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 47) = a (.wire 33 67) * a (.virt 6544) := by
  have c37659 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37660 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37661 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_11
  simp only [← c37659, ← c37660, ← c37661] at e_596_11
  have hr := e_596_11
  linear_combination hr

theorem publicBatchWrapper86_f8179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 51) = a (.wire 33 67) * a (.virt 6545) := by
  have c37662 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37663 := (publicBatchWrapper86_copies1176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37664 := (publicBatchWrapper86_copies1177 a h).1
  have e_596_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_12
  simp only [← c37662, ← c37663, ← c37664] at e_596_12
  have hr := e_596_12
  linear_combination hr

theorem publicBatchWrapper86_f8180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 55) = a (.wire 33 67) * a (.virt 6546) := by
  have c37665 := (publicBatchWrapper86_copies1177 a h).2.1
  have c37666 := (publicBatchWrapper86_copies1177 a h).2.2.1
  have c37667 := (publicBatchWrapper86_copies1177 a h).2.2.2.1
  have e_596_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_13
  simp only [← c37665, ← c37666, ← c37667] at e_596_13
  have hr := e_596_13
  linear_combination hr

theorem publicBatchWrapper86_f8181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 59) = a (.wire 33 67) * a (.virt 6547) := by
  have c37668 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.1
  have c37669 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.1
  have c37670 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.1
  have e_596_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_14
  simp only [← c37668, ← c37669, ← c37670] at e_596_14
  have hr := e_596_14
  linear_combination hr

theorem publicBatchWrapper86_f8182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 63) = a (.wire 33 67) * a (.virt 6548) := by
  have c37671 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.1
  have c37672 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.1
  have c37673 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.1
  have e_596_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_15
  simp only [← c37671, ← c37672, ← c37673] at e_596_15
  have hr := e_596_15
  linear_combination hr

theorem publicBatchWrapper86_f8183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 67) = a (.wire 33 67) * a (.virt 6549) := by
  have c37674 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37675 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37676 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_16
  simp only [← c37674, ← c37675, ← c37676] at e_596_16
  have hr := e_596_16
  linear_combination hr

theorem publicBatchWrapper86_f8184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 71) = a (.wire 33 67) * a (.virt 6550) := by
  have c37677 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37678 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37679 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_17
  simp only [← c37677, ← c37678, ← c37679] at e_596_17
  have hr := e_596_17
  linear_combination hr

theorem publicBatchWrapper86_f8185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 75) = a (.wire 33 67) * a (.virt 6551) := by
  have c37680 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37681 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37682 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_18
  simp only [← c37680, ← c37681, ← c37682] at e_596_18
  have hr := e_596_18
  linear_combination hr

theorem publicBatchWrapper86_f8186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 79) = a (.wire 33 67) * a (.virt 6552) := by
  have c37683 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37684 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37685 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_19
  simp only [← c37683, ← c37684, ← c37685] at e_596_19
  have hr := e_596_19
  linear_combination hr

theorem publicBatchWrapper86_f8187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 3) = a (.wire 33 67) * a (.virt 6553) := by
  have c37686 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37687 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37688 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_0
  simp only [← c37686, ← c37687, ← c37688] at e_597_0
  have hr := e_597_0
  linear_combination hr

theorem publicBatchWrapper86_f8188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 7) = a (.wire 33 67) * a (.virt 6554) := by
  have c37689 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37690 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37691 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_1
  simp only [← c37689, ← c37690, ← c37691] at e_597_1
  have hr := e_597_1
  linear_combination hr

theorem publicBatchWrapper86_f8189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 11) = a (.wire 33 67) * a (.virt 6555) := by
  have c37692 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37693 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37694 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_2
  simp only [← c37692, ← c37693, ← c37694] at e_597_2
  have hr := e_597_2
  linear_combination hr

theorem publicBatchWrapper86_f8190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 15) = a (.wire 33 67) * a (.virt 6556) := by
  have c37695 := (publicBatchWrapper86_copies1177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37696 := (publicBatchWrapper86_copies1178 a h).1
  have c37697 := (publicBatchWrapper86_copies1178 a h).2.1
  have e_597_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_3
  simp only [← c37695, ← c37696, ← c37697] at e_597_3
  have hr := e_597_3
  linear_combination hr

theorem publicBatchWrapper86_f8191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 19) = a (.wire 33 67) * a (.virt 6557) := by
  have c37698 := (publicBatchWrapper86_copies1178 a h).2.2.1
  have c37699 := (publicBatchWrapper86_copies1178 a h).2.2.2.1
  have c37700 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.1
  have e_597_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_4
  simp only [← c37698, ← c37699, ← c37700] at e_597_4
  have hr := e_597_4
  linear_combination hr

theorem publicBatchWrapper86_f8192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 23) = a (.wire 33 67) * a (.virt 6558) := by
  have c37701 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.1
  have c37702 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.1
  have c37703 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.1
  have e_597_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_5
  simp only [← c37701, ← c37702, ← c37703] at e_597_5
  have hr := e_597_5
  linear_combination hr

theorem publicBatchWrapper86_f8193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 27) = a (.wire 33 67) * a (.virt 6559) := by
  have c37704 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.1
  have c37705 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.1
  have c37706 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_597_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_6
  simp only [← c37704, ← c37705, ← c37706] at e_597_6
  have hr := e_597_6
  linear_combination hr

theorem publicBatchWrapper86_f8194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 31) = a (.wire 33 67) * a (.virt 6560) := by
  have c37707 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37708 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37709 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_7
  simp only [← c37707, ← c37708, ← c37709] at e_597_7
  have hr := e_597_7
  linear_combination hr

theorem publicBatchWrapper86_f8195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 35) = a (.wire 33 67) * a (.virt 6561) := by
  have c37710 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37711 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37712 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_8
  simp only [← c37710, ← c37711, ← c37712] at e_597_8
  have hr := e_597_8
  linear_combination hr

theorem publicBatchWrapper86_f8196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 39) = a (.wire 33 67) * a (.virt 6562) := by
  have c37713 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37714 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37715 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_9
  simp only [← c37713, ← c37714, ← c37715] at e_597_9
  have hr := e_597_9
  linear_combination hr

theorem publicBatchWrapper86_f8197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 43) = a (.wire 33 67) * a (.virt 6563) := by
  have c37716 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37717 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37718 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_10
  simp only [← c37716, ← c37717, ← c37718] at e_597_10
  have hr := e_597_10
  linear_combination hr

theorem publicBatchWrapper86_f8198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 47) = a (.wire 33 67) * a (.virt 6564) := by
  have c37719 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37720 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37721 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_11
  simp only [← c37719, ← c37720, ← c37721] at e_597_11
  have hr := e_597_11
  linear_combination hr

theorem publicBatchWrapper86_f8199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 51) = a (.wire 33 67) * a (.virt 6565) := by
  have c37722 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37723 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37724 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_12
  simp only [← c37722, ← c37723, ← c37724] at e_597_12
  have hr := e_597_12
  linear_combination hr

theorem publicBatchWrapper86_f8200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 55) = a (.wire 33 67) * a (.virt 6566) := by
  have c37725 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37726 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37727 := (publicBatchWrapper86_copies1178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_597_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_13
  simp only [← c37725, ← c37726, ← c37727] at e_597_13
  have hr := e_597_13
  linear_combination hr

theorem publicBatchWrapper86_f8201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 59) = a (.wire 33 67) * a (.virt 6567) := by
  have c37728 := (publicBatchWrapper86_copies1179 a h).1
  have c37729 := (publicBatchWrapper86_copies1179 a h).2.1
  have c37730 := (publicBatchWrapper86_copies1179 a h).2.2.1
  have e_597_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_14
  simp only [← c37728, ← c37729, ← c37730] at e_597_14
  have hr := e_597_14
  linear_combination hr

theorem publicBatchWrapper86_f8202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 63) = a (.wire 33 67) * a (.virt 6568) := by
  have c37731 := (publicBatchWrapper86_copies1179 a h).2.2.2.1
  have c37732 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.1
  have c37733 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.1
  have e_597_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_15
  simp only [← c37731, ← c37732, ← c37733] at e_597_15
  have hr := e_597_15
  linear_combination hr

theorem publicBatchWrapper86_f8203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 67) = a (.wire 33 67) * a (.virt 6569) := by
  have c37734 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.1
  have c37735 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.1
  have c37736 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.1
  have e_597_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_16
  simp only [← c37734, ← c37735, ← c37736] at e_597_16
  have hr := e_597_16
  linear_combination hr

theorem publicBatchWrapper86_f8204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 71) = a (.wire 36 23) * a (.virt 6610) := by
  have c37737 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.1
  have c37738 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37739 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_17
  simp only [← c37737, ← c37738, ← c37739] at e_597_17
  have hr := e_597_17
  linear_combination hr

theorem publicBatchWrapper86_f8205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 75) = a (.wire 36 23) * a (.virt 6611) := by
  have c37740 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37741 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37742 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_18
  simp only [← c37740, ← c37741, ← c37742] at e_597_18
  have hr := e_597_18
  linear_combination hr

theorem publicBatchWrapper86_f8206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 79) = a (.wire 36 23) * a (.virt 6612) := by
  have c37743 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37744 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37745 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_19
  simp only [← c37743, ← c37744, ← c37745] at e_597_19
  have hr := e_597_19
  linear_combination hr

theorem publicBatchWrapper86_f8207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 3) = a (.wire 36 23) * a (.virt 6613) := by
  have c37746 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37747 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37748 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_0
  simp only [← c37746, ← c37747, ← c37748] at e_598_0
  have hr := e_598_0
  linear_combination hr

theorem publicBatchWrapper86_f8208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 7) = a (.wire 36 23) * a (.virt 6614) := by
  have c37749 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37750 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37751 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_1
  simp only [← c37749, ← c37750, ← c37751] at e_598_1
  have hr := e_598_1
  linear_combination hr

theorem publicBatchWrapper86_f8209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 11) = a (.wire 36 23) * a (.virt 6615) := by
  have c37752 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37753 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37754 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_2
  simp only [← c37752, ← c37753, ← c37754] at e_598_2
  have hr := e_598_2
  linear_combination hr

theorem publicBatchWrapper86_f8210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 15) = a (.wire 36 23) * a (.virt 6616) := by
  have c37755 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37756 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37757 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_3
  simp only [← c37755, ← c37756, ← c37757] at e_598_3
  have hr := e_598_3
  linear_combination hr

theorem publicBatchWrapper86_f8211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 19) = a (.wire 36 23) * a (.virt 6617) := by
  have c37758 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37759 := (publicBatchWrapper86_copies1179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37760 := (publicBatchWrapper86_copies1180 a h).1
  have e_598_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_4
  simp only [← c37758, ← c37759, ← c37760] at e_598_4
  have hr := e_598_4
  linear_combination hr

theorem publicBatchWrapper86_f8212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 23) = a (.wire 36 23) * a (.virt 6618) := by
  have c37761 := (publicBatchWrapper86_copies1180 a h).2.1
  have c37762 := (publicBatchWrapper86_copies1180 a h).2.2.1
  have c37763 := (publicBatchWrapper86_copies1180 a h).2.2.2.1
  have e_598_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_5
  simp only [← c37761, ← c37762, ← c37763] at e_598_5
  have hr := e_598_5
  linear_combination hr

theorem publicBatchWrapper86_f8213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 27) = a (.wire 36 23) * a (.virt 6619) := by
  have c37764 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.1
  have c37765 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.1
  have c37766 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.1
  have e_598_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_6
  simp only [← c37764, ← c37765, ← c37766] at e_598_6
  have hr := e_598_6
  linear_combination hr

theorem publicBatchWrapper86_f8214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 31) = a (.wire 36 23) * a (.virt 6620) := by
  have c37767 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.1
  have c37768 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.1
  have c37769 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.1
  have e_598_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_7
  simp only [← c37767, ← c37768, ← c37769] at e_598_7
  have hr := e_598_7
  linear_combination hr

theorem publicBatchWrapper86_f8215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 35) = a (.wire 36 23) * a (.virt 6621) := by
  have c37770 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37771 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37772 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_8
  simp only [← c37770, ← c37771, ← c37772] at e_598_8
  have hr := e_598_8
  linear_combination hr

theorem publicBatchWrapper86_f8216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 39) = a (.wire 36 23) * a (.virt 6622) := by
  have c37773 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37774 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37775 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_9
  simp only [← c37773, ← c37774, ← c37775] at e_598_9
  have hr := e_598_9
  linear_combination hr

theorem publicBatchWrapper86_f8217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 43) = a (.wire 36 23) * a (.virt 6623) := by
  have c37776 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37777 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37778 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_10
  simp only [← c37776, ← c37777, ← c37778] at e_598_10
  have hr := e_598_10
  linear_combination hr

theorem publicBatchWrapper86_f8218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 47) = a (.wire 36 23) * a (.virt 6624) := by
  have c37779 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37780 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37781 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_11
  simp only [← c37779, ← c37780, ← c37781] at e_598_11
  have hr := e_598_11
  linear_combination hr

theorem publicBatchWrapper86_f8219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 51) = a (.wire 36 23) * a (.virt 6625) := by
  have c37782 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37783 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37784 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_12
  simp only [← c37782, ← c37783, ← c37784] at e_598_12
  have hr := e_598_12
  linear_combination hr

theorem publicBatchWrapper86_f8220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 55) = a (.wire 36 23) * a (.virt 6626) := by
  have c37785 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37786 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37787 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_13
  simp only [← c37785, ← c37786, ← c37787] at e_598_13
  have hr := e_598_13
  linear_combination hr

theorem publicBatchWrapper86_f8221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 59) = a (.wire 36 23) * a (.virt 6627) := by
  have c37788 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37789 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37790 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_14
  simp only [← c37788, ← c37789, ← c37790] at e_598_14
  have hr := e_598_14
  linear_combination hr

theorem publicBatchWrapper86_f8222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 63) = a (.wire 36 23) * a (.virt 6628) := by
  have c37791 := (publicBatchWrapper86_copies1180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37792 := (publicBatchWrapper86_copies1181 a h).1
  have c37793 := (publicBatchWrapper86_copies1181 a h).2.1
  have e_598_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_15
  simp only [← c37791, ← c37792, ← c37793] at e_598_15
  have hr := e_598_15
  linear_combination hr

theorem publicBatchWrapper86_f8223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 67) = a (.wire 36 23) * a (.virt 6629) := by
  have c37794 := (publicBatchWrapper86_copies1181 a h).2.2.1
  have c37795 := (publicBatchWrapper86_copies1181 a h).2.2.2.1
  have c37796 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.1
  have e_598_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_16
  simp only [← c37794, ← c37795, ← c37796] at e_598_16
  have hr := e_598_16
  linear_combination hr

theorem publicBatchWrapper86_f8224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 71) = a (.wire 36 23) * a (.virt 6630) := by
  have c37797 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.1
  have c37798 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.1
  have c37799 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.1
  have e_598_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_17
  simp only [← c37797, ← c37798, ← c37799] at e_598_17
  have hr := e_598_17
  linear_combination hr

theorem publicBatchWrapper86_f8225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 75) = a (.wire 36 23) * a (.virt 6631) := by
  have c37800 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.1
  have c37801 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.1
  have c37802 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_598_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_18
  simp only [← c37800, ← c37801, ← c37802] at e_598_18
  have hr := e_598_18
  linear_combination hr

theorem publicBatchWrapper86_f8226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 79) = a (.wire 36 23) * a (.virt 6632) := by
  have c37803 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37804 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37805 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_19
  simp only [← c37803, ← c37804, ← c37805] at e_598_19
  have hr := e_598_19
  linear_combination hr

theorem publicBatchWrapper86_f8227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 3) = a (.wire 36 23) * a (.virt 6633) := by
  have c37806 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37807 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37808 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_0
  simp only [← c37806, ← c37807, ← c37808] at e_599_0
  have hr := e_599_0
  linear_combination hr

theorem publicBatchWrapper86_f8228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 7) = a (.wire 36 23) * a (.virt 6634) := by
  have c37809 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37810 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37811 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_1
  simp only [← c37809, ← c37810, ← c37811] at e_599_1
  have hr := e_599_1
  linear_combination hr

theorem publicBatchWrapper86_f8229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 11) = a (.wire 36 23) * a (.virt 6635) := by
  have c37812 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37813 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37814 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_2
  simp only [← c37812, ← c37813, ← c37814] at e_599_2
  have hr := e_599_2
  linear_combination hr

theorem publicBatchWrapper86_f8230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 15) = a (.wire 36 23) * a (.virt 6636) := by
  have c37815 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37816 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37817 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_3
  simp only [← c37815, ← c37816, ← c37817] at e_599_3
  have hr := e_599_3
  linear_combination hr

theorem publicBatchWrapper86_f8231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 19) = a (.wire 36 23) * a (.virt 6637) := by
  have c37818 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37819 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37820 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_4
  simp only [← c37818, ← c37819, ← c37820] at e_599_4
  have hr := e_599_4
  linear_combination hr

theorem publicBatchWrapper86_f8232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 23) = a (.wire 36 23) * a (.virt 6638) := by
  have c37821 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37822 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37823 := (publicBatchWrapper86_copies1181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_599_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_5
  simp only [← c37821, ← c37822, ← c37823] at e_599_5
  have hr := e_599_5
  linear_combination hr

theorem publicBatchWrapper86_f8233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 27) = a (.wire 36 23) * a (.virt 6639) := by
  have c37824 := (publicBatchWrapper86_copies1182 a h).1
  have c37825 := (publicBatchWrapper86_copies1182 a h).2.1
  have c37826 := (publicBatchWrapper86_copies1182 a h).2.2.1
  have e_599_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_6
  simp only [← c37824, ← c37825, ← c37826] at e_599_6
  have hr := e_599_6
  linear_combination hr

theorem publicBatchWrapper86_f8234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 31) = a (.wire 36 23) * a (.virt 6640) := by
  have c37827 := (publicBatchWrapper86_copies1182 a h).2.2.2.1
  have c37828 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.1
  have c37829 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.1
  have e_599_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_7
  simp only [← c37827, ← c37828, ← c37829] at e_599_7
  have hr := e_599_7
  linear_combination hr

theorem publicBatchWrapper86_f8235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 35) = a (.wire 36 23) * a (.virt 6641) := by
  have c37830 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.1
  have c37831 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.1
  have c37832 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.1
  have e_599_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_8
  simp only [← c37830, ← c37831, ← c37832] at e_599_8
  have hr := e_599_8
  linear_combination hr

theorem publicBatchWrapper86_f8236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 39) = a (.wire 36 23) * a (.virt 6642) := by
  have c37833 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.1
  have c37834 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37835 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_9
  simp only [← c37833, ← c37834, ← c37835] at e_599_9
  have hr := e_599_9
  linear_combination hr

theorem publicBatchWrapper86_f8237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 43) = a (.wire 36 23) * a (.virt 6643) := by
  have c37836 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37837 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37838 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_10
  simp only [← c37836, ← c37837, ← c37838] at e_599_10
  have hr := e_599_10
  linear_combination hr

theorem publicBatchWrapper86_f8238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 47) = a (.wire 36 23) * a (.virt 6644) := by
  have c37839 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37840 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37841 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_11
  simp only [← c37839, ← c37840, ← c37841] at e_599_11
  have hr := e_599_11
  linear_combination hr

theorem publicBatchWrapper86_f8239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 51) = a (.wire 36 23) * a (.virt 6645) := by
  have c37842 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37843 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37844 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_12
  simp only [← c37842, ← c37843, ← c37844] at e_599_12
  have hr := e_599_12
  linear_combination hr

theorem publicBatchWrapper86_f8240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 55) = a (.wire 36 23) * a (.virt 6646) := by
  have c37845 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37846 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37847 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_13
  simp only [← c37845, ← c37846, ← c37847] at e_599_13
  have hr := e_599_13
  linear_combination hr

theorem publicBatchWrapper86_f8241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 59) = a (.wire 36 23) * a (.virt 6647) := by
  have c37848 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37849 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37850 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_14
  simp only [← c37848, ← c37849, ← c37850] at e_599_14
  have hr := e_599_14
  linear_combination hr

theorem publicBatchWrapper86_f8242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 63) = a (.wire 36 23) * a (.virt 6648) := by
  have c37851 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37852 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37853 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_15
  simp only [← c37851, ← c37852, ← c37853] at e_599_15
  have hr := e_599_15
  linear_combination hr

theorem publicBatchWrapper86_f8243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 67) = a (.wire 36 23) * a (.virt 6649) := by
  have c37854 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37855 := (publicBatchWrapper86_copies1182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37856 := (publicBatchWrapper86_copies1183 a h).1
  have e_599_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_16
  simp only [← c37854, ← c37855, ← c37856] at e_599_16
  have hr := e_599_16
  linear_combination hr

theorem publicBatchWrapper86_f8244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 71) = a (.wire 36 23) * a (.virt 6650) := by
  have c37857 := (publicBatchWrapper86_copies1183 a h).2.1
  have c37858 := (publicBatchWrapper86_copies1183 a h).2.2.1
  have c37859 := (publicBatchWrapper86_copies1183 a h).2.2.2.1
  have e_599_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_17
  simp only [← c37857, ← c37858, ← c37859] at e_599_17
  have hr := e_599_17
  linear_combination hr

theorem publicBatchWrapper86_f8245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 75) = a (.wire 36 23) * a (.virt 6651) := by
  have c37860 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.1
  have c37861 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.1
  have c37862 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.1
  have e_599_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_18
  simp only [← c37860, ← c37861, ← c37862] at e_599_18
  have hr := e_599_18
  linear_combination hr

theorem publicBatchWrapper86_f8246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 79) = a (.wire 36 23) * a (.virt 6652) := by
  have c37863 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.1
  have c37864 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.1
  have c37865 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.1
  have e_599_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_19
  simp only [← c37863, ← c37864, ← c37865] at e_599_19
  have hr := e_599_19
  linear_combination hr

theorem publicBatchWrapper86_f8247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 3) = a (.wire 36 23) * a (.virt 6653) := by
  have c37866 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37867 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37868 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_0
  simp only [← c37866, ← c37867, ← c37868] at e_600_0
  have hr := e_600_0
  linear_combination hr

theorem publicBatchWrapper86_f8248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 7) = a (.wire 36 23) * a (.virt 6654) := by
  have c37869 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37870 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37871 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_1
  simp only [← c37869, ← c37870, ← c37871] at e_600_1
  have hr := e_600_1
  linear_combination hr

theorem publicBatchWrapper86_f8249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 11) = a (.wire 36 23) * a (.virt 6655) := by
  have c37872 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37873 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37874 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_2
  simp only [← c37872, ← c37873, ← c37874] at e_600_2
  have hr := e_600_2
  linear_combination hr

theorem publicBatchWrapper86_f8250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 15) = a (.wire 36 23) * a (.virt 6656) := by
  have c37875 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37876 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37877 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_3
  simp only [← c37875, ← c37876, ← c37877] at e_600_3
  have hr := e_600_3
  linear_combination hr

theorem publicBatchWrapper86_f8251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 19) = a (.wire 36 23) * a (.virt 6657) := by
  have c37878 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37879 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37880 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_4
  simp only [← c37878, ← c37879, ← c37880] at e_600_4
  have hr := e_600_4
  linear_combination hr

theorem publicBatchWrapper86_f8252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 23) = a (.wire 36 23) * a (.virt 6658) := by
  have c37881 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37882 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37883 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_5
  simp only [← c37881, ← c37882, ← c37883] at e_600_5
  have hr := e_600_5
  linear_combination hr

theorem publicBatchWrapper86_f8253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 27) = a (.wire 36 23) * a (.virt 6659) := by
  have c37884 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37885 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37886 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_6
  simp only [← c37884, ← c37885, ← c37886] at e_600_6
  have hr := e_600_6
  linear_combination hr

theorem publicBatchWrapper86_f8254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 31) = a (.wire 36 23) * a (.virt 6660) := by
  have c37887 := (publicBatchWrapper86_copies1183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37888 := (publicBatchWrapper86_copies1184 a h).1
  have c37889 := (publicBatchWrapper86_copies1184 a h).2.1
  have e_600_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_7
  simp only [← c37887, ← c37888, ← c37889] at e_600_7
  have hr := e_600_7
  linear_combination hr

theorem publicBatchWrapper86_f8255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 35) = a (.wire 36 23) * a (.virt 6661) := by
  have c37890 := (publicBatchWrapper86_copies1184 a h).2.2.1
  have c37891 := (publicBatchWrapper86_copies1184 a h).2.2.2.1
  have c37892 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.1
  have e_600_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_8
  simp only [← c37890, ← c37891, ← c37892] at e_600_8
  have hr := e_600_8
  linear_combination hr

theorem publicBatchWrapper86_f8256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 39) = a (.wire 36 23) * a (.virt 6662) := by
  have c37893 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.1
  have c37894 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.1
  have c37895 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.1
  have e_600_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_9
  simp only [← c37893, ← c37894, ← c37895] at e_600_9
  have hr := e_600_9
  linear_combination hr

theorem publicBatchWrapper86_f8257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 43) = a (.wire 36 23) * a (.virt 6663) := by
  have c37896 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.1
  have c37897 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.1
  have c37898 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_600_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_10
  simp only [← c37896, ← c37897, ← c37898] at e_600_10
  have hr := e_600_10
  linear_combination hr

theorem publicBatchWrapper86_f8258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 47) = a (.wire 36 23) * a (.virt 6664) := by
  have c37899 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37900 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37901 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_11
  simp only [← c37899, ← c37900, ← c37901] at e_600_11
  have hr := e_600_11
  linear_combination hr

theorem publicBatchWrapper86_f8259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 51) = a (.wire 36 23) * a (.virt 6665) := by
  have c37902 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37903 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37904 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_12
  simp only [← c37902, ← c37903, ← c37904] at e_600_12
  have hr := e_600_12
  linear_combination hr

theorem publicBatchWrapper86_f8260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 55) = a (.wire 36 23) * a (.virt 6666) := by
  have c37905 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37906 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37907 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_13
  simp only [← c37905, ← c37906, ← c37907] at e_600_13
  have hr := e_600_13
  linear_combination hr

theorem publicBatchWrapper86_f8261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 59) = a (.wire 36 23) * a (.virt 6667) := by
  have c37908 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37909 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37910 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_14
  simp only [← c37908, ← c37909, ← c37910] at e_600_14
  have hr := e_600_14
  linear_combination hr

theorem publicBatchWrapper86_f8262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 63) = a (.wire 36 23) * a (.virt 6668) := by
  have c37911 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37912 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37913 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_15
  simp only [← c37911, ← c37912, ← c37913] at e_600_15
  have hr := e_600_15
  linear_combination hr

theorem publicBatchWrapper86_f8263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 67) = a (.wire 36 23) * a (.virt 6669) := by
  have c37914 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37915 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37916 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_16
  simp only [← c37914, ← c37915, ← c37916] at e_600_16
  have hr := e_600_16
  linear_combination hr

theorem publicBatchWrapper86_f8264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 71) = a (.wire 36 23) * a (.virt 6670) := by
  have c37917 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37918 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37919 := (publicBatchWrapper86_copies1184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_600_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_17
  simp only [← c37917, ← c37918, ← c37919] at e_600_17
  have hr := e_600_17
  linear_combination hr

theorem publicBatchWrapper86_f8265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 75) = a (.wire 36 23) * a (.virt 6671) := by
  have c37920 := (publicBatchWrapper86_copies1185 a h).1
  have c37921 := (publicBatchWrapper86_copies1185 a h).2.1
  have c37922 := (publicBatchWrapper86_copies1185 a h).2.2.1
  have e_600_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_18
  simp only [← c37920, ← c37921, ← c37922] at e_600_18
  have hr := e_600_18
  linear_combination hr

theorem publicBatchWrapper86_f8266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 79) = a (.wire 36 23) * a (.virt 6672) := by
  have c37923 := (publicBatchWrapper86_copies1185 a h).2.2.2.1
  have c37924 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.1
  have c37925 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.1
  have e_600_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_19
  simp only [← c37923, ← c37924, ← c37925] at e_600_19
  have hr := e_600_19
  linear_combination hr

theorem publicBatchWrapper86_f8267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 3) = a (.wire 36 23) * a (.virt 6673) := by
  have c37926 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.1
  have c37927 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.1
  have c37928 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.1
  have e_601_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_0
  simp only [← c37926, ← c37927, ← c37928] at e_601_0
  have hr := e_601_0
  linear_combination hr

theorem publicBatchWrapper86_f8268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 7) = a (.wire 36 23) * a (.virt 6674) := by
  have c37929 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.1
  have c37930 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37931 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_1
  simp only [← c37929, ← c37930, ← c37931] at e_601_1
  have hr := e_601_1
  linear_combination hr

theorem publicBatchWrapper86_f8269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 11) = a (.wire 36 23) * a (.virt 6675) := by
  have c37932 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37933 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37934 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_2
  simp only [← c37932, ← c37933, ← c37934] at e_601_2
  have hr := e_601_2
  linear_combination hr

theorem publicBatchWrapper86_f8270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 15) = a (.wire 36 23) * a (.virt 6676) := by
  have c37935 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37936 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37937 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_3
  simp only [← c37935, ← c37936, ← c37937] at e_601_3
  have hr := e_601_3
  linear_combination hr

theorem publicBatchWrapper86_f8271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 19) = a (.wire 36 23) * a (.virt 6677) := by
  have c37938 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37939 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37940 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_4
  simp only [← c37938, ← c37939, ← c37940] at e_601_4
  have hr := e_601_4
  linear_combination hr

theorem publicBatchWrapper86_f8272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 23) = a (.wire 36 23) * a (.virt 6678) := by
  have c37941 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37942 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37943 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_5
  simp only [← c37941, ← c37942, ← c37943] at e_601_5
  have hr := e_601_5
  linear_combination hr

theorem publicBatchWrapper86_f8273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 27) = a (.wire 36 23) * a (.virt 6679) := by
  have c37944 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37945 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37946 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_6
  simp only [← c37944, ← c37945, ← c37946] at e_601_6
  have hr := e_601_6
  linear_combination hr

theorem publicBatchWrapper86_f8274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 31) = a (.wire 36 23) * a (.virt 6680) := by
  have c37947 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37948 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37949 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_7
  simp only [← c37947, ← c37948, ← c37949] at e_601_7
  have hr := e_601_7
  linear_combination hr

theorem publicBatchWrapper86_f8275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 35) = a (.wire 36 23) * a (.virt 6681) := by
  have c37950 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37951 := (publicBatchWrapper86_copies1185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37952 := (publicBatchWrapper86_copies1186 a h).1
  have e_601_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_8
  simp only [← c37950, ← c37951, ← c37952] at e_601_8
  have hr := e_601_8
  linear_combination hr

theorem publicBatchWrapper86_f8276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 39) = a (.wire 36 23) * a (.virt 6682) := by
  have c37953 := (publicBatchWrapper86_copies1186 a h).2.1
  have c37954 := (publicBatchWrapper86_copies1186 a h).2.2.1
  have c37955 := (publicBatchWrapper86_copies1186 a h).2.2.2.1
  have e_601_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_9
  simp only [← c37953, ← c37954, ← c37955] at e_601_9
  have hr := e_601_9
  linear_combination hr

theorem publicBatchWrapper86_f8277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 43) = a (.wire 36 23) * a (.virt 6683) := by
  have c37956 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.1
  have c37957 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.1
  have c37958 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.1
  have e_601_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_10
  simp only [← c37956, ← c37957, ← c37958] at e_601_10
  have hr := e_601_10
  linear_combination hr

theorem publicBatchWrapper86_f8278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 47) = a (.wire 36 23) * a (.virt 6684) := by
  have c37959 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.1
  have c37960 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.1
  have c37961 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.1
  have e_601_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_11
  simp only [← c37959, ← c37960, ← c37961] at e_601_11
  have hr := e_601_11
  linear_combination hr

theorem publicBatchWrapper86_f8279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 51) = a (.wire 36 23) * a (.virt 6685) := by
  have c37962 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37963 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37964 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_12
  simp only [← c37962, ← c37963, ← c37964] at e_601_12
  have hr := e_601_12
  linear_combination hr

theorem publicBatchWrapper86_f8280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 55) = a (.wire 36 23) * a (.virt 6686) := by
  have c37965 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37966 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37967 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_13
  simp only [← c37965, ← c37966, ← c37967] at e_601_13
  have hr := e_601_13
  linear_combination hr

theorem publicBatchWrapper86_f8281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 59) = a (.wire 36 23) * a (.virt 6687) := by
  have c37968 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37969 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37970 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_14
  simp only [← c37968, ← c37969, ← c37970] at e_601_14
  have hr := e_601_14
  linear_combination hr

theorem publicBatchWrapper86_f8282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 63) = a (.wire 36 23) * a (.virt 6688) := by
  have c37971 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37972 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37973 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_15
  simp only [← c37971, ← c37972, ← c37973] at e_601_15
  have hr := e_601_15
  linear_combination hr

theorem publicBatchWrapper86_f8283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 67) = a (.wire 36 23) * a (.virt 6689) := by
  have c37974 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37975 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37976 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_16
  simp only [← c37974, ← c37975, ← c37976] at e_601_16
  have hr := e_601_16
  linear_combination hr

theorem publicBatchWrapper86_f8284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 71) = a (.wire 36 23) * a (.virt 6690) := by
  have c37977 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37978 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37979 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_17
  simp only [← c37977, ← c37978, ← c37979] at e_601_17
  have hr := e_601_17
  linear_combination hr

theorem publicBatchWrapper86_f8285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 75) = a (.wire 36 23) * a (.virt 6691) := by
  have c37980 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37981 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37982 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_18
  simp only [← c37980, ← c37981, ← c37982] at e_601_18
  have hr := e_601_18
  linear_combination hr

theorem publicBatchWrapper86_f8286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 79) = a (.wire 36 23) * a (.virt 6692) := by
  have c37983 := (publicBatchWrapper86_copies1186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37984 := (publicBatchWrapper86_copies1187 a h).1
  have c37985 := (publicBatchWrapper86_copies1187 a h).2.1
  have e_601_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_19
  simp only [← c37983, ← c37984, ← c37985] at e_601_19
  have hr := e_601_19
  linear_combination hr

theorem publicBatchWrapper86_f8287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 3) = a (.wire 36 23) * a (.virt 6693) := by
  have c37986 := (publicBatchWrapper86_copies1187 a h).2.2.1
  have c37987 := (publicBatchWrapper86_copies1187 a h).2.2.2.1
  have c37988 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.1
  have e_602_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_0
  simp only [← c37986, ← c37987, ← c37988] at e_602_0
  have hr := e_602_0
  linear_combination hr

theorem publicBatchWrapper86_f8288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 7) = a (.wire 36 23) * a (.virt 6694) := by
  have c37989 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.1
  have c37990 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.1
  have c37991 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.1
  have e_602_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_1
  simp only [← c37989, ← c37990, ← c37991] at e_602_1
  have hr := e_602_1
  linear_combination hr

theorem publicBatchWrapper86_f8289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 11) = a (.wire 36 23) * a (.virt 6695) := by
  have c37992 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.1
  have c37993 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.1
  have c37994 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_602_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_2
  simp only [← c37992, ← c37993, ← c37994] at e_602_2
  have hr := e_602_2
  linear_combination hr

theorem publicBatchWrapper86_f8290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 15) = a (.wire 36 23) * a (.virt 6696) := by
  have c37995 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37996 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37997 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_3
  simp only [← c37995, ← c37996, ← c37997] at e_602_3
  have hr := e_602_3
  linear_combination hr

theorem publicBatchWrapper86_f8291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 19) = a (.wire 36 23) * a (.virt 6697) := by
  have c37998 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37999 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38000 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_4
  simp only [← c37998, ← c37999, ← c38000] at e_602_4
  have hr := e_602_4
  linear_combination hr

theorem publicBatchWrapper86_f8292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 23) = a (.wire 36 23) * a (.virt 6698) := by
  have c38001 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38002 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38003 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_5
  simp only [← c38001, ← c38002, ← c38003] at e_602_5
  have hr := e_602_5
  linear_combination hr

theorem publicBatchWrapper86_f8293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 27) = a (.wire 36 23) * a (.virt 6699) := by
  have c38004 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38005 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38006 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_6
  simp only [← c38004, ← c38005, ← c38006] at e_602_6
  have hr := e_602_6
  linear_combination hr

theorem publicBatchWrapper86_f8294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 31) = a (.wire 36 23) * a (.virt 6700) := by
  have c38007 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38008 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38009 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_7
  simp only [← c38007, ← c38008, ← c38009] at e_602_7
  have hr := e_602_7
  linear_combination hr

theorem publicBatchWrapper86_f8295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 35) = a (.wire 36 23) * a (.virt 6701) := by
  have c38010 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38011 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38012 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_8
  simp only [← c38010, ← c38011, ← c38012] at e_602_8
  have hr := e_602_8
  linear_combination hr

theorem publicBatchWrapper86_f8296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 39) = a (.wire 36 23) * a (.virt 6702) := by
  have c38013 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38014 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38015 := (publicBatchWrapper86_copies1187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_602_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_9
  simp only [← c38013, ← c38014, ← c38015] at e_602_9
  have hr := e_602_9
  linear_combination hr

theorem publicBatchWrapper86_f8297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 43) = a (.wire 36 23) * a (.virt 6703) := by
  have c38016 := (publicBatchWrapper86_copies1188 a h).1
  have c38017 := (publicBatchWrapper86_copies1188 a h).2.1
  have c38018 := (publicBatchWrapper86_copies1188 a h).2.2.1
  have e_602_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_10
  simp only [← c38016, ← c38017, ← c38018] at e_602_10
  have hr := e_602_10
  linear_combination hr

theorem publicBatchWrapper86_f8298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 47) = a (.wire 36 23) * a (.virt 6704) := by
  have c38019 := (publicBatchWrapper86_copies1188 a h).2.2.2.1
  have c38020 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.1
  have c38021 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.1
  have e_602_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_11
  simp only [← c38019, ← c38020, ← c38021] at e_602_11
  have hr := e_602_11
  linear_combination hr

theorem publicBatchWrapper86_f8299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 51) = a (.wire 36 23) * a (.virt 6705) := by
  have c38022 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.1
  have c38023 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.1
  have c38024 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.1
  have e_602_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_12
  simp only [← c38022, ← c38023, ← c38024] at e_602_12
  have hr := e_602_12
  linear_combination hr

theorem publicBatchWrapper86_f8300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 55) = a (.wire 36 23) * a (.virt 6706) := by
  have c38025 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.1
  have c38026 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38027 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_13
  simp only [← c38025, ← c38026, ← c38027] at e_602_13
  have hr := e_602_13
  linear_combination hr

theorem publicBatchWrapper86_f8301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 59) = a (.wire 36 23) * a (.virt 6707) := by
  have c38028 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38029 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38030 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_14
  simp only [← c38028, ← c38029, ← c38030] at e_602_14
  have hr := e_602_14
  linear_combination hr

theorem publicBatchWrapper86_f8302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 63) = a (.wire 36 23) * a (.virt 6708) := by
  have c38031 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38032 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38033 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_15
  simp only [← c38031, ← c38032, ← c38033] at e_602_15
  have hr := e_602_15
  linear_combination hr

theorem publicBatchWrapper86_f8303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 67) = a (.wire 36 23) * a (.virt 6709) := by
  have c38034 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38035 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38036 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_16
  simp only [← c38034, ← c38035, ← c38036] at e_602_16
  have hr := e_602_16
  linear_combination hr

theorem publicBatchWrapper86_f8304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 71) = a (.wire 36 23) * a (.virt 6710) := by
  have c38037 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38038 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38039 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_17
  simp only [← c38037, ← c38038, ← c38039] at e_602_17
  have hr := e_602_17
  linear_combination hr

theorem publicBatchWrapper86_f8305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 75) = a (.wire 36 23) * a (.virt 6711) := by
  have c38040 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38041 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38042 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_18
  simp only [← c38040, ← c38041, ← c38042] at e_602_18
  have hr := e_602_18
  linear_combination hr

theorem publicBatchWrapper86_f8306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 79) = a (.wire 36 23) * a (.virt 6712) := by
  have c38043 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38044 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38045 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_19
  simp only [← c38043, ← c38044, ← c38045] at e_602_19
  have hr := e_602_19
  linear_combination hr

theorem publicBatchWrapper86_f8307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 3) = a (.wire 36 23) * a (.virt 6713) := by
  have c38046 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38047 := (publicBatchWrapper86_copies1188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38048 := (publicBatchWrapper86_copies1189 a h).1
  have e_603_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_0
  simp only [← c38046, ← c38047, ← c38048] at e_603_0
  have hr := e_603_0
  linear_combination hr

theorem publicBatchWrapper86_f8308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 7) = a (.wire 36 23) * a (.virt 6714) := by
  have c38049 := (publicBatchWrapper86_copies1189 a h).2.1
  have c38050 := (publicBatchWrapper86_copies1189 a h).2.2.1
  have c38051 := (publicBatchWrapper86_copies1189 a h).2.2.2.1
  have e_603_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_1
  simp only [← c38049, ← c38050, ← c38051] at e_603_1
  have hr := e_603_1
  linear_combination hr

theorem publicBatchWrapper86_f8309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 11) = a (.wire 36 23) * a (.virt 6715) := by
  have c38052 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.1
  have c38053 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.1
  have c38054 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.1
  have e_603_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_2
  simp only [← c38052, ← c38053, ← c38054] at e_603_2
  have hr := e_603_2
  linear_combination hr

theorem publicBatchWrapper86_f8310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 15) = a (.wire 36 23) * a (.virt 6716) := by
  have c38055 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.1
  have c38056 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.1
  have c38057 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.1
  have e_603_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_3
  simp only [← c38055, ← c38056, ← c38057] at e_603_3
  have hr := e_603_3
  linear_combination hr

theorem publicBatchWrapper86_f8311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 19) = a (.wire 36 23) * a (.virt 6717) := by
  have c38058 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38059 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38060 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_4
  simp only [← c38058, ← c38059, ← c38060] at e_603_4
  have hr := e_603_4
  linear_combination hr

theorem publicBatchWrapper86_f8312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 23) = a (.wire 36 23) * a (.virt 6718) := by
  have c38061 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38062 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38063 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_5
  simp only [← c38061, ← c38062, ← c38063] at e_603_5
  have hr := e_603_5
  linear_combination hr

theorem publicBatchWrapper86_f8313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 27) = a (.wire 36 23) * a (.virt 6719) := by
  have c38064 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38065 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38066 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_6
  simp only [← c38064, ← c38065, ← c38066] at e_603_6
  have hr := e_603_6
  linear_combination hr

theorem publicBatchWrapper86_f8314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 31) = a (.wire 36 23) * a (.virt 6720) := by
  have c38067 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38068 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38069 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_7
  simp only [← c38067, ← c38068, ← c38069] at e_603_7
  have hr := e_603_7
  linear_combination hr

theorem publicBatchWrapper86_f8315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 35) = a (.wire 36 23) * a (.virt 6721) := by
  have c38070 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38071 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38072 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_8
  simp only [← c38070, ← c38071, ← c38072] at e_603_8
  have hr := e_603_8
  linear_combination hr

theorem publicBatchWrapper86_f8316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 39) = a (.wire 36 23) * a (.virt 6722) := by
  have c38073 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38074 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38075 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_9
  simp only [← c38073, ← c38074, ← c38075] at e_603_9
  have hr := e_603_9
  linear_combination hr

theorem publicBatchWrapper86_f8317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 43) = a (.wire 36 23) * a (.virt 6723) := by
  have c38076 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38077 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38078 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_10
  simp only [← c38076, ← c38077, ← c38078] at e_603_10
  have hr := e_603_10
  linear_combination hr

theorem publicBatchWrapper86_f8318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 47) = a (.wire 36 23) * a (.virt 6724) := by
  have c38079 := (publicBatchWrapper86_copies1189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38080 := (publicBatchWrapper86_copies1190 a h).1
  have c38081 := (publicBatchWrapper86_copies1190 a h).2.1
  have e_603_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_11
  simp only [← c38079, ← c38080, ← c38081] at e_603_11
  have hr := e_603_11
  linear_combination hr

theorem publicBatchWrapper86_f8319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 51) = a (.wire 36 23) * a (.virt 6725) := by
  have c38082 := (publicBatchWrapper86_copies1190 a h).2.2.1
  have c38083 := (publicBatchWrapper86_copies1190 a h).2.2.2.1
  have c38084 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.1
  have e_603_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_12
  simp only [← c38082, ← c38083, ← c38084] at e_603_12
  have hr := e_603_12
  linear_combination hr

theorem publicBatchWrapper86_f8320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 55) = a (.wire 36 23) * a (.virt 6726) := by
  have c38085 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.1
  have c38086 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.1
  have c38087 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.1
  have e_603_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_13
  simp only [← c38085, ← c38086, ← c38087] at e_603_13
  have hr := e_603_13
  linear_combination hr

theorem publicBatchWrapper86_f8321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 59) = a (.wire 36 23) * a (.virt 6727) := by
  have c38088 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.1
  have c38089 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.1
  have c38090 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_603_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_14
  simp only [← c38088, ← c38089, ← c38090] at e_603_14
  have hr := e_603_14
  linear_combination hr

theorem publicBatchWrapper86_f8322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 63) = a (.wire 36 23) * a (.virt 6728) := by
  have c38091 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38092 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38093 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_15
  simp only [← c38091, ← c38092, ← c38093] at e_603_15
  have hr := e_603_15
  linear_combination hr

theorem publicBatchWrapper86_f8323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 67) = a (.wire 36 23) * a (.virt 6729) := by
  have c38094 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38095 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38096 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_16
  simp only [← c38094, ← c38095, ← c38096] at e_603_16
  have hr := e_603_16
  linear_combination hr

theorem publicBatchWrapper86_f8324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 71) = a (.wire 36 23) * a (.virt 6730) := by
  have c38097 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38098 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38099 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_17
  simp only [← c38097, ← c38098, ← c38099] at e_603_17
  have hr := e_603_17
  linear_combination hr

theorem publicBatchWrapper86_f8325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 75) = a (.wire 36 23) * a (.virt 6731) := by
  have c38100 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38101 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38102 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_18
  simp only [← c38100, ← c38101, ← c38102] at e_603_18
  have hr := e_603_18
  linear_combination hr

theorem publicBatchWrapper86_f8326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 79) = a (.wire 36 23) * a (.virt 6732) := by
  have c38103 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38104 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38105 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_19
  simp only [← c38103, ← c38104, ← c38105] at e_603_19
  have hr := e_603_19
  linear_combination hr

theorem publicBatchWrapper86_f8327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 3) = a (.wire 36 23) * a (.virt 6733) := by
  have c38106 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38107 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38108 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_0
  simp only [← c38106, ← c38107, ← c38108] at e_604_0
  have hr := e_604_0
  linear_combination hr

theorem publicBatchWrapper86_f8328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 7) = a (.wire 36 23) * a (.virt 6734) := by
  have c38109 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38110 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38111 := (publicBatchWrapper86_copies1190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_604_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_1
  simp only [← c38109, ← c38110, ← c38111] at e_604_1
  have hr := e_604_1
  linear_combination hr

theorem publicBatchWrapper86_f8329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 11) = a (.wire 36 23) * a (.virt 6735) := by
  have c38112 := (publicBatchWrapper86_copies1191 a h).1
  have c38113 := (publicBatchWrapper86_copies1191 a h).2.1
  have c38114 := (publicBatchWrapper86_copies1191 a h).2.2.1
  have e_604_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_2
  simp only [← c38112, ← c38113, ← c38114] at e_604_2
  have hr := e_604_2
  linear_combination hr

theorem publicBatchWrapper86_f8330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 15) = a (.wire 36 23) * a (.virt 6736) := by
  have c38115 := (publicBatchWrapper86_copies1191 a h).2.2.2.1
  have c38116 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.1
  have c38117 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.1
  have e_604_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_3
  simp only [← c38115, ← c38116, ← c38117] at e_604_3
  have hr := e_604_3
  linear_combination hr

theorem publicBatchWrapper86_f8331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 19) = a (.wire 36 23) * a (.virt 6737) := by
  have c38118 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.1
  have c38119 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.1
  have c38120 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.1
  have e_604_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_4
  simp only [← c38118, ← c38119, ← c38120] at e_604_4
  have hr := e_604_4
  linear_combination hr

theorem publicBatchWrapper86_f8332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 23) = a (.wire 36 23) * a (.virt 6738) := by
  have c38121 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.1
  have c38122 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38123 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_5
  simp only [← c38121, ← c38122, ← c38123] at e_604_5
  have hr := e_604_5
  linear_combination hr

theorem publicBatchWrapper86_f8333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 27) = a (.wire 36 23) * a (.virt 6739) := by
  have c38124 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38125 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38126 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_6
  simp only [← c38124, ← c38125, ← c38126] at e_604_6
  have hr := e_604_6
  linear_combination hr

theorem publicBatchWrapper86_f8334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 31) = a (.wire 36 23) * a (.virt 6740) := by
  have c38127 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38128 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38129 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_7
  simp only [← c38127, ← c38128, ← c38129] at e_604_7
  have hr := e_604_7
  linear_combination hr

theorem publicBatchWrapper86_f8335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 35) = a (.wire 36 23) * a (.virt 6741) := by
  have c38130 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38131 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38132 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_8
  simp only [← c38130, ← c38131, ← c38132] at e_604_8
  have hr := e_604_8
  linear_combination hr

theorem publicBatchWrapper86_f8336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 39) = a (.wire 36 23) * a (.virt 6742) := by
  have c38133 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38134 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38135 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_9
  simp only [← c38133, ← c38134, ← c38135] at e_604_9
  have hr := e_604_9
  linear_combination hr

theorem publicBatchWrapper86_f8337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 43) = a (.wire 36 23) * a (.virt 6743) := by
  have c38136 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38137 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38138 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_10
  simp only [← c38136, ← c38137, ← c38138] at e_604_10
  have hr := e_604_10
  linear_combination hr

theorem publicBatchWrapper86_f8338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 47) = a (.wire 36 23) * a (.virt 6744) := by
  have c38139 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38140 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38141 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_11
  simp only [← c38139, ← c38140, ← c38141] at e_604_11
  have hr := e_604_11
  linear_combination hr

theorem publicBatchWrapper86_f8339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 51) = a (.wire 36 23) * a (.virt 6745) := by
  have c38142 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38143 := (publicBatchWrapper86_copies1191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38144 := (publicBatchWrapper86_copies1192 a h).1
  have e_604_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_12
  simp only [← c38142, ← c38143, ← c38144] at e_604_12
  have hr := e_604_12
  linear_combination hr

theorem publicBatchWrapper86_f8340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 55) = a (.wire 36 23) * a (.virt 6746) := by
  have c38145 := (publicBatchWrapper86_copies1192 a h).2.1
  have c38146 := (publicBatchWrapper86_copies1192 a h).2.2.1
  have c38147 := (publicBatchWrapper86_copies1192 a h).2.2.2.1
  have e_604_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_13
  simp only [← c38145, ← c38146, ← c38147] at e_604_13
  have hr := e_604_13
  linear_combination hr

theorem publicBatchWrapper86_f8341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 59) = a (.wire 36 23) * a (.virt 6747) := by
  have c38148 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.1
  have c38149 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.1
  have c38150 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.1
  have e_604_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_14
  simp only [← c38148, ← c38149, ← c38150] at e_604_14
  have hr := e_604_14
  linear_combination hr

theorem publicBatchWrapper86_f8342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 63) = a (.wire 36 23) * a (.virt 6748) := by
  have c38151 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.1
  have c38152 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.1
  have c38153 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.1
  have e_604_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_15
  simp only [← c38151, ← c38152, ← c38153] at e_604_15
  have hr := e_604_15
  linear_combination hr

theorem publicBatchWrapper86_f8343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 67) = a (.wire 36 23) * a (.virt 6749) := by
  have c38154 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38155 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38156 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_16
  simp only [← c38154, ← c38155, ← c38156] at e_604_16
  have hr := e_604_16
  linear_combination hr

theorem publicBatchWrapper86_f8344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 71) = a (.wire 36 23) * a (.virt 6750) := by
  have c38157 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38158 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38159 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_17
  simp only [← c38157, ← c38158, ← c38159] at e_604_17
  have hr := e_604_17
  linear_combination hr

theorem publicBatchWrapper86_f8345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 75) = a (.wire 36 23) * a (.virt 6751) := by
  have c38160 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38161 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38162 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_18
  simp only [← c38160, ← c38161, ← c38162] at e_604_18
  have hr := e_604_18
  linear_combination hr

theorem publicBatchWrapper86_f8346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 604 79) = a (.wire 36 23) * a (.virt 6752) := by
  have c38163 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38164 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38165 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_604_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row604 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_604_19
  simp only [← c38163, ← c38164, ← c38165] at e_604_19
  have hr := e_604_19
  linear_combination hr

theorem publicBatchWrapper86_f8347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 3) = a (.wire 36 23) * a (.virt 6753) := by
  have c38166 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38167 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38168 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_0
  simp only [← c38166, ← c38167, ← c38168] at e_605_0
  have hr := e_605_0
  linear_combination hr

theorem publicBatchWrapper86_f8348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 7) = a (.wire 36 23) * a (.virt 6754) := by
  have c38169 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38170 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38171 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_1
  simp only [← c38169, ← c38170, ← c38171] at e_605_1
  have hr := e_605_1
  linear_combination hr

theorem publicBatchWrapper86_f8349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 11) = a (.wire 36 23) * a (.virt 6755) := by
  have c38172 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38173 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38174 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_2
  simp only [← c38172, ← c38173, ← c38174] at e_605_2
  have hr := e_605_2
  linear_combination hr

theorem publicBatchWrapper86_f8350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 15) = a (.wire 36 23) * a (.virt 6756) := by
  have c38175 := (publicBatchWrapper86_copies1192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38176 := (publicBatchWrapper86_copies1193 a h).1
  have c38177 := (publicBatchWrapper86_copies1193 a h).2.1
  have e_605_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_3
  simp only [← c38175, ← c38176, ← c38177] at e_605_3
  have hr := e_605_3
  linear_combination hr

theorem publicBatchWrapper86_f8351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 19) = a (.wire 36 23) * a (.virt 6757) := by
  have c38178 := (publicBatchWrapper86_copies1193 a h).2.2.1
  have c38179 := (publicBatchWrapper86_copies1193 a h).2.2.2.1
  have c38180 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.1
  have e_605_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_4
  simp only [← c38178, ← c38179, ← c38180] at e_605_4
  have hr := e_605_4
  linear_combination hr

theorem publicBatchWrapper86_f8352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 23) = a (.wire 36 23) * a (.virt 6758) := by
  have c38181 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.1
  have c38182 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.1
  have c38183 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.1
  have e_605_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_5
  simp only [← c38181, ← c38182, ← c38183] at e_605_5
  have hr := e_605_5
  linear_combination hr

theorem publicBatchWrapper86_f8353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 27) = a (.wire 36 23) * a (.virt 6759) := by
  have c38184 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.1
  have c38185 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.1
  have c38186 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_605_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_6
  simp only [← c38184, ← c38185, ← c38186] at e_605_6
  have hr := e_605_6
  linear_combination hr

theorem publicBatchWrapper86_f8354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 31) = a (.wire 36 23) * a (.virt 6760) := by
  have c38187 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38188 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38189 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_7
  simp only [← c38187, ← c38188, ← c38189] at e_605_7
  have hr := e_605_7
  linear_combination hr

theorem publicBatchWrapper86_f8355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 35) = a (.wire 36 23) * a (.virt 6761) := by
  have c38190 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38191 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38192 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_8
  simp only [← c38190, ← c38191, ← c38192] at e_605_8
  have hr := e_605_8
  linear_combination hr

theorem publicBatchWrapper86_f8356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 39) = a (.wire 36 23) * a (.virt 6762) := by
  have c38193 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38194 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38195 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_9
  simp only [← c38193, ← c38194, ← c38195] at e_605_9
  have hr := e_605_9
  linear_combination hr

theorem publicBatchWrapper86_f8357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 43) = a (.wire 36 23) * a (.virt 6763) := by
  have c38196 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38197 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38198 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_10
  simp only [← c38196, ← c38197, ← c38198] at e_605_10
  have hr := e_605_10
  linear_combination hr

theorem publicBatchWrapper86_f8358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 47) = a (.wire 36 23) * a (.virt 6764) := by
  have c38199 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38200 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38201 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_11
  simp only [← c38199, ← c38200, ← c38201] at e_605_11
  have hr := e_605_11
  linear_combination hr

theorem publicBatchWrapper86_f8359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 51) = a (.wire 36 23) * a (.virt 6765) := by
  have c38202 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38203 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38204 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_12
  simp only [← c38202, ← c38203, ← c38204] at e_605_12
  have hr := e_605_12
  linear_combination hr

theorem publicBatchWrapper86_f8360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 55) = a (.wire 36 23) * a (.virt 6766) := by
  have c38205 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38206 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38207 := (publicBatchWrapper86_copies1193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_605_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_13
  simp only [← c38205, ← c38206, ← c38207] at e_605_13
  have hr := e_605_13
  linear_combination hr

theorem publicBatchWrapper86_f8361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 59) = a (.wire 36 23) * a (.virt 6767) := by
  have c38208 := (publicBatchWrapper86_copies1194 a h).1
  have c38209 := (publicBatchWrapper86_copies1194 a h).2.1
  have c38210 := (publicBatchWrapper86_copies1194 a h).2.2.1
  have e_605_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_14
  simp only [← c38208, ← c38209, ← c38210] at e_605_14
  have hr := e_605_14
  linear_combination hr

theorem publicBatchWrapper86_f8362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 63) = a (.wire 36 23) * a (.virt 6768) := by
  have c38211 := (publicBatchWrapper86_copies1194 a h).2.2.2.1
  have c38212 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.1
  have c38213 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.1
  have e_605_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_15
  simp only [← c38211, ← c38212, ← c38213] at e_605_15
  have hr := e_605_15
  linear_combination hr

theorem publicBatchWrapper86_f8363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 67) = a (.wire 36 23) * a (.virt 6769) := by
  have c38214 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.1
  have c38215 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.1
  have c38216 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.1
  have e_605_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_16
  simp only [← c38214, ← c38215, ← c38216] at e_605_16
  have hr := e_605_16
  linear_combination hr

theorem publicBatchWrapper86_f8364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 71) = a (.wire 36 59) * a (.virt 6810) := by
  have c38217 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.1
  have c38218 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38219 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_17
  simp only [← c38217, ← c38218, ← c38219] at e_605_17
  have hr := e_605_17
  linear_combination hr

theorem publicBatchWrapper86_f8365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 75) = a (.wire 36 59) * a (.virt 6811) := by
  have c38220 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38221 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38222 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_18
  simp only [← c38220, ← c38221, ← c38222] at e_605_18
  have hr := e_605_18
  linear_combination hr

theorem publicBatchWrapper86_f8366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 605 79) = a (.wire 36 59) * a (.virt 6812) := by
  have c38223 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38224 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38225 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_605_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row605 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_605_19
  simp only [← c38223, ← c38224, ← c38225] at e_605_19
  have hr := e_605_19
  linear_combination hr

theorem publicBatchWrapper86_f8367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 3) = a (.wire 36 59) * a (.virt 6813) := by
  have c38226 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38227 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38228 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_0
  simp only [← c38226, ← c38227, ← c38228] at e_606_0
  have hr := e_606_0
  linear_combination hr

theorem publicBatchWrapper86_f8368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 7) = a (.wire 36 59) * a (.virt 6814) := by
  have c38229 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38230 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38231 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_1
  simp only [← c38229, ← c38230, ← c38231] at e_606_1
  have hr := e_606_1
  linear_combination hr

theorem publicBatchWrapper86_f8369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 11) = a (.wire 36 59) * a (.virt 6815) := by
  have c38232 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38233 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38234 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_2
  simp only [← c38232, ← c38233, ← c38234] at e_606_2
  have hr := e_606_2
  linear_combination hr

theorem publicBatchWrapper86_f8370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 15) = a (.wire 36 59) * a (.virt 6816) := by
  have c38235 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38236 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38237 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_3
  simp only [← c38235, ← c38236, ← c38237] at e_606_3
  have hr := e_606_3
  linear_combination hr

theorem publicBatchWrapper86_f8371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 19) = a (.wire 36 59) * a (.virt 6817) := by
  have c38238 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38239 := (publicBatchWrapper86_copies1194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38240 := (publicBatchWrapper86_copies1195 a h).1
  have e_606_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_4
  simp only [← c38238, ← c38239, ← c38240] at e_606_4
  have hr := e_606_4
  linear_combination hr

theorem publicBatchWrapper86_f8372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 23) = a (.wire 36 59) * a (.virt 6818) := by
  have c38241 := (publicBatchWrapper86_copies1195 a h).2.1
  have c38242 := (publicBatchWrapper86_copies1195 a h).2.2.1
  have c38243 := (publicBatchWrapper86_copies1195 a h).2.2.2.1
  have e_606_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_5
  simp only [← c38241, ← c38242, ← c38243] at e_606_5
  have hr := e_606_5
  linear_combination hr

theorem publicBatchWrapper86_f8373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 27) = a (.wire 36 59) * a (.virt 6819) := by
  have c38244 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.1
  have c38245 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.1
  have c38246 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.1
  have e_606_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_6
  simp only [← c38244, ← c38245, ← c38246] at e_606_6
  have hr := e_606_6
  linear_combination hr

theorem publicBatchWrapper86_f8374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 31) = a (.wire 36 59) * a (.virt 6820) := by
  have c38247 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.1
  have c38248 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.1
  have c38249 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.1
  have e_606_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_7
  simp only [← c38247, ← c38248, ← c38249] at e_606_7
  have hr := e_606_7
  linear_combination hr

theorem publicBatchWrapper86_f8375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 35) = a (.wire 36 59) * a (.virt 6821) := by
  have c38250 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38251 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38252 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_8
  simp only [← c38250, ← c38251, ← c38252] at e_606_8
  have hr := e_606_8
  linear_combination hr

theorem publicBatchWrapper86_f8376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 39) = a (.wire 36 59) * a (.virt 6822) := by
  have c38253 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38254 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38255 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_9
  simp only [← c38253, ← c38254, ← c38255] at e_606_9
  have hr := e_606_9
  linear_combination hr

theorem publicBatchWrapper86_f8377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 43) = a (.wire 36 59) * a (.virt 6823) := by
  have c38256 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38257 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38258 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_10
  simp only [← c38256, ← c38257, ← c38258] at e_606_10
  have hr := e_606_10
  linear_combination hr

theorem publicBatchWrapper86_f8378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 47) = a (.wire 36 59) * a (.virt 6824) := by
  have c38259 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38260 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38261 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_11
  simp only [← c38259, ← c38260, ← c38261] at e_606_11
  have hr := e_606_11
  linear_combination hr

theorem publicBatchWrapper86_f8379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 51) = a (.wire 36 59) * a (.virt 6825) := by
  have c38262 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38263 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38264 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_12
  simp only [← c38262, ← c38263, ← c38264] at e_606_12
  have hr := e_606_12
  linear_combination hr

theorem publicBatchWrapper86_f8380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 55) = a (.wire 36 59) * a (.virt 6826) := by
  have c38265 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38266 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38267 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_13
  simp only [← c38265, ← c38266, ← c38267] at e_606_13
  have hr := e_606_13
  linear_combination hr

theorem publicBatchWrapper86_f8381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 59) = a (.wire 36 59) * a (.virt 6827) := by
  have c38268 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38269 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38270 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_14
  simp only [← c38268, ← c38269, ← c38270] at e_606_14
  have hr := e_606_14
  linear_combination hr

theorem publicBatchWrapper86_f8382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 63) = a (.wire 36 59) * a (.virt 6828) := by
  have c38271 := (publicBatchWrapper86_copies1195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38272 := (publicBatchWrapper86_copies1196 a h).1
  have c38273 := (publicBatchWrapper86_copies1196 a h).2.1
  have e_606_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_15
  simp only [← c38271, ← c38272, ← c38273] at e_606_15
  have hr := e_606_15
  linear_combination hr

theorem publicBatchWrapper86_f8383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 67) = a (.wire 36 59) * a (.virt 6829) := by
  have c38274 := (publicBatchWrapper86_copies1196 a h).2.2.1
  have c38275 := (publicBatchWrapper86_copies1196 a h).2.2.2.1
  have c38276 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.1
  have e_606_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_16
  simp only [← c38274, ← c38275, ← c38276] at e_606_16
  have hr := e_606_16
  linear_combination hr

theorem publicBatchWrapper86_f8384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 71) = a (.wire 36 59) * a (.virt 6830) := by
  have c38277 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.1
  have c38278 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.1
  have c38279 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.1
  have e_606_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_17
  simp only [← c38277, ← c38278, ← c38279] at e_606_17
  have hr := e_606_17
  linear_combination hr

theorem publicBatchWrapper86_f8385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 75) = a (.wire 36 59) * a (.virt 6831) := by
  have c38280 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.1
  have c38281 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.1
  have c38282 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_606_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_18
  simp only [← c38280, ← c38281, ← c38282] at e_606_18
  have hr := e_606_18
  linear_combination hr

theorem publicBatchWrapper86_f8386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 606 79) = a (.wire 36 59) * a (.virt 6832) := by
  have c38283 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38284 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38285 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_606_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row606 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_606_19
  simp only [← c38283, ← c38284, ← c38285] at e_606_19
  have hr := e_606_19
  linear_combination hr

theorem publicBatchWrapper86_f8387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 3) = a (.wire 36 59) * a (.virt 6833) := by
  have c38286 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38287 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38288 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_0
  simp only [← c38286, ← c38287, ← c38288] at e_607_0
  have hr := e_607_0
  linear_combination hr

theorem publicBatchWrapper86_f8388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 7) = a (.wire 36 59) * a (.virt 6834) := by
  have c38289 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38290 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38291 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_1
  simp only [← c38289, ← c38290, ← c38291] at e_607_1
  have hr := e_607_1
  linear_combination hr

theorem publicBatchWrapper86_f8389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 11) = a (.wire 36 59) * a (.virt 6835) := by
  have c38292 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38293 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38294 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_2
  simp only [← c38292, ← c38293, ← c38294] at e_607_2
  have hr := e_607_2
  linear_combination hr

theorem publicBatchWrapper86_f8390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 15) = a (.wire 36 59) * a (.virt 6836) := by
  have c38295 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38296 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38297 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_3
  simp only [← c38295, ← c38296, ← c38297] at e_607_3
  have hr := e_607_3
  linear_combination hr

theorem publicBatchWrapper86_f8391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 19) = a (.wire 36 59) * a (.virt 6837) := by
  have c38298 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38299 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38300 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_4
  simp only [← c38298, ← c38299, ← c38300] at e_607_4
  have hr := e_607_4
  linear_combination hr

theorem publicBatchWrapper86_f8392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 23) = a (.wire 36 59) * a (.virt 6838) := by
  have c38301 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38302 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38303 := (publicBatchWrapper86_copies1196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_607_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_5
  simp only [← c38301, ← c38302, ← c38303] at e_607_5
  have hr := e_607_5
  linear_combination hr

theorem publicBatchWrapper86_f8393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 27) = a (.wire 36 59) * a (.virt 6839) := by
  have c38304 := (publicBatchWrapper86_copies1197 a h).1
  have c38305 := (publicBatchWrapper86_copies1197 a h).2.1
  have c38306 := (publicBatchWrapper86_copies1197 a h).2.2.1
  have e_607_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_6
  simp only [← c38304, ← c38305, ← c38306] at e_607_6
  have hr := e_607_6
  linear_combination hr

theorem publicBatchWrapper86_f8394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 31) = a (.wire 36 59) * a (.virt 6840) := by
  have c38307 := (publicBatchWrapper86_copies1197 a h).2.2.2.1
  have c38308 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.1
  have c38309 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.1
  have e_607_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_7
  simp only [← c38307, ← c38308, ← c38309] at e_607_7
  have hr := e_607_7
  linear_combination hr

theorem publicBatchWrapper86_f8395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 35) = a (.wire 36 59) * a (.virt 6841) := by
  have c38310 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.1
  have c38311 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.1
  have c38312 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.1
  have e_607_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_8
  simp only [← c38310, ← c38311, ← c38312] at e_607_8
  have hr := e_607_8
  linear_combination hr

theorem publicBatchWrapper86_f8396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 39) = a (.wire 36 59) * a (.virt 6842) := by
  have c38313 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.1
  have c38314 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38315 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_9
  simp only [← c38313, ← c38314, ← c38315] at e_607_9
  have hr := e_607_9
  linear_combination hr

theorem publicBatchWrapper86_f8397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 43) = a (.wire 36 59) * a (.virt 6843) := by
  have c38316 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38317 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38318 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_10
  simp only [← c38316, ← c38317, ← c38318] at e_607_10
  have hr := e_607_10
  linear_combination hr

theorem publicBatchWrapper86_f8398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 47) = a (.wire 36 59) * a (.virt 6844) := by
  have c38319 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38320 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38321 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_11
  simp only [← c38319, ← c38320, ← c38321] at e_607_11
  have hr := e_607_11
  linear_combination hr

theorem publicBatchWrapper86_f8399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 51) = a (.wire 36 59) * a (.virt 6845) := by
  have c38322 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38323 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38324 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_12
  simp only [← c38322, ← c38323, ← c38324] at e_607_12
  have hr := e_607_12
  linear_combination hr

theorem publicBatchWrapper86_f8400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 55) = a (.wire 36 59) * a (.virt 6846) := by
  have c38325 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38326 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38327 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_13
  simp only [← c38325, ← c38326, ← c38327] at e_607_13
  have hr := e_607_13
  linear_combination hr

theorem publicBatchWrapper86_f8401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 59) = a (.wire 36 59) * a (.virt 6847) := by
  have c38328 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38329 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38330 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_14
  simp only [← c38328, ← c38329, ← c38330] at e_607_14
  have hr := e_607_14
  linear_combination hr

theorem publicBatchWrapper86_f8402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 63) = a (.wire 36 59) * a (.virt 6848) := by
  have c38331 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38332 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38333 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_607_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_15
  simp only [← c38331, ← c38332, ← c38333] at e_607_15
  have hr := e_607_15
  linear_combination hr

theorem publicBatchWrapper86_f8403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 67) = a (.wire 36 59) * a (.virt 6849) := by
  have c38334 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38335 := (publicBatchWrapper86_copies1197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38336 := (publicBatchWrapper86_copies1198 a h).1
  have e_607_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_16
  simp only [← c38334, ← c38335, ← c38336] at e_607_16
  have hr := e_607_16
  linear_combination hr

theorem publicBatchWrapper86_f8404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 71) = a (.wire 36 59) * a (.virt 6850) := by
  have c38337 := (publicBatchWrapper86_copies1198 a h).2.1
  have c38338 := (publicBatchWrapper86_copies1198 a h).2.2.1
  have c38339 := (publicBatchWrapper86_copies1198 a h).2.2.2.1
  have e_607_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_17
  simp only [← c38337, ← c38338, ← c38339] at e_607_17
  have hr := e_607_17
  linear_combination hr

theorem publicBatchWrapper86_f8405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 75) = a (.wire 36 59) * a (.virt 6851) := by
  have c38340 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.1
  have c38341 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.1
  have c38342 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.1
  have e_607_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_18
  simp only [← c38340, ← c38341, ← c38342] at e_607_18
  have hr := e_607_18
  linear_combination hr

theorem publicBatchWrapper86_f8406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 607 79) = a (.wire 36 59) * a (.virt 6852) := by
  have c38343 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.1
  have c38344 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.1
  have c38345 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.1
  have e_607_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row607 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_607_19
  simp only [← c38343, ← c38344, ← c38345] at e_607_19
  have hr := e_607_19
  linear_combination hr

theorem publicBatchWrapper86_f8407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 3) = a (.wire 36 59) * a (.virt 6853) := by
  have c38346 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38347 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38348 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_0
  simp only [← c38346, ← c38347, ← c38348] at e_608_0
  have hr := e_608_0
  linear_combination hr

theorem publicBatchWrapper86_f8408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 7) = a (.wire 36 59) * a (.virt 6854) := by
  have c38349 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38350 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38351 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_1
  simp only [← c38349, ← c38350, ← c38351] at e_608_1
  have hr := e_608_1
  linear_combination hr

theorem publicBatchWrapper86_f8409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 11) = a (.wire 36 59) * a (.virt 6855) := by
  have c38352 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38353 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38354 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_2
  simp only [← c38352, ← c38353, ← c38354] at e_608_2
  have hr := e_608_2
  linear_combination hr

theorem publicBatchWrapper86_f8410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 15) = a (.wire 36 59) * a (.virt 6856) := by
  have c38355 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38356 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38357 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_3
  simp only [← c38355, ← c38356, ← c38357] at e_608_3
  have hr := e_608_3
  linear_combination hr

theorem publicBatchWrapper86_f8411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 19) = a (.wire 36 59) * a (.virt 6857) := by
  have c38358 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38359 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38360 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_4
  simp only [← c38358, ← c38359, ← c38360] at e_608_4
  have hr := e_608_4
  linear_combination hr

theorem publicBatchWrapper86_f8412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 23) = a (.wire 36 59) * a (.virt 6858) := by
  have c38361 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38362 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38363 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_5
  simp only [← c38361, ← c38362, ← c38363] at e_608_5
  have hr := e_608_5
  linear_combination hr

theorem publicBatchWrapper86_f8413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 27) = a (.wire 36 59) * a (.virt 6859) := by
  have c38364 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38365 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38366 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_6
  simp only [← c38364, ← c38365, ← c38366] at e_608_6
  have hr := e_608_6
  linear_combination hr

theorem publicBatchWrapper86_f8414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 31) = a (.wire 36 59) * a (.virt 6860) := by
  have c38367 := (publicBatchWrapper86_copies1198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38368 := (publicBatchWrapper86_copies1199 a h).1
  have c38369 := (publicBatchWrapper86_copies1199 a h).2.1
  have e_608_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_7
  simp only [← c38367, ← c38368, ← c38369] at e_608_7
  have hr := e_608_7
  linear_combination hr

theorem publicBatchWrapper86_f8415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 35) = a (.wire 36 59) * a (.virt 6861) := by
  have c38370 := (publicBatchWrapper86_copies1199 a h).2.2.1
  have c38371 := (publicBatchWrapper86_copies1199 a h).2.2.2.1
  have c38372 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.1
  have e_608_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_8
  simp only [← c38370, ← c38371, ← c38372] at e_608_8
  have hr := e_608_8
  linear_combination hr

theorem publicBatchWrapper86_f8416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 39) = a (.wire 36 59) * a (.virt 6862) := by
  have c38373 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.1
  have c38374 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.1
  have c38375 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.1
  have e_608_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_9
  simp only [← c38373, ← c38374, ← c38375] at e_608_9
  have hr := e_608_9
  linear_combination hr

theorem publicBatchWrapper86_f8417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 43) = a (.wire 36 59) * a (.virt 6863) := by
  have c38376 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.1
  have c38377 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.1
  have c38378 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_608_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_10
  simp only [← c38376, ← c38377, ← c38378] at e_608_10
  have hr := e_608_10
  linear_combination hr

theorem publicBatchWrapper86_f8418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 47) = a (.wire 36 59) * a (.virt 6864) := by
  have c38379 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38380 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38381 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_11
  simp only [← c38379, ← c38380, ← c38381] at e_608_11
  have hr := e_608_11
  linear_combination hr

theorem publicBatchWrapper86_f8419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 51) = a (.wire 36 59) * a (.virt 6865) := by
  have c38382 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38383 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38384 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_12
  simp only [← c38382, ← c38383, ← c38384] at e_608_12
  have hr := e_608_12
  linear_combination hr

theorem publicBatchWrapper86_f8420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 55) = a (.wire 36 59) * a (.virt 6866) := by
  have c38385 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38386 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38387 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_13
  simp only [← c38385, ← c38386, ← c38387] at e_608_13
  have hr := e_608_13
  linear_combination hr

theorem publicBatchWrapper86_f8421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 59) = a (.wire 36 59) * a (.virt 6867) := by
  have c38388 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38389 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38390 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_14
  simp only [← c38388, ← c38389, ← c38390] at e_608_14
  have hr := e_608_14
  linear_combination hr

theorem publicBatchWrapper86_f8422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 63) = a (.wire 36 59) * a (.virt 6868) := by
  have c38391 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38392 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38393 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_15
  simp only [← c38391, ← c38392, ← c38393] at e_608_15
  have hr := e_608_15
  linear_combination hr

theorem publicBatchWrapper86_f8423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 67) = a (.wire 36 59) * a (.virt 6869) := by
  have c38394 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38395 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38396 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_608_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_16
  simp only [← c38394, ← c38395, ← c38396] at e_608_16
  have hr := e_608_16
  linear_combination hr

theorem publicBatchWrapper86_f8424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 71) = a (.wire 36 59) * a (.virt 6870) := by
  have c38397 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38398 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38399 := (publicBatchWrapper86_copies1199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_608_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_17
  simp only [← c38397, ← c38398, ← c38399] at e_608_17
  have hr := e_608_17
  linear_combination hr

theorem publicBatchWrapper86_f8425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 75) = a (.wire 36 59) * a (.virt 6871) := by
  have c38400 := (publicBatchWrapper86_copies1200 a h).1
  have c38401 := (publicBatchWrapper86_copies1200 a h).2.1
  have c38402 := (publicBatchWrapper86_copies1200 a h).2.2.1
  have e_608_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_18
  simp only [← c38400, ← c38401, ← c38402] at e_608_18
  have hr := e_608_18
  linear_combination hr

theorem publicBatchWrapper86_f8426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 608 79) = a (.wire 36 59) * a (.virt 6872) := by
  have c38403 := (publicBatchWrapper86_copies1200 a h).2.2.2.1
  have c38404 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.1
  have c38405 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.1
  have e_608_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row608 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_608_19
  simp only [← c38403, ← c38404, ← c38405] at e_608_19
  have hr := e_608_19
  linear_combination hr

theorem publicBatchWrapper86_f8427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 3) = a (.wire 36 59) * a (.virt 6873) := by
  have c38406 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.1
  have c38407 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.1
  have c38408 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.1
  have e_609_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_0
  simp only [← c38406, ← c38407, ← c38408] at e_609_0
  have hr := e_609_0
  linear_combination hr

theorem publicBatchWrapper86_f8428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 7) = a (.wire 36 59) * a (.virt 6874) := by
  have c38409 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.1
  have c38410 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38411 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_1
  simp only [← c38409, ← c38410, ← c38411] at e_609_1
  have hr := e_609_1
  linear_combination hr

theorem publicBatchWrapper86_f8429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 11) = a (.wire 36 59) * a (.virt 6875) := by
  have c38412 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38413 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38414 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_2
  simp only [← c38412, ← c38413, ← c38414] at e_609_2
  have hr := e_609_2
  linear_combination hr

theorem publicBatchWrapper86_f8430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 15) = a (.wire 36 59) * a (.virt 6876) := by
  have c38415 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38416 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38417 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_3
  simp only [← c38415, ← c38416, ← c38417] at e_609_3
  have hr := e_609_3
  linear_combination hr

theorem publicBatchWrapper86_f8431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 19) = a (.wire 36 59) * a (.virt 6877) := by
  have c38418 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38419 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38420 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_4
  simp only [← c38418, ← c38419, ← c38420] at e_609_4
  have hr := e_609_4
  linear_combination hr

theorem publicBatchWrapper86_f8432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 23) = a (.wire 36 59) * a (.virt 6878) := by
  have c38421 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38422 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38423 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_5
  simp only [← c38421, ← c38422, ← c38423] at e_609_5
  have hr := e_609_5
  linear_combination hr

theorem publicBatchWrapper86_f8433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 27) = a (.wire 36 59) * a (.virt 6879) := by
  have c38424 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38425 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38426 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_6
  simp only [← c38424, ← c38425, ← c38426] at e_609_6
  have hr := e_609_6
  linear_combination hr

theorem publicBatchWrapper86_f8434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 31) = a (.wire 36 59) * a (.virt 6880) := by
  have c38427 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38428 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38429 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_7
  simp only [← c38427, ← c38428, ← c38429] at e_609_7
  have hr := e_609_7
  linear_combination hr

theorem publicBatchWrapper86_f8435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 35) = a (.wire 36 59) * a (.virt 6881) := by
  have c38430 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38431 := (publicBatchWrapper86_copies1200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38432 := (publicBatchWrapper86_copies1201 a h).1
  have e_609_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_8
  simp only [← c38430, ← c38431, ← c38432] at e_609_8
  have hr := e_609_8
  linear_combination hr

theorem publicBatchWrapper86_f8436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 39) = a (.wire 36 59) * a (.virt 6882) := by
  have c38433 := (publicBatchWrapper86_copies1201 a h).2.1
  have c38434 := (publicBatchWrapper86_copies1201 a h).2.2.1
  have c38435 := (publicBatchWrapper86_copies1201 a h).2.2.2.1
  have e_609_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_9
  simp only [← c38433, ← c38434, ← c38435] at e_609_9
  have hr := e_609_9
  linear_combination hr

theorem publicBatchWrapper86_f8437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 43) = a (.wire 36 59) * a (.virt 6883) := by
  have c38436 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.1
  have c38437 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.1
  have c38438 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.1
  have e_609_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_10
  simp only [← c38436, ← c38437, ← c38438] at e_609_10
  have hr := e_609_10
  linear_combination hr

theorem publicBatchWrapper86_f8438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 47) = a (.wire 36 59) * a (.virt 6884) := by
  have c38439 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.1
  have c38440 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.1
  have c38441 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.1
  have e_609_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_11
  simp only [← c38439, ← c38440, ← c38441] at e_609_11
  have hr := e_609_11
  linear_combination hr

theorem publicBatchWrapper86_f8439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 51) = a (.wire 36 59) * a (.virt 6885) := by
  have c38442 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38443 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38444 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_12
  simp only [← c38442, ← c38443, ← c38444] at e_609_12
  have hr := e_609_12
  linear_combination hr

theorem publicBatchWrapper86_f8440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 55) = a (.wire 36 59) * a (.virt 6886) := by
  have c38445 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38446 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38447 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_13
  simp only [← c38445, ← c38446, ← c38447] at e_609_13
  have hr := e_609_13
  linear_combination hr

theorem publicBatchWrapper86_f8441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 59) = a (.wire 36 59) * a (.virt 6887) := by
  have c38448 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38449 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38450 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_14
  simp only [← c38448, ← c38449, ← c38450] at e_609_14
  have hr := e_609_14
  linear_combination hr

theorem publicBatchWrapper86_f8442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 63) = a (.wire 36 59) * a (.virt 6888) := by
  have c38451 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38452 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38453 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_15
  simp only [← c38451, ← c38452, ← c38453] at e_609_15
  have hr := e_609_15
  linear_combination hr

theorem publicBatchWrapper86_f8443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 67) = a (.wire 36 59) * a (.virt 6889) := by
  have c38454 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38455 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38456 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_16
  simp only [← c38454, ← c38455, ← c38456] at e_609_16
  have hr := e_609_16
  linear_combination hr

theorem publicBatchWrapper86_f8444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 71) = a (.wire 36 59) * a (.virt 6890) := by
  have c38457 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38458 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38459 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_17
  simp only [← c38457, ← c38458, ← c38459] at e_609_17
  have hr := e_609_17
  linear_combination hr

theorem publicBatchWrapper86_f8445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 75) = a (.wire 36 59) * a (.virt 6891) := by
  have c38460 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38461 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38462 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_609_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_18
  simp only [← c38460, ← c38461, ← c38462] at e_609_18
  have hr := e_609_18
  linear_combination hr

theorem publicBatchWrapper86_f8446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 609 79) = a (.wire 36 59) * a (.virt 6892) := by
  have c38463 := (publicBatchWrapper86_copies1201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38464 := (publicBatchWrapper86_copies1202 a h).1
  have c38465 := (publicBatchWrapper86_copies1202 a h).2.1
  have e_609_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row609 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_609_19
  simp only [← c38463, ← c38464, ← c38465] at e_609_19
  have hr := e_609_19
  linear_combination hr

theorem publicBatchWrapper86_f8447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 3) = a (.wire 36 59) * a (.virt 6893) := by
  have c38466 := (publicBatchWrapper86_copies1202 a h).2.2.1
  have c38467 := (publicBatchWrapper86_copies1202 a h).2.2.2.1
  have c38468 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.1
  have e_610_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_0
  simp only [← c38466, ← c38467, ← c38468] at e_610_0
  have hr := e_610_0
  linear_combination hr

theorem publicBatchWrapper86_f8448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 7) = a (.wire 36 59) * a (.virt 6894) := by
  have c38469 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.1
  have c38470 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.1
  have c38471 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.1
  have e_610_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_1
  simp only [← c38469, ← c38470, ← c38471] at e_610_1
  have hr := e_610_1
  linear_combination hr

theorem publicBatchWrapper86_f8449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 11) = a (.wire 36 59) * a (.virt 6895) := by
  have c38472 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.1
  have c38473 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.1
  have c38474 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_610_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_2
  simp only [← c38472, ← c38473, ← c38474] at e_610_2
  have hr := e_610_2
  linear_combination hr

theorem publicBatchWrapper86_f8450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 15) = a (.wire 36 59) * a (.virt 6896) := by
  have c38475 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38476 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38477 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_3
  simp only [← c38475, ← c38476, ← c38477] at e_610_3
  have hr := e_610_3
  linear_combination hr

theorem publicBatchWrapper86_f8451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 19) = a (.wire 36 59) * a (.virt 6897) := by
  have c38478 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38479 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38480 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_4
  simp only [← c38478, ← c38479, ← c38480] at e_610_4
  have hr := e_610_4
  linear_combination hr

theorem publicBatchWrapper86_f8452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 23) = a (.wire 36 59) * a (.virt 6898) := by
  have c38481 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38482 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38483 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_5
  simp only [← c38481, ← c38482, ← c38483] at e_610_5
  have hr := e_610_5
  linear_combination hr

theorem publicBatchWrapper86_f8453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 27) = a (.wire 36 59) * a (.virt 6899) := by
  have c38484 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38485 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38486 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_6
  simp only [← c38484, ← c38485, ← c38486] at e_610_6
  have hr := e_610_6
  linear_combination hr

theorem publicBatchWrapper86_f8454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 31) = a (.wire 36 59) * a (.virt 6900) := by
  have c38487 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38488 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38489 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_7
  simp only [← c38487, ← c38488, ← c38489] at e_610_7
  have hr := e_610_7
  linear_combination hr

theorem publicBatchWrapper86_f8455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 35) = a (.wire 36 59) * a (.virt 6901) := by
  have c38490 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38491 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38492 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_8
  simp only [← c38490, ← c38491, ← c38492] at e_610_8
  have hr := e_610_8
  linear_combination hr

theorem publicBatchWrapper86_f8456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 39) = a (.wire 36 59) * a (.virt 6902) := by
  have c38493 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38494 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38495 := (publicBatchWrapper86_copies1202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_610_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_9
  simp only [← c38493, ← c38494, ← c38495] at e_610_9
  have hr := e_610_9
  linear_combination hr

theorem publicBatchWrapper86_f8457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 43) = a (.wire 36 59) * a (.virt 6903) := by
  have c38496 := (publicBatchWrapper86_copies1203 a h).1
  have c38497 := (publicBatchWrapper86_copies1203 a h).2.1
  have c38498 := (publicBatchWrapper86_copies1203 a h).2.2.1
  have e_610_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_10
  simp only [← c38496, ← c38497, ← c38498] at e_610_10
  have hr := e_610_10
  linear_combination hr

theorem publicBatchWrapper86_f8458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 47) = a (.wire 36 59) * a (.virt 6904) := by
  have c38499 := (publicBatchWrapper86_copies1203 a h).2.2.2.1
  have c38500 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.1
  have c38501 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.1
  have e_610_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_11
  simp only [← c38499, ← c38500, ← c38501] at e_610_11
  have hr := e_610_11
  linear_combination hr

theorem publicBatchWrapper86_f8459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 51) = a (.wire 36 59) * a (.virt 6905) := by
  have c38502 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.1
  have c38503 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.1
  have c38504 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.1
  have e_610_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_12
  simp only [← c38502, ← c38503, ← c38504] at e_610_12
  have hr := e_610_12
  linear_combination hr

theorem publicBatchWrapper86_f8460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 55) = a (.wire 36 59) * a (.virt 6906) := by
  have c38505 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.1
  have c38506 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38507 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_13
  simp only [← c38505, ← c38506, ← c38507] at e_610_13
  have hr := e_610_13
  linear_combination hr

theorem publicBatchWrapper86_f8461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 59) = a (.wire 36 59) * a (.virt 6907) := by
  have c38508 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38509 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38510 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_14
  simp only [← c38508, ← c38509, ← c38510] at e_610_14
  have hr := e_610_14
  linear_combination hr

theorem publicBatchWrapper86_f8462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 63) = a (.wire 36 59) * a (.virt 6908) := by
  have c38511 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38512 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38513 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_15
  simp only [← c38511, ← c38512, ← c38513] at e_610_15
  have hr := e_610_15
  linear_combination hr

theorem publicBatchWrapper86_f8463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 67) = a (.wire 36 59) * a (.virt 6909) := by
  have c38514 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38515 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38516 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_16
  simp only [← c38514, ← c38515, ← c38516] at e_610_16
  have hr := e_610_16
  linear_combination hr

theorem publicBatchWrapper86_f8464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 71) = a (.wire 36 59) * a (.virt 6910) := by
  have c38517 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38518 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38519 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_17
  simp only [← c38517, ← c38518, ← c38519] at e_610_17
  have hr := e_610_17
  linear_combination hr

theorem publicBatchWrapper86_f8465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 75) = a (.wire 36 59) * a (.virt 6911) := by
  have c38520 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38521 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38522 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_18
  simp only [← c38520, ← c38521, ← c38522] at e_610_18
  have hr := e_610_18
  linear_combination hr

theorem publicBatchWrapper86_f8466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 610 79) = a (.wire 36 59) * a (.virt 6912) := by
  have c38523 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38524 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38525 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_610_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row610 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_610_19
  simp only [← c38523, ← c38524, ← c38525] at e_610_19
  have hr := e_610_19
  linear_combination hr

theorem publicBatchWrapper86_f8467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 3) = a (.wire 36 59) * a (.virt 6913) := by
  have c38526 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38527 := (publicBatchWrapper86_copies1203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38528 := (publicBatchWrapper86_copies1204 a h).1
  have e_611_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_0
  simp only [← c38526, ← c38527, ← c38528] at e_611_0
  have hr := e_611_0
  linear_combination hr

theorem publicBatchWrapper86_f8468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 7) = a (.wire 36 59) * a (.virt 6914) := by
  have c38529 := (publicBatchWrapper86_copies1204 a h).2.1
  have c38530 := (publicBatchWrapper86_copies1204 a h).2.2.1
  have c38531 := (publicBatchWrapper86_copies1204 a h).2.2.2.1
  have e_611_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_1
  simp only [← c38529, ← c38530, ← c38531] at e_611_1
  have hr := e_611_1
  linear_combination hr

theorem publicBatchWrapper86_f8469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 11) = a (.wire 36 59) * a (.virt 6915) := by
  have c38532 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.1
  have c38533 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.1
  have c38534 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.1
  have e_611_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_2
  simp only [← c38532, ← c38533, ← c38534] at e_611_2
  have hr := e_611_2
  linear_combination hr

theorem publicBatchWrapper86_f8470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 15) = a (.wire 36 59) * a (.virt 6916) := by
  have c38535 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.1
  have c38536 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.1
  have c38537 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.1
  have e_611_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_3
  simp only [← c38535, ← c38536, ← c38537] at e_611_3
  have hr := e_611_3
  linear_combination hr

theorem publicBatchWrapper86_f8471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 19) = a (.wire 36 59) * a (.virt 6917) := by
  have c38538 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38539 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38540 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_4
  simp only [← c38538, ← c38539, ← c38540] at e_611_4
  have hr := e_611_4
  linear_combination hr

theorem publicBatchWrapper86_f8472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 23) = a (.wire 36 59) * a (.virt 6918) := by
  have c38541 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38542 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38543 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_5
  simp only [← c38541, ← c38542, ← c38543] at e_611_5
  have hr := e_611_5
  linear_combination hr

theorem publicBatchWrapper86_f8473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 27) = a (.wire 36 59) * a (.virt 6919) := by
  have c38544 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38545 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38546 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_6
  simp only [← c38544, ← c38545, ← c38546] at e_611_6
  have hr := e_611_6
  linear_combination hr

theorem publicBatchWrapper86_f8474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 31) = a (.wire 36 59) * a (.virt 6920) := by
  have c38547 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38548 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38549 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_7
  simp only [← c38547, ← c38548, ← c38549] at e_611_7
  have hr := e_611_7
  linear_combination hr

theorem publicBatchWrapper86_f8475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 35) = a (.wire 36 59) * a (.virt 6921) := by
  have c38550 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38551 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38552 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_8
  simp only [← c38550, ← c38551, ← c38552] at e_611_8
  have hr := e_611_8
  linear_combination hr

theorem publicBatchWrapper86_f8476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 39) = a (.wire 36 59) * a (.virt 6922) := by
  have c38553 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38554 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38555 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_9
  simp only [← c38553, ← c38554, ← c38555] at e_611_9
  have hr := e_611_9
  linear_combination hr

theorem publicBatchWrapper86_f8477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 43) = a (.wire 36 59) * a (.virt 6923) := by
  have c38556 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38557 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38558 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_10
  simp only [← c38556, ← c38557, ← c38558] at e_611_10
  have hr := e_611_10
  linear_combination hr

theorem publicBatchWrapper86_f8478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 47) = a (.wire 36 59) * a (.virt 6924) := by
  have c38559 := (publicBatchWrapper86_copies1204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38560 := (publicBatchWrapper86_copies1205 a h).1
  have c38561 := (publicBatchWrapper86_copies1205 a h).2.1
  have e_611_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_11
  simp only [← c38559, ← c38560, ← c38561] at e_611_11
  have hr := e_611_11
  linear_combination hr

theorem publicBatchWrapper86_f8479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 51) = a (.wire 36 59) * a (.virt 6925) := by
  have c38562 := (publicBatchWrapper86_copies1205 a h).2.2.1
  have c38563 := (publicBatchWrapper86_copies1205 a h).2.2.2.1
  have c38564 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.1
  have e_611_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_12
  simp only [← c38562, ← c38563, ← c38564] at e_611_12
  have hr := e_611_12
  linear_combination hr

theorem publicBatchWrapper86_f8480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 55) = a (.wire 36 59) * a (.virt 6926) := by
  have c38565 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.1
  have c38566 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.1
  have c38567 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.1
  have e_611_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_13
  simp only [← c38565, ← c38566, ← c38567] at e_611_13
  have hr := e_611_13
  linear_combination hr

theorem publicBatchWrapper86_f8481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 59) = a (.wire 36 59) * a (.virt 6927) := by
  have c38568 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.1
  have c38569 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.1
  have c38570 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_611_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_14
  simp only [← c38568, ← c38569, ← c38570] at e_611_14
  have hr := e_611_14
  linear_combination hr

theorem publicBatchWrapper86_f8482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 63) = a (.wire 36 59) * a (.virt 6928) := by
  have c38571 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38572 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38573 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_15
  simp only [← c38571, ← c38572, ← c38573] at e_611_15
  have hr := e_611_15
  linear_combination hr

theorem publicBatchWrapper86_f8483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 67) = a (.wire 36 59) * a (.virt 6929) := by
  have c38574 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38575 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38576 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_16
  simp only [← c38574, ← c38575, ← c38576] at e_611_16
  have hr := e_611_16
  linear_combination hr

theorem publicBatchWrapper86_f8484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 71) = a (.wire 36 59) * a (.virt 6930) := by
  have c38577 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38578 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38579 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_17
  simp only [← c38577, ← c38578, ← c38579] at e_611_17
  have hr := e_611_17
  linear_combination hr

theorem publicBatchWrapper86_f8485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 75) = a (.wire 36 59) * a (.virt 6931) := by
  have c38580 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38581 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38582 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_18
  simp only [← c38580, ← c38581, ← c38582] at e_611_18
  have hr := e_611_18
  linear_combination hr

theorem publicBatchWrapper86_f8486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 611 79) = a (.wire 36 59) * a (.virt 6932) := by
  have c38583 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38584 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38585 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_611_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row611 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_611_19
  simp only [← c38583, ← c38584, ← c38585] at e_611_19
  have hr := e_611_19
  linear_combination hr

theorem publicBatchWrapper86_f8487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 3) = a (.wire 36 59) * a (.virt 6933) := by
  have c38586 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38587 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38588 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_0
  simp only [← c38586, ← c38587, ← c38588] at e_612_0
  have hr := e_612_0
  linear_combination hr

theorem publicBatchWrapper86_f8488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 7) = a (.wire 36 59) * a (.virt 6934) := by
  have c38589 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38590 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38591 := (publicBatchWrapper86_copies1205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_612_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_1
  simp only [← c38589, ← c38590, ← c38591] at e_612_1
  have hr := e_612_1
  linear_combination hr

theorem publicBatchWrapper86_f8489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 11) = a (.wire 36 59) * a (.virt 6935) := by
  have c38592 := (publicBatchWrapper86_copies1206 a h).1
  have c38593 := (publicBatchWrapper86_copies1206 a h).2.1
  have c38594 := (publicBatchWrapper86_copies1206 a h).2.2.1
  have e_612_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_2
  simp only [← c38592, ← c38593, ← c38594] at e_612_2
  have hr := e_612_2
  linear_combination hr

theorem publicBatchWrapper86_f8490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 15) = a (.wire 36 59) * a (.virt 6936) := by
  have c38595 := (publicBatchWrapper86_copies1206 a h).2.2.2.1
  have c38596 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.1
  have c38597 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.1
  have e_612_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_3
  simp only [← c38595, ← c38596, ← c38597] at e_612_3
  have hr := e_612_3
  linear_combination hr

theorem publicBatchWrapper86_f8491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 19) = a (.wire 36 59) * a (.virt 6937) := by
  have c38598 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.1
  have c38599 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.1
  have c38600 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.1
  have e_612_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_4
  simp only [← c38598, ← c38599, ← c38600] at e_612_4
  have hr := e_612_4
  linear_combination hr

theorem publicBatchWrapper86_f8492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 23) = a (.wire 36 59) * a (.virt 6938) := by
  have c38601 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.1
  have c38602 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38603 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_5
  simp only [← c38601, ← c38602, ← c38603] at e_612_5
  have hr := e_612_5
  linear_combination hr

theorem publicBatchWrapper86_f8493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 27) = a (.wire 36 59) * a (.virt 6939) := by
  have c38604 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38605 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38606 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_6
  simp only [← c38604, ← c38605, ← c38606] at e_612_6
  have hr := e_612_6
  linear_combination hr

theorem publicBatchWrapper86_f8494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 31) = a (.wire 36 59) * a (.virt 6940) := by
  have c38607 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38608 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38609 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_7
  simp only [← c38607, ← c38608, ← c38609] at e_612_7
  have hr := e_612_7
  linear_combination hr

theorem publicBatchWrapper86_f8495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 35) = a (.wire 36 59) * a (.virt 6941) := by
  have c38610 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38611 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38612 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_8
  simp only [← c38610, ← c38611, ← c38612] at e_612_8
  have hr := e_612_8
  linear_combination hr

theorem publicBatchWrapper86_f8496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 39) = a (.wire 36 59) * a (.virt 6942) := by
  have c38613 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38614 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38615 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_9
  simp only [← c38613, ← c38614, ← c38615] at e_612_9
  have hr := e_612_9
  linear_combination hr

theorem publicBatchWrapper86_f8497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 43) = a (.wire 36 59) * a (.virt 6943) := by
  have c38616 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38617 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38618 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_10
  simp only [← c38616, ← c38617, ← c38618] at e_612_10
  have hr := e_612_10
  linear_combination hr

theorem publicBatchWrapper86_f8498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 47) = a (.wire 36 59) * a (.virt 6944) := by
  have c38619 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38620 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38621 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_11
  simp only [← c38619, ← c38620, ← c38621] at e_612_11
  have hr := e_612_11
  linear_combination hr

theorem publicBatchWrapper86_f8499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 51) = a (.wire 36 59) * a (.virt 6945) := by
  have c38622 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38623 := (publicBatchWrapper86_copies1206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38624 := (publicBatchWrapper86_copies1207 a h).1
  have e_612_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_12
  simp only [← c38622, ← c38623, ← c38624] at e_612_12
  have hr := e_612_12
  linear_combination hr

theorem publicBatchWrapper86_f8500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 55) = a (.wire 36 59) * a (.virt 6946) := by
  have c38625 := (publicBatchWrapper86_copies1207 a h).2.1
  have c38626 := (publicBatchWrapper86_copies1207 a h).2.2.1
  have c38627 := (publicBatchWrapper86_copies1207 a h).2.2.2.1
  have e_612_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_13
  simp only [← c38625, ← c38626, ← c38627] at e_612_13
  have hr := e_612_13
  linear_combination hr

theorem publicBatchWrapper86_f8501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 59) = a (.wire 36 59) * a (.virt 6947) := by
  have c38628 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.1
  have c38629 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.1
  have c38630 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.1
  have e_612_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_14
  simp only [← c38628, ← c38629, ← c38630] at e_612_14
  have hr := e_612_14
  linear_combination hr

theorem publicBatchWrapper86_f8502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 63) = a (.wire 36 59) * a (.virt 6948) := by
  have c38631 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.1
  have c38632 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.1
  have c38633 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.1
  have e_612_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_15
  simp only [← c38631, ← c38632, ← c38633] at e_612_15
  have hr := e_612_15
  linear_combination hr

theorem publicBatchWrapper86_f8503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 67) = a (.wire 36 59) * a (.virt 6949) := by
  have c38634 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38635 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38636 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_16
  simp only [← c38634, ← c38635, ← c38636] at e_612_16
  have hr := e_612_16
  linear_combination hr

theorem publicBatchWrapper86_f8504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 71) = a (.wire 36 59) * a (.virt 6950) := by
  have c38637 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38638 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38639 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_17
  simp only [← c38637, ← c38638, ← c38639] at e_612_17
  have hr := e_612_17
  linear_combination hr

theorem publicBatchWrapper86_f8505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 75) = a (.wire 36 59) * a (.virt 6951) := by
  have c38640 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38641 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38642 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_18
  simp only [← c38640, ← c38641, ← c38642] at e_612_18
  have hr := e_612_18
  linear_combination hr

theorem publicBatchWrapper86_f8506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 612 79) = a (.wire 36 59) * a (.virt 6952) := by
  have c38643 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38644 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38645 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_612_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row612 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_612_19
  simp only [← c38643, ← c38644, ← c38645] at e_612_19
  have hr := e_612_19
  linear_combination hr

theorem publicBatchWrapper86_f8507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 3) = a (.wire 36 59) * a (.virt 6953) := by
  have c38646 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38647 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38648 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_0
  simp only [← c38646, ← c38647, ← c38648] at e_613_0
  have hr := e_613_0
  linear_combination hr

theorem publicBatchWrapper86_f8508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 7) = a (.wire 36 59) * a (.virt 6954) := by
  have c38649 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38650 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38651 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_1
  simp only [← c38649, ← c38650, ← c38651] at e_613_1
  have hr := e_613_1
  linear_combination hr

theorem publicBatchWrapper86_f8509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 11) = a (.wire 36 59) * a (.virt 6955) := by
  have c38652 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38653 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38654 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_2
  simp only [← c38652, ← c38653, ← c38654] at e_613_2
  have hr := e_613_2
  linear_combination hr

theorem publicBatchWrapper86_f8510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 15) = a (.wire 36 59) * a (.virt 6956) := by
  have c38655 := (publicBatchWrapper86_copies1207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38656 := (publicBatchWrapper86_copies1208 a h).1
  have c38657 := (publicBatchWrapper86_copies1208 a h).2.1
  have e_613_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_3
  simp only [← c38655, ← c38656, ← c38657] at e_613_3
  have hr := e_613_3
  linear_combination hr

theorem publicBatchWrapper86_f8511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 19) = a (.wire 36 59) * a (.virt 6957) := by
  have c38658 := (publicBatchWrapper86_copies1208 a h).2.2.1
  have c38659 := (publicBatchWrapper86_copies1208 a h).2.2.2.1
  have c38660 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.1
  have e_613_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_4
  simp only [← c38658, ← c38659, ← c38660] at e_613_4
  have hr := e_613_4
  linear_combination hr

theorem publicBatchWrapper86_f8512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 23) = a (.wire 36 59) * a (.virt 6958) := by
  have c38661 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.1
  have c38662 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.1
  have c38663 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.1
  have e_613_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_5
  simp only [← c38661, ← c38662, ← c38663] at e_613_5
  have hr := e_613_5
  linear_combination hr

theorem publicBatchWrapper86_f8513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 27) = a (.wire 36 59) * a (.virt 6959) := by
  have c38664 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.1
  have c38665 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.1
  have c38666 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_613_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_6
  simp only [← c38664, ← c38665, ← c38666] at e_613_6
  have hr := e_613_6
  linear_combination hr

theorem publicBatchWrapper86_f8514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 31) = a (.wire 36 59) * a (.virt 6960) := by
  have c38667 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38668 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38669 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_7
  simp only [← c38667, ← c38668, ← c38669] at e_613_7
  have hr := e_613_7
  linear_combination hr

theorem publicBatchWrapper86_f8515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 35) = a (.wire 36 59) * a (.virt 6961) := by
  have c38670 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38671 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38672 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_8
  simp only [← c38670, ← c38671, ← c38672] at e_613_8
  have hr := e_613_8
  linear_combination hr

theorem publicBatchWrapper86_f8516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 39) = a (.wire 36 59) * a (.virt 6962) := by
  have c38673 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38674 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38675 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_9
  simp only [← c38673, ← c38674, ← c38675] at e_613_9
  have hr := e_613_9
  linear_combination hr

theorem publicBatchWrapper86_f8517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 43) = a (.wire 36 59) * a (.virt 6963) := by
  have c38676 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38677 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38678 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_10
  simp only [← c38676, ← c38677, ← c38678] at e_613_10
  have hr := e_613_10
  linear_combination hr

theorem publicBatchWrapper86_f8518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 47) = a (.wire 36 59) * a (.virt 6964) := by
  have c38679 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38680 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38681 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_11
  simp only [← c38679, ← c38680, ← c38681] at e_613_11
  have hr := e_613_11
  linear_combination hr

theorem publicBatchWrapper86_f8519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 51) = a (.wire 36 59) * a (.virt 6965) := by
  have c38682 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38683 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38684 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_12
  simp only [← c38682, ← c38683, ← c38684] at e_613_12
  have hr := e_613_12
  linear_combination hr

theorem publicBatchWrapper86_f8520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 55) = a (.wire 36 59) * a (.virt 6966) := by
  have c38685 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38686 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38687 := (publicBatchWrapper86_copies1208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_613_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_13
  simp only [← c38685, ← c38686, ← c38687] at e_613_13
  have hr := e_613_13
  linear_combination hr

theorem publicBatchWrapper86_f8521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 59) = a (.wire 36 59) * a (.virt 6967) := by
  have c38688 := (publicBatchWrapper86_copies1209 a h).1
  have c38689 := (publicBatchWrapper86_copies1209 a h).2.1
  have c38690 := (publicBatchWrapper86_copies1209 a h).2.2.1
  have e_613_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_14
  simp only [← c38688, ← c38689, ← c38690] at e_613_14
  have hr := e_613_14
  linear_combination hr

theorem publicBatchWrapper86_f8522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 63) = a (.wire 36 59) * a (.virt 6968) := by
  have c38691 := (publicBatchWrapper86_copies1209 a h).2.2.2.1
  have c38692 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.1
  have c38693 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.1
  have e_613_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_15
  simp only [← c38691, ← c38692, ← c38693] at e_613_15
  have hr := e_613_15
  linear_combination hr

theorem publicBatchWrapper86_f8523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 67) = a (.wire 36 59) * a (.virt 6969) := by
  have c38694 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.1
  have c38695 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.1
  have c38696 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.1
  have e_613_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_16
  simp only [← c38694, ← c38695, ← c38696] at e_613_16
  have hr := e_613_16
  linear_combination hr

theorem publicBatchWrapper86_f8524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 71) = a (.wire 38 15) * a (.virt 7010) := by
  have c38697 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.1
  have c38698 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38699 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_17
  simp only [← c38697, ← c38698, ← c38699] at e_613_17
  have hr := e_613_17
  linear_combination hr

theorem publicBatchWrapper86_f8525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 75) = a (.wire 38 15) * a (.virt 7011) := by
  have c38700 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38701 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38702 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_18
  simp only [← c38700, ← c38701, ← c38702] at e_613_18
  have hr := e_613_18
  linear_combination hr

theorem publicBatchWrapper86_f8526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 613 79) = a (.wire 38 15) * a (.virt 7012) := by
  have c38703 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38704 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38705 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_613_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row613 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_613_19
  simp only [← c38703, ← c38704, ← c38705] at e_613_19
  have hr := e_613_19
  linear_combination hr

theorem publicBatchWrapper86_f8527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 3) = a (.wire 38 15) * a (.virt 7013) := by
  have c38706 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38707 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38708 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_0
  simp only [← c38706, ← c38707, ← c38708] at e_614_0
  have hr := e_614_0
  linear_combination hr

theorem publicBatchWrapper86_f8528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 7) = a (.wire 38 15) * a (.virt 7014) := by
  have c38709 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38710 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38711 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_1
  simp only [← c38709, ← c38710, ← c38711] at e_614_1
  have hr := e_614_1
  linear_combination hr

theorem publicBatchWrapper86_f8529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 11) = a (.wire 38 15) * a (.virt 7015) := by
  have c38712 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38713 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38714 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_2
  simp only [← c38712, ← c38713, ← c38714] at e_614_2
  have hr := e_614_2
  linear_combination hr

theorem publicBatchWrapper86_f8530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 15) = a (.wire 38 15) * a (.virt 7016) := by
  have c38715 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38716 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38717 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_3
  simp only [← c38715, ← c38716, ← c38717] at e_614_3
  have hr := e_614_3
  linear_combination hr

theorem publicBatchWrapper86_f8531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 19) = a (.wire 38 15) * a (.virt 7017) := by
  have c38718 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38719 := (publicBatchWrapper86_copies1209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38720 := (publicBatchWrapper86_copies1210 a h).1
  have e_614_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_4
  simp only [← c38718, ← c38719, ← c38720] at e_614_4
  have hr := e_614_4
  linear_combination hr

theorem publicBatchWrapper86_f8532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 23) = a (.wire 38 15) * a (.virt 7018) := by
  have c38721 := (publicBatchWrapper86_copies1210 a h).2.1
  have c38722 := (publicBatchWrapper86_copies1210 a h).2.2.1
  have c38723 := (publicBatchWrapper86_copies1210 a h).2.2.2.1
  have e_614_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_5
  simp only [← c38721, ← c38722, ← c38723] at e_614_5
  have hr := e_614_5
  linear_combination hr

theorem publicBatchWrapper86_f8533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 27) = a (.wire 38 15) * a (.virt 7019) := by
  have c38724 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.1
  have c38725 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.1
  have c38726 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.1
  have e_614_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_6
  simp only [← c38724, ← c38725, ← c38726] at e_614_6
  have hr := e_614_6
  linear_combination hr

theorem publicBatchWrapper86_f8534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 31) = a (.wire 38 15) * a (.virt 7020) := by
  have c38727 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.1
  have c38728 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.1
  have c38729 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.1
  have e_614_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_7
  simp only [← c38727, ← c38728, ← c38729] at e_614_7
  have hr := e_614_7
  linear_combination hr

theorem publicBatchWrapper86_f8535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 35) = a (.wire 38 15) * a (.virt 7021) := by
  have c38730 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38731 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38732 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_8
  simp only [← c38730, ← c38731, ← c38732] at e_614_8
  have hr := e_614_8
  linear_combination hr

theorem publicBatchWrapper86_f8536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 39) = a (.wire 38 15) * a (.virt 7022) := by
  have c38733 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38734 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38735 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_9
  simp only [← c38733, ← c38734, ← c38735] at e_614_9
  have hr := e_614_9
  linear_combination hr

theorem publicBatchWrapper86_f8537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 43) = a (.wire 38 15) * a (.virt 7023) := by
  have c38736 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38737 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38738 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_10
  simp only [← c38736, ← c38737, ← c38738] at e_614_10
  have hr := e_614_10
  linear_combination hr

theorem publicBatchWrapper86_f8538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 47) = a (.wire 38 15) * a (.virt 7024) := by
  have c38739 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38740 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38741 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_11
  simp only [← c38739, ← c38740, ← c38741] at e_614_11
  have hr := e_614_11
  linear_combination hr

theorem publicBatchWrapper86_f8539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 51) = a (.wire 38 15) * a (.virt 7025) := by
  have c38742 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38743 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38744 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_12
  simp only [← c38742, ← c38743, ← c38744] at e_614_12
  have hr := e_614_12
  linear_combination hr

theorem publicBatchWrapper86_f8540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 55) = a (.wire 38 15) * a (.virt 7026) := by
  have c38745 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38746 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38747 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_13
  simp only [← c38745, ← c38746, ← c38747] at e_614_13
  have hr := e_614_13
  linear_combination hr

theorem publicBatchWrapper86_f8541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 59) = a (.wire 38 15) * a (.virt 7027) := by
  have c38748 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38749 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38750 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_14
  simp only [← c38748, ← c38749, ← c38750] at e_614_14
  have hr := e_614_14
  linear_combination hr

theorem publicBatchWrapper86_f8542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 63) = a (.wire 38 15) * a (.virt 7028) := by
  have c38751 := (publicBatchWrapper86_copies1210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38752 := (publicBatchWrapper86_copies1211 a h).1
  have c38753 := (publicBatchWrapper86_copies1211 a h).2.1
  have e_614_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_15
  simp only [← c38751, ← c38752, ← c38753] at e_614_15
  have hr := e_614_15
  linear_combination hr

theorem publicBatchWrapper86_f8543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 67) = a (.wire 38 15) * a (.virt 7029) := by
  have c38754 := (publicBatchWrapper86_copies1211 a h).2.2.1
  have c38755 := (publicBatchWrapper86_copies1211 a h).2.2.2.1
  have c38756 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.1
  have e_614_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_16
  simp only [← c38754, ← c38755, ← c38756] at e_614_16
  have hr := e_614_16
  linear_combination hr

theorem publicBatchWrapper86_f8544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 71) = a (.wire 38 15) * a (.virt 7030) := by
  have c38757 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.1
  have c38758 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.1
  have c38759 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.1
  have e_614_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_17
  simp only [← c38757, ← c38758, ← c38759] at e_614_17
  have hr := e_614_17
  linear_combination hr

theorem publicBatchWrapper86_f8545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 75) = a (.wire 38 15) * a (.virt 7031) := by
  have c38760 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.1
  have c38761 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.1
  have c38762 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_614_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_18
  simp only [← c38760, ← c38761, ← c38762] at e_614_18
  have hr := e_614_18
  linear_combination hr

theorem publicBatchWrapper86_f8546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 614 79) = a (.wire 38 15) * a (.virt 7032) := by
  have c38763 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38764 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38765 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_614_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row614 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_614_19
  simp only [← c38763, ← c38764, ← c38765] at e_614_19
  have hr := e_614_19
  linear_combination hr

theorem publicBatchWrapper86_f8547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 3) = a (.wire 38 15) * a (.virt 7033) := by
  have c38766 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38767 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38768 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_0
  simp only [← c38766, ← c38767, ← c38768] at e_615_0
  have hr := e_615_0
  linear_combination hr

theorem publicBatchWrapper86_f8548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 7) = a (.wire 38 15) * a (.virt 7034) := by
  have c38769 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38770 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38771 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_1
  simp only [← c38769, ← c38770, ← c38771] at e_615_1
  have hr := e_615_1
  linear_combination hr

theorem publicBatchWrapper86_f8549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 11) = a (.wire 38 15) * a (.virt 7035) := by
  have c38772 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38773 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38774 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_2
  simp only [← c38772, ← c38773, ← c38774] at e_615_2
  have hr := e_615_2
  linear_combination hr

theorem publicBatchWrapper86_f8550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 15) = a (.wire 38 15) * a (.virt 7036) := by
  have c38775 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38776 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38777 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_3
  simp only [← c38775, ← c38776, ← c38777] at e_615_3
  have hr := e_615_3
  linear_combination hr

theorem publicBatchWrapper86_f8551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 19) = a (.wire 38 15) * a (.virt 7037) := by
  have c38778 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38779 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38780 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_4
  simp only [← c38778, ← c38779, ← c38780] at e_615_4
  have hr := e_615_4
  linear_combination hr

theorem publicBatchWrapper86_f8552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 23) = a (.wire 38 15) * a (.virt 7038) := by
  have c38781 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38782 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38783 := (publicBatchWrapper86_copies1211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_615_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_5
  simp only [← c38781, ← c38782, ← c38783] at e_615_5
  have hr := e_615_5
  linear_combination hr

theorem publicBatchWrapper86_f8553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 27) = a (.wire 38 15) * a (.virt 7039) := by
  have c38784 := (publicBatchWrapper86_copies1212 a h).1
  have c38785 := (publicBatchWrapper86_copies1212 a h).2.1
  have c38786 := (publicBatchWrapper86_copies1212 a h).2.2.1
  have e_615_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_6
  simp only [← c38784, ← c38785, ← c38786] at e_615_6
  have hr := e_615_6
  linear_combination hr

theorem publicBatchWrapper86_f8554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 31) = a (.wire 38 15) * a (.virt 7040) := by
  have c38787 := (publicBatchWrapper86_copies1212 a h).2.2.2.1
  have c38788 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.1
  have c38789 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.1
  have e_615_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_7
  simp only [← c38787, ← c38788, ← c38789] at e_615_7
  have hr := e_615_7
  linear_combination hr

theorem publicBatchWrapper86_f8555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 35) = a (.wire 38 15) * a (.virt 7041) := by
  have c38790 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.1
  have c38791 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.1
  have c38792 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.1
  have e_615_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_8
  simp only [← c38790, ← c38791, ← c38792] at e_615_8
  have hr := e_615_8
  linear_combination hr

theorem publicBatchWrapper86_f8556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 39) = a (.wire 38 15) * a (.virt 7042) := by
  have c38793 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.1
  have c38794 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38795 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_9
  simp only [← c38793, ← c38794, ← c38795] at e_615_9
  have hr := e_615_9
  linear_combination hr

theorem publicBatchWrapper86_f8557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 43) = a (.wire 38 15) * a (.virt 7043) := by
  have c38796 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38797 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38798 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_10
  simp only [← c38796, ← c38797, ← c38798] at e_615_10
  have hr := e_615_10
  linear_combination hr

theorem publicBatchWrapper86_f8558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 47) = a (.wire 38 15) * a (.virt 7044) := by
  have c38799 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38800 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38801 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_11
  simp only [← c38799, ← c38800, ← c38801] at e_615_11
  have hr := e_615_11
  linear_combination hr

theorem publicBatchWrapper86_f8559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 51) = a (.wire 38 15) * a (.virt 7045) := by
  have c38802 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38803 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38804 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_12
  simp only [← c38802, ← c38803, ← c38804] at e_615_12
  have hr := e_615_12
  linear_combination hr

theorem publicBatchWrapper86_f8560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 55) = a (.wire 38 15) * a (.virt 7046) := by
  have c38805 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38806 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38807 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_13
  simp only [← c38805, ← c38806, ← c38807] at e_615_13
  have hr := e_615_13
  linear_combination hr

theorem publicBatchWrapper86_f8561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 59) = a (.wire 38 15) * a (.virt 7047) := by
  have c38808 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38809 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38810 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_14
  simp only [← c38808, ← c38809, ← c38810] at e_615_14
  have hr := e_615_14
  linear_combination hr

theorem publicBatchWrapper86_f8562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 63) = a (.wire 38 15) * a (.virt 7048) := by
  have c38811 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38812 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38813 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_615_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_15
  simp only [← c38811, ← c38812, ← c38813] at e_615_15
  have hr := e_615_15
  linear_combination hr

theorem publicBatchWrapper86_f8563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 67) = a (.wire 38 15) * a (.virt 7049) := by
  have c38814 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38815 := (publicBatchWrapper86_copies1212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38816 := (publicBatchWrapper86_copies1213 a h).1
  have e_615_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_16
  simp only [← c38814, ← c38815, ← c38816] at e_615_16
  have hr := e_615_16
  linear_combination hr

theorem publicBatchWrapper86_f8564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 71) = a (.wire 38 15) * a (.virt 7050) := by
  have c38817 := (publicBatchWrapper86_copies1213 a h).2.1
  have c38818 := (publicBatchWrapper86_copies1213 a h).2.2.1
  have c38819 := (publicBatchWrapper86_copies1213 a h).2.2.2.1
  have e_615_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_17
  simp only [← c38817, ← c38818, ← c38819] at e_615_17
  have hr := e_615_17
  linear_combination hr

theorem publicBatchWrapper86_f8565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 75) = a (.wire 38 15) * a (.virt 7051) := by
  have c38820 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.1
  have c38821 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.1
  have c38822 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.1
  have e_615_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_18
  simp only [← c38820, ← c38821, ← c38822] at e_615_18
  have hr := e_615_18
  linear_combination hr

theorem publicBatchWrapper86_f8566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 615 79) = a (.wire 38 15) * a (.virt 7052) := by
  have c38823 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.1
  have c38824 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.1
  have c38825 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.1
  have e_615_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row615 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_615_19
  simp only [← c38823, ← c38824, ← c38825] at e_615_19
  have hr := e_615_19
  linear_combination hr

theorem publicBatchWrapper86_f8567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 3) = a (.wire 38 15) * a (.virt 7053) := by
  have c38826 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38827 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38828 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_0
  simp only [← c38826, ← c38827, ← c38828] at e_616_0
  have hr := e_616_0
  linear_combination hr

theorem publicBatchWrapper86_f8568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 7) = a (.wire 38 15) * a (.virt 7054) := by
  have c38829 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38830 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38831 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_1
  simp only [← c38829, ← c38830, ← c38831] at e_616_1
  have hr := e_616_1
  linear_combination hr

theorem publicBatchWrapper86_f8569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 11) = a (.wire 38 15) * a (.virt 7055) := by
  have c38832 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38833 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38834 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_2
  simp only [← c38832, ← c38833, ← c38834] at e_616_2
  have hr := e_616_2
  linear_combination hr

theorem publicBatchWrapper86_f8570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 15) = a (.wire 38 15) * a (.virt 7056) := by
  have c38835 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38836 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38837 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_3
  simp only [← c38835, ← c38836, ← c38837] at e_616_3
  have hr := e_616_3
  linear_combination hr

theorem publicBatchWrapper86_f8571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 19) = a (.wire 38 15) * a (.virt 7057) := by
  have c38838 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38839 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38840 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_4
  simp only [← c38838, ← c38839, ← c38840] at e_616_4
  have hr := e_616_4
  linear_combination hr

theorem publicBatchWrapper86_f8572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 23) = a (.wire 38 15) * a (.virt 7058) := by
  have c38841 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38842 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38843 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_5
  simp only [← c38841, ← c38842, ← c38843] at e_616_5
  have hr := e_616_5
  linear_combination hr

theorem publicBatchWrapper86_f8573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 27) = a (.wire 38 15) * a (.virt 7059) := by
  have c38844 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38845 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38846 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_6
  simp only [← c38844, ← c38845, ← c38846] at e_616_6
  have hr := e_616_6
  linear_combination hr

theorem publicBatchWrapper86_f8574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 31) = a (.wire 38 15) * a (.virt 7060) := by
  have c38847 := (publicBatchWrapper86_copies1213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38848 := (publicBatchWrapper86_copies1214 a h).1
  have c38849 := (publicBatchWrapper86_copies1214 a h).2.1
  have e_616_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_7
  simp only [← c38847, ← c38848, ← c38849] at e_616_7
  have hr := e_616_7
  linear_combination hr

theorem publicBatchWrapper86_f8575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 35) = a (.wire 38 15) * a (.virt 7061) := by
  have c38850 := (publicBatchWrapper86_copies1214 a h).2.2.1
  have c38851 := (publicBatchWrapper86_copies1214 a h).2.2.2.1
  have c38852 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.1
  have e_616_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_8
  simp only [← c38850, ← c38851, ← c38852] at e_616_8
  have hr := e_616_8
  linear_combination hr

theorem publicBatchWrapper86_f8576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 39) = a (.wire 38 15) * a (.virt 7062) := by
  have c38853 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.1
  have c38854 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.1
  have c38855 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.1
  have e_616_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_9
  simp only [← c38853, ← c38854, ← c38855] at e_616_9
  have hr := e_616_9
  linear_combination hr

theorem publicBatchWrapper86_f8577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 43) = a (.wire 38 15) * a (.virt 7063) := by
  have c38856 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.1
  have c38857 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.1
  have c38858 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_616_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_10
  simp only [← c38856, ← c38857, ← c38858] at e_616_10
  have hr := e_616_10
  linear_combination hr

theorem publicBatchWrapper86_f8578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 47) = a (.wire 38 15) * a (.virt 7064) := by
  have c38859 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38860 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38861 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_11
  simp only [← c38859, ← c38860, ← c38861] at e_616_11
  have hr := e_616_11
  linear_combination hr

theorem publicBatchWrapper86_f8579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 51) = a (.wire 38 15) * a (.virt 7065) := by
  have c38862 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38863 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38864 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_12
  simp only [← c38862, ← c38863, ← c38864] at e_616_12
  have hr := e_616_12
  linear_combination hr

theorem publicBatchWrapper86_f8580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 55) = a (.wire 38 15) * a (.virt 7066) := by
  have c38865 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38866 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38867 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_13
  simp only [← c38865, ← c38866, ← c38867] at e_616_13
  have hr := e_616_13
  linear_combination hr

theorem publicBatchWrapper86_f8581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 59) = a (.wire 38 15) * a (.virt 7067) := by
  have c38868 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38869 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38870 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_14
  simp only [← c38868, ← c38869, ← c38870] at e_616_14
  have hr := e_616_14
  linear_combination hr

theorem publicBatchWrapper86_f8582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 63) = a (.wire 38 15) * a (.virt 7068) := by
  have c38871 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38872 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38873 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_15
  simp only [← c38871, ← c38872, ← c38873] at e_616_15
  have hr := e_616_15
  linear_combination hr

theorem publicBatchWrapper86_f8583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 67) = a (.wire 38 15) * a (.virt 7069) := by
  have c38874 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38875 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38876 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_616_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_16
  simp only [← c38874, ← c38875, ← c38876] at e_616_16
  have hr := e_616_16
  linear_combination hr

theorem publicBatchWrapper86_f8584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 71) = a (.wire 38 15) * a (.virt 7070) := by
  have c38877 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38878 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38879 := (publicBatchWrapper86_copies1214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_616_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_17
  simp only [← c38877, ← c38878, ← c38879] at e_616_17
  have hr := e_616_17
  linear_combination hr

theorem publicBatchWrapper86_f8585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 75) = a (.wire 38 15) * a (.virt 7071) := by
  have c38880 := (publicBatchWrapper86_copies1215 a h).1
  have c38881 := (publicBatchWrapper86_copies1215 a h).2.1
  have c38882 := (publicBatchWrapper86_copies1215 a h).2.2.1
  have e_616_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_18
  simp only [← c38880, ← c38881, ← c38882] at e_616_18
  have hr := e_616_18
  linear_combination hr

theorem publicBatchWrapper86_f8586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 616 79) = a (.wire 38 15) * a (.virt 7072) := by
  have c38883 := (publicBatchWrapper86_copies1215 a h).2.2.2.1
  have c38884 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.1
  have c38885 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.1
  have e_616_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row616 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_616_19
  simp only [← c38883, ← c38884, ← c38885] at e_616_19
  have hr := e_616_19
  linear_combination hr

theorem publicBatchWrapper86_f8587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 3) = a (.wire 38 15) * a (.virt 7073) := by
  have c38886 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.1
  have c38887 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.1
  have c38888 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.1
  have e_617_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_0
  simp only [← c38886, ← c38887, ← c38888] at e_617_0
  have hr := e_617_0
  linear_combination hr

theorem publicBatchWrapper86_f8588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 7) = a (.wire 38 15) * a (.virt 7074) := by
  have c38889 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.1
  have c38890 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38891 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_1
  simp only [← c38889, ← c38890, ← c38891] at e_617_1
  have hr := e_617_1
  linear_combination hr

theorem publicBatchWrapper86_f8589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 11) = a (.wire 38 15) * a (.virt 7075) := by
  have c38892 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38893 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38894 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_2
  simp only [← c38892, ← c38893, ← c38894] at e_617_2
  have hr := e_617_2
  linear_combination hr

theorem publicBatchWrapper86_f8590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 15) = a (.wire 38 15) * a (.virt 7076) := by
  have c38895 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38896 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38897 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_3
  simp only [← c38895, ← c38896, ← c38897] at e_617_3
  have hr := e_617_3
  linear_combination hr

theorem publicBatchWrapper86_f8591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 19) = a (.wire 38 15) * a (.virt 7077) := by
  have c38898 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38899 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38900 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_4
  simp only [← c38898, ← c38899, ← c38900] at e_617_4
  have hr := e_617_4
  linear_combination hr

theorem publicBatchWrapper86_f8592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 23) = a (.wire 38 15) * a (.virt 7078) := by
  have c38901 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38902 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38903 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_5
  simp only [← c38901, ← c38902, ← c38903] at e_617_5
  have hr := e_617_5
  linear_combination hr

theorem publicBatchWrapper86_f8593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 27) = a (.wire 38 15) * a (.virt 7079) := by
  have c38904 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38905 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38906 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_6
  simp only [← c38904, ← c38905, ← c38906] at e_617_6
  have hr := e_617_6
  linear_combination hr

theorem publicBatchWrapper86_f8594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 31) = a (.wire 38 15) * a (.virt 7080) := by
  have c38907 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38908 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38909 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_7
  simp only [← c38907, ← c38908, ← c38909] at e_617_7
  have hr := e_617_7
  linear_combination hr

theorem publicBatchWrapper86_f8595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 35) = a (.wire 38 15) * a (.virt 7081) := by
  have c38910 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38911 := (publicBatchWrapper86_copies1215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38912 := (publicBatchWrapper86_copies1216 a h).1
  have e_617_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_8
  simp only [← c38910, ← c38911, ← c38912] at e_617_8
  have hr := e_617_8
  linear_combination hr

theorem publicBatchWrapper86_f8596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 39) = a (.wire 38 15) * a (.virt 7082) := by
  have c38913 := (publicBatchWrapper86_copies1216 a h).2.1
  have c38914 := (publicBatchWrapper86_copies1216 a h).2.2.1
  have c38915 := (publicBatchWrapper86_copies1216 a h).2.2.2.1
  have e_617_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_9
  simp only [← c38913, ← c38914, ← c38915] at e_617_9
  have hr := e_617_9
  linear_combination hr

theorem publicBatchWrapper86_f8597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 43) = a (.wire 38 15) * a (.virt 7083) := by
  have c38916 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.1
  have c38917 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.1
  have c38918 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.1
  have e_617_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_10
  simp only [← c38916, ← c38917, ← c38918] at e_617_10
  have hr := e_617_10
  linear_combination hr

theorem publicBatchWrapper86_f8598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 47) = a (.wire 38 15) * a (.virt 7084) := by
  have c38919 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.1
  have c38920 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.1
  have c38921 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.1
  have e_617_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_11
  simp only [← c38919, ← c38920, ← c38921] at e_617_11
  have hr := e_617_11
  linear_combination hr

theorem publicBatchWrapper86_f8599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 51) = a (.wire 38 15) * a (.virt 7085) := by
  have c38922 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38923 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38924 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_12
  simp only [← c38922, ← c38923, ← c38924] at e_617_12
  have hr := e_617_12
  linear_combination hr

theorem publicBatchWrapper86_f8600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 55) = a (.wire 38 15) * a (.virt 7086) := by
  have c38925 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38926 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38927 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_13
  simp only [← c38925, ← c38926, ← c38927] at e_617_13
  have hr := e_617_13
  linear_combination hr

theorem publicBatchWrapper86_f8601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 59) = a (.wire 38 15) * a (.virt 7087) := by
  have c38928 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38929 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38930 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_14
  simp only [← c38928, ← c38929, ← c38930] at e_617_14
  have hr := e_617_14
  linear_combination hr

theorem publicBatchWrapper86_f8602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 63) = a (.wire 38 15) * a (.virt 7088) := by
  have c38931 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38932 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38933 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_15
  simp only [← c38931, ← c38932, ← c38933] at e_617_15
  have hr := e_617_15
  linear_combination hr

theorem publicBatchWrapper86_f8603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 67) = a (.wire 38 15) * a (.virt 7089) := by
  have c38934 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38935 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38936 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_16
  simp only [← c38934, ← c38935, ← c38936] at e_617_16
  have hr := e_617_16
  linear_combination hr

theorem publicBatchWrapper86_f8604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 71) = a (.wire 38 15) * a (.virt 7090) := by
  have c38937 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38938 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38939 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_17
  simp only [← c38937, ← c38938, ← c38939] at e_617_17
  have hr := e_617_17
  linear_combination hr

theorem publicBatchWrapper86_f8605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 75) = a (.wire 38 15) * a (.virt 7091) := by
  have c38940 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38941 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38942 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_617_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_18
  simp only [← c38940, ← c38941, ← c38942] at e_617_18
  have hr := e_617_18
  linear_combination hr

theorem publicBatchWrapper86_f8606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 617 79) = a (.wire 38 15) * a (.virt 7092) := by
  have c38943 := (publicBatchWrapper86_copies1216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c38944 := (publicBatchWrapper86_copies1217 a h).1
  have c38945 := (publicBatchWrapper86_copies1217 a h).2.1
  have e_617_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row617 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_617_19
  simp only [← c38943, ← c38944, ← c38945] at e_617_19
  have hr := e_617_19
  linear_combination hr

theorem publicBatchWrapper86_f8607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 3) = a (.wire 38 15) * a (.virt 7093) := by
  have c38946 := (publicBatchWrapper86_copies1217 a h).2.2.1
  have c38947 := (publicBatchWrapper86_copies1217 a h).2.2.2.1
  have c38948 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.1
  have e_618_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_0
  simp only [← c38946, ← c38947, ← c38948] at e_618_0
  have hr := e_618_0
  linear_combination hr

theorem publicBatchWrapper86_f8608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 7) = a (.wire 38 15) * a (.virt 7094) := by
  have c38949 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.1
  have c38950 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.1
  have c38951 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.1
  have e_618_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_1
  simp only [← c38949, ← c38950, ← c38951] at e_618_1
  have hr := e_618_1
  linear_combination hr

theorem publicBatchWrapper86_f8609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 11) = a (.wire 38 15) * a (.virt 7095) := by
  have c38952 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.1
  have c38953 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.1
  have c38954 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_618_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_2
  simp only [← c38952, ← c38953, ← c38954] at e_618_2
  have hr := e_618_2
  linear_combination hr

theorem publicBatchWrapper86_f8610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 15) = a (.wire 38 15) * a (.virt 7096) := by
  have c38955 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c38956 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38957 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_3
  simp only [← c38955, ← c38956, ← c38957] at e_618_3
  have hr := e_618_3
  linear_combination hr

theorem publicBatchWrapper86_f8611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 19) = a (.wire 38 15) * a (.virt 7097) := by
  have c38958 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38959 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38960 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_4
  simp only [← c38958, ← c38959, ← c38960] at e_618_4
  have hr := e_618_4
  linear_combination hr

theorem publicBatchWrapper86_f8612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 23) = a (.wire 38 15) * a (.virt 7098) := by
  have c38961 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38962 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38963 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_5
  simp only [← c38961, ← c38962, ← c38963] at e_618_5
  have hr := e_618_5
  linear_combination hr

theorem publicBatchWrapper86_f8613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 27) = a (.wire 38 15) * a (.virt 7099) := by
  have c38964 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38965 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38966 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_6
  simp only [← c38964, ← c38965, ← c38966] at e_618_6
  have hr := e_618_6
  linear_combination hr

theorem publicBatchWrapper86_f8614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 31) = a (.wire 38 15) * a (.virt 7100) := by
  have c38967 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38968 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38969 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_7
  simp only [← c38967, ← c38968, ← c38969] at e_618_7
  have hr := e_618_7
  linear_combination hr

theorem publicBatchWrapper86_f8615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 35) = a (.wire 38 15) * a (.virt 7101) := by
  have c38970 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38971 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38972 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_8
  simp only [← c38970, ← c38971, ← c38972] at e_618_8
  have hr := e_618_8
  linear_combination hr

theorem publicBatchWrapper86_f8616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 39) = a (.wire 38 15) * a (.virt 7102) := by
  have c38973 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38974 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38975 := (publicBatchWrapper86_copies1217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_618_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_9
  simp only [← c38973, ← c38974, ← c38975] at e_618_9
  have hr := e_618_9
  linear_combination hr

theorem publicBatchWrapper86_f8617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 43) = a (.wire 38 15) * a (.virt 7103) := by
  have c38976 := (publicBatchWrapper86_copies1218 a h).1
  have c38977 := (publicBatchWrapper86_copies1218 a h).2.1
  have c38978 := (publicBatchWrapper86_copies1218 a h).2.2.1
  have e_618_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_10
  simp only [← c38976, ← c38977, ← c38978] at e_618_10
  have hr := e_618_10
  linear_combination hr

theorem publicBatchWrapper86_f8618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 47) = a (.wire 38 15) * a (.virt 7104) := by
  have c38979 := (publicBatchWrapper86_copies1218 a h).2.2.2.1
  have c38980 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.1
  have c38981 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.1
  have e_618_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_11
  simp only [← c38979, ← c38980, ← c38981] at e_618_11
  have hr := e_618_11
  linear_combination hr

theorem publicBatchWrapper86_f8619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 51) = a (.wire 38 15) * a (.virt 7105) := by
  have c38982 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.1
  have c38983 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.1
  have c38984 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.1
  have e_618_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_12
  simp only [← c38982, ← c38983, ← c38984] at e_618_12
  have hr := e_618_12
  linear_combination hr

theorem publicBatchWrapper86_f8620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 55) = a (.wire 38 15) * a (.virt 7106) := by
  have c38985 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.1
  have c38986 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.1
  have c38987 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_13
  simp only [← c38985, ← c38986, ← c38987] at e_618_13
  have hr := e_618_13
  linear_combination hr

theorem publicBatchWrapper86_f8621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 59) = a (.wire 38 15) * a (.virt 7107) := by
  have c38988 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38989 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38990 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_14
  simp only [← c38988, ← c38989, ← c38990] at e_618_14
  have hr := e_618_14
  linear_combination hr

theorem publicBatchWrapper86_f8622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 63) = a (.wire 38 15) * a (.virt 7108) := by
  have c38991 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38992 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38993 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_15
  simp only [← c38991, ← c38992, ← c38993] at e_618_15
  have hr := e_618_15
  linear_combination hr

theorem publicBatchWrapper86_f8623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 67) = a (.wire 38 15) * a (.virt 7109) := by
  have c38994 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38995 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38996 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_16
  simp only [← c38994, ← c38995, ← c38996] at e_618_16
  have hr := e_618_16
  linear_combination hr

theorem publicBatchWrapper86_f8624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 71) = a (.wire 38 15) * a (.virt 7110) := by
  have c38997 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38998 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c38999 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_17
  simp only [← c38997, ← c38998, ← c38999] at e_618_17
  have hr := e_618_17
  linear_combination hr

theorem publicBatchWrapper86_f8625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 75) = a (.wire 38 15) * a (.virt 7111) := by
  have c39000 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39001 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39002 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_18
  simp only [← c39000, ← c39001, ← c39002] at e_618_18
  have hr := e_618_18
  linear_combination hr

theorem publicBatchWrapper86_f8626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 618 79) = a (.wire 38 15) * a (.virt 7112) := by
  have c39003 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39004 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39005 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_618_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row618 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_618_19
  simp only [← c39003, ← c39004, ← c39005] at e_618_19
  have hr := e_618_19
  linear_combination hr

theorem publicBatchWrapper86_f8627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 3) = a (.wire 38 15) * a (.virt 7113) := by
  have c39006 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39007 := (publicBatchWrapper86_copies1218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39008 := (publicBatchWrapper86_copies1219 a h).1
  have e_619_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_0
  simp only [← c39006, ← c39007, ← c39008] at e_619_0
  have hr := e_619_0
  linear_combination hr

theorem publicBatchWrapper86_f8628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 7) = a (.wire 38 15) * a (.virt 7114) := by
  have c39009 := (publicBatchWrapper86_copies1219 a h).2.1
  have c39010 := (publicBatchWrapper86_copies1219 a h).2.2.1
  have c39011 := (publicBatchWrapper86_copies1219 a h).2.2.2.1
  have e_619_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_1
  simp only [← c39009, ← c39010, ← c39011] at e_619_1
  have hr := e_619_1
  linear_combination hr

theorem publicBatchWrapper86_f8629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 11) = a (.wire 38 15) * a (.virt 7115) := by
  have c39012 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.1
  have c39013 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.1
  have c39014 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.1
  have e_619_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_2
  simp only [← c39012, ← c39013, ← c39014] at e_619_2
  have hr := e_619_2
  linear_combination hr

theorem publicBatchWrapper86_f8630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 15) = a (.wire 38 15) * a (.virt 7116) := by
  have c39015 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.1
  have c39016 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.1
  have c39017 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.1
  have e_619_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_3
  simp only [← c39015, ← c39016, ← c39017] at e_619_3
  have hr := e_619_3
  linear_combination hr

theorem publicBatchWrapper86_f8631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 19) = a (.wire 38 15) * a (.virt 7117) := by
  have c39018 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39019 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39020 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_4
  simp only [← c39018, ← c39019, ← c39020] at e_619_4
  have hr := e_619_4
  linear_combination hr

theorem publicBatchWrapper86_f8632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 23) = a (.wire 38 15) * a (.virt 7118) := by
  have c39021 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39022 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39023 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_5
  simp only [← c39021, ← c39022, ← c39023] at e_619_5
  have hr := e_619_5
  linear_combination hr

theorem publicBatchWrapper86_f8633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 27) = a (.wire 38 15) * a (.virt 7119) := by
  have c39024 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39025 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39026 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_6
  simp only [← c39024, ← c39025, ← c39026] at e_619_6
  have hr := e_619_6
  linear_combination hr

theorem publicBatchWrapper86_f8634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 31) = a (.wire 38 15) * a (.virt 7120) := by
  have c39027 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39028 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39029 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_7
  simp only [← c39027, ← c39028, ← c39029] at e_619_7
  have hr := e_619_7
  linear_combination hr

theorem publicBatchWrapper86_f8635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 35) = a (.wire 38 15) * a (.virt 7121) := by
  have c39030 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39031 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39032 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_8
  simp only [← c39030, ← c39031, ← c39032] at e_619_8
  have hr := e_619_8
  linear_combination hr

theorem publicBatchWrapper86_f8636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 39) = a (.wire 38 15) * a (.virt 7122) := by
  have c39033 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39034 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39035 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_9
  simp only [← c39033, ← c39034, ← c39035] at e_619_9
  have hr := e_619_9
  linear_combination hr

theorem publicBatchWrapper86_f8637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 43) = a (.wire 38 15) * a (.virt 7123) := by
  have c39036 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39037 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39038 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_10
  simp only [← c39036, ← c39037, ← c39038] at e_619_10
  have hr := e_619_10
  linear_combination hr

theorem publicBatchWrapper86_f8638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 47) = a (.wire 38 15) * a (.virt 7124) := by
  have c39039 := (publicBatchWrapper86_copies1219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39040 := (publicBatchWrapper86_copies1220 a h).1
  have c39041 := (publicBatchWrapper86_copies1220 a h).2.1
  have e_619_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_11
  simp only [← c39039, ← c39040, ← c39041] at e_619_11
  have hr := e_619_11
  linear_combination hr

theorem publicBatchWrapper86_f8639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 51) = a (.wire 38 15) * a (.virt 7125) := by
  have c39042 := (publicBatchWrapper86_copies1220 a h).2.2.1
  have c39043 := (publicBatchWrapper86_copies1220 a h).2.2.2.1
  have c39044 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.1
  have e_619_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_12
  simp only [← c39042, ← c39043, ← c39044] at e_619_12
  have hr := e_619_12
  linear_combination hr

theorem publicBatchWrapper86_f8640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 55) = a (.wire 38 15) * a (.virt 7126) := by
  have c39045 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.1
  have c39046 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.1
  have c39047 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.1
  have e_619_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_13
  simp only [← c39045, ← c39046, ← c39047] at e_619_13
  have hr := e_619_13
  linear_combination hr

theorem publicBatchWrapper86_f8641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 59) = a (.wire 38 15) * a (.virt 7127) := by
  have c39048 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.1
  have c39049 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.1
  have c39050 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_619_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_14
  simp only [← c39048, ← c39049, ← c39050] at e_619_14
  have hr := e_619_14
  linear_combination hr

theorem publicBatchWrapper86_f8642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 63) = a (.wire 38 15) * a (.virt 7128) := by
  have c39051 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39052 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39053 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_15
  simp only [← c39051, ← c39052, ← c39053] at e_619_15
  have hr := e_619_15
  linear_combination hr

theorem publicBatchWrapper86_f8643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 67) = a (.wire 38 15) * a (.virt 7129) := by
  have c39054 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39055 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39056 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_16
  simp only [← c39054, ← c39055, ← c39056] at e_619_16
  have hr := e_619_16
  linear_combination hr

theorem publicBatchWrapper86_f8644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 71) = a (.wire 38 15) * a (.virt 7130) := by
  have c39057 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39058 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39059 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_17
  simp only [← c39057, ← c39058, ← c39059] at e_619_17
  have hr := e_619_17
  linear_combination hr

theorem publicBatchWrapper86_f8645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 75) = a (.wire 38 15) * a (.virt 7131) := by
  have c39060 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39061 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39062 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_18
  simp only [← c39060, ← c39061, ← c39062] at e_619_18
  have hr := e_619_18
  linear_combination hr

theorem publicBatchWrapper86_f8646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 619 79) = a (.wire 38 15) * a (.virt 7132) := by
  have c39063 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39064 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39065 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_619_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row619 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_619_19
  simp only [← c39063, ← c39064, ← c39065] at e_619_19
  have hr := e_619_19
  linear_combination hr

theorem publicBatchWrapper86_f8647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 3) = a (.wire 38 15) * a (.virt 7133) := by
  have c39066 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39067 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39068 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_0
  simp only [← c39066, ← c39067, ← c39068] at e_620_0
  have hr := e_620_0
  linear_combination hr

theorem publicBatchWrapper86_f8648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 7) = a (.wire 38 15) * a (.virt 7134) := by
  have c39069 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39070 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39071 := (publicBatchWrapper86_copies1220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_620_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_1
  simp only [← c39069, ← c39070, ← c39071] at e_620_1
  have hr := e_620_1
  linear_combination hr

theorem publicBatchWrapper86_f8649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 11) = a (.wire 38 15) * a (.virt 7135) := by
  have c39072 := (publicBatchWrapper86_copies1221 a h).1
  have c39073 := (publicBatchWrapper86_copies1221 a h).2.1
  have c39074 := (publicBatchWrapper86_copies1221 a h).2.2.1
  have e_620_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_2
  simp only [← c39072, ← c39073, ← c39074] at e_620_2
  have hr := e_620_2
  linear_combination hr

theorem publicBatchWrapper86_f8650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 15) = a (.wire 38 15) * a (.virt 7136) := by
  have c39075 := (publicBatchWrapper86_copies1221 a h).2.2.2.1
  have c39076 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.1
  have c39077 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.1
  have e_620_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_3
  simp only [← c39075, ← c39076, ← c39077] at e_620_3
  have hr := e_620_3
  linear_combination hr

theorem publicBatchWrapper86_f8651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 19) = a (.wire 38 15) * a (.virt 7137) := by
  have c39078 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.1
  have c39079 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.1
  have c39080 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.1
  have e_620_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_4
  simp only [← c39078, ← c39079, ← c39080] at e_620_4
  have hr := e_620_4
  linear_combination hr

theorem publicBatchWrapper86_f8652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 23) = a (.wire 38 15) * a (.virt 7138) := by
  have c39081 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.1
  have c39082 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39083 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_5
  simp only [← c39081, ← c39082, ← c39083] at e_620_5
  have hr := e_620_5
  linear_combination hr

theorem publicBatchWrapper86_f8653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 27) = a (.wire 38 15) * a (.virt 7139) := by
  have c39084 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39085 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39086 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_6
  simp only [← c39084, ← c39085, ← c39086] at e_620_6
  have hr := e_620_6
  linear_combination hr

theorem publicBatchWrapper86_f8654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 31) = a (.wire 38 15) * a (.virt 7140) := by
  have c39087 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39088 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39089 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_7
  simp only [← c39087, ← c39088, ← c39089] at e_620_7
  have hr := e_620_7
  linear_combination hr

theorem publicBatchWrapper86_f8655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 35) = a (.wire 38 15) * a (.virt 7141) := by
  have c39090 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39091 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39092 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_8
  simp only [← c39090, ← c39091, ← c39092] at e_620_8
  have hr := e_620_8
  linear_combination hr

theorem publicBatchWrapper86_f8656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 39) = a (.wire 38 15) * a (.virt 7142) := by
  have c39093 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39094 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39095 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_9
  simp only [← c39093, ← c39094, ← c39095] at e_620_9
  have hr := e_620_9
  linear_combination hr

theorem publicBatchWrapper86_f8657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 43) = a (.wire 38 15) * a (.virt 7143) := by
  have c39096 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39097 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39098 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_10
  simp only [← c39096, ← c39097, ← c39098] at e_620_10
  have hr := e_620_10
  linear_combination hr

theorem publicBatchWrapper86_f8658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 47) = a (.wire 38 15) * a (.virt 7144) := by
  have c39099 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39100 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39101 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_11
  simp only [← c39099, ← c39100, ← c39101] at e_620_11
  have hr := e_620_11
  linear_combination hr

theorem publicBatchWrapper86_f8659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 51) = a (.wire 38 15) * a (.virt 7145) := by
  have c39102 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39103 := (publicBatchWrapper86_copies1221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39104 := (publicBatchWrapper86_copies1222 a h).1
  have e_620_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_12
  simp only [← c39102, ← c39103, ← c39104] at e_620_12
  have hr := e_620_12
  linear_combination hr

theorem publicBatchWrapper86_f8660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 55) = a (.wire 38 15) * a (.virt 7146) := by
  have c39105 := (publicBatchWrapper86_copies1222 a h).2.1
  have c39106 := (publicBatchWrapper86_copies1222 a h).2.2.1
  have c39107 := (publicBatchWrapper86_copies1222 a h).2.2.2.1
  have e_620_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_13
  simp only [← c39105, ← c39106, ← c39107] at e_620_13
  have hr := e_620_13
  linear_combination hr

theorem publicBatchWrapper86_f8661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 59) = a (.wire 38 15) * a (.virt 7147) := by
  have c39108 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.1
  have c39109 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.1
  have c39110 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.1
  have e_620_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_14
  simp only [← c39108, ← c39109, ← c39110] at e_620_14
  have hr := e_620_14
  linear_combination hr

theorem publicBatchWrapper86_f8662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 63) = a (.wire 38 15) * a (.virt 7148) := by
  have c39111 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.1
  have c39112 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.1
  have c39113 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.1
  have e_620_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_15
  simp only [← c39111, ← c39112, ← c39113] at e_620_15
  have hr := e_620_15
  linear_combination hr

theorem publicBatchWrapper86_f8663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 67) = a (.wire 38 15) * a (.virt 7149) := by
  have c39114 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39115 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39116 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_16
  simp only [← c39114, ← c39115, ← c39116] at e_620_16
  have hr := e_620_16
  linear_combination hr

theorem publicBatchWrapper86_f8664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 71) = a (.wire 38 15) * a (.virt 7150) := by
  have c39117 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39118 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39119 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_17
  simp only [← c39117, ← c39118, ← c39119] at e_620_17
  have hr := e_620_17
  linear_combination hr

theorem publicBatchWrapper86_f8665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 75) = a (.wire 38 15) * a (.virt 7151) := by
  have c39120 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39121 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39122 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_18
  simp only [← c39120, ← c39121, ← c39122] at e_620_18
  have hr := e_620_18
  linear_combination hr

theorem publicBatchWrapper86_f8666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 620 79) = a (.wire 38 15) * a (.virt 7152) := by
  have c39123 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39124 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39125 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_620_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row620 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_620_19
  simp only [← c39123, ← c39124, ← c39125] at e_620_19
  have hr := e_620_19
  linear_combination hr

theorem publicBatchWrapper86_f8667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 3) = a (.wire 38 15) * a (.virt 7153) := by
  have c39126 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39127 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39128 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_0
  simp only [← c39126, ← c39127, ← c39128] at e_621_0
  have hr := e_621_0
  linear_combination hr

theorem publicBatchWrapper86_f8668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 7) = a (.wire 38 15) * a (.virt 7154) := by
  have c39129 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39130 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39131 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_1
  simp only [← c39129, ← c39130, ← c39131] at e_621_1
  have hr := e_621_1
  linear_combination hr

theorem publicBatchWrapper86_f8669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 11) = a (.wire 38 15) * a (.virt 7155) := by
  have c39132 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39133 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39134 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_2
  simp only [← c39132, ← c39133, ← c39134] at e_621_2
  have hr := e_621_2
  linear_combination hr

theorem publicBatchWrapper86_f8670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 15) = a (.wire 38 15) * a (.virt 7156) := by
  have c39135 := (publicBatchWrapper86_copies1222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39136 := (publicBatchWrapper86_copies1223 a h).1
  have c39137 := (publicBatchWrapper86_copies1223 a h).2.1
  have e_621_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_3
  simp only [← c39135, ← c39136, ← c39137] at e_621_3
  have hr := e_621_3
  linear_combination hr

theorem publicBatchWrapper86_f8671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 19) = a (.wire 38 15) * a (.virt 7157) := by
  have c39138 := (publicBatchWrapper86_copies1223 a h).2.2.1
  have c39139 := (publicBatchWrapper86_copies1223 a h).2.2.2.1
  have c39140 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.1
  have e_621_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_4
  simp only [← c39138, ← c39139, ← c39140] at e_621_4
  have hr := e_621_4
  linear_combination hr

theorem publicBatchWrapper86_f8672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 23) = a (.wire 38 15) * a (.virt 7158) := by
  have c39141 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.1
  have c39142 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.1
  have c39143 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.1
  have e_621_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_5
  simp only [← c39141, ← c39142, ← c39143] at e_621_5
  have hr := e_621_5
  linear_combination hr

theorem publicBatchWrapper86_f8673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 27) = a (.wire 38 15) * a (.virt 7159) := by
  have c39144 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.1
  have c39145 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.1
  have c39146 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_621_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_6
  simp only [← c39144, ← c39145, ← c39146] at e_621_6
  have hr := e_621_6
  linear_combination hr

theorem publicBatchWrapper86_f8674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 31) = a (.wire 38 15) * a (.virt 7160) := by
  have c39147 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39148 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39149 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_7
  simp only [← c39147, ← c39148, ← c39149] at e_621_7
  have hr := e_621_7
  linear_combination hr

theorem publicBatchWrapper86_f8675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 35) = a (.wire 38 15) * a (.virt 7161) := by
  have c39150 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39151 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39152 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_8
  simp only [← c39150, ← c39151, ← c39152] at e_621_8
  have hr := e_621_8
  linear_combination hr

theorem publicBatchWrapper86_f8676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 39) = a (.wire 38 15) * a (.virt 7162) := by
  have c39153 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39154 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39155 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_9
  simp only [← c39153, ← c39154, ← c39155] at e_621_9
  have hr := e_621_9
  linear_combination hr

theorem publicBatchWrapper86_f8677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 43) = a (.wire 38 15) * a (.virt 7163) := by
  have c39156 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39157 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39158 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_10
  simp only [← c39156, ← c39157, ← c39158] at e_621_10
  have hr := e_621_10
  linear_combination hr

theorem publicBatchWrapper86_f8678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 47) = a (.wire 38 15) * a (.virt 7164) := by
  have c39159 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39160 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39161 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_11
  simp only [← c39159, ← c39160, ← c39161] at e_621_11
  have hr := e_621_11
  linear_combination hr

theorem publicBatchWrapper86_f8679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 51) = a (.wire 38 15) * a (.virt 7165) := by
  have c39162 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39163 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39164 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_12
  simp only [← c39162, ← c39163, ← c39164] at e_621_12
  have hr := e_621_12
  linear_combination hr

theorem publicBatchWrapper86_f8680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 55) = a (.wire 38 15) * a (.virt 7166) := by
  have c39165 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39166 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39167 := (publicBatchWrapper86_copies1223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_621_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_13
  simp only [← c39165, ← c39166, ← c39167] at e_621_13
  have hr := e_621_13
  linear_combination hr

theorem publicBatchWrapper86_f8681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 59) = a (.wire 38 15) * a (.virt 7167) := by
  have c39168 := (publicBatchWrapper86_copies1224 a h).1
  have c39169 := (publicBatchWrapper86_copies1224 a h).2.1
  have c39170 := (publicBatchWrapper86_copies1224 a h).2.2.1
  have e_621_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_14
  simp only [← c39168, ← c39169, ← c39170] at e_621_14
  have hr := e_621_14
  linear_combination hr

theorem publicBatchWrapper86_f8682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 63) = a (.wire 38 15) * a (.virt 7168) := by
  have c39171 := (publicBatchWrapper86_copies1224 a h).2.2.2.1
  have c39172 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.1
  have c39173 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.1
  have e_621_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_15
  simp only [← c39171, ← c39172, ← c39173] at e_621_15
  have hr := e_621_15
  linear_combination hr

theorem publicBatchWrapper86_f8683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 67) = a (.wire 38 15) * a (.virt 7169) := by
  have c39174 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.1
  have c39175 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.1
  have c39176 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.1
  have e_621_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_16
  simp only [← c39174, ← c39175, ← c39176] at e_621_16
  have hr := e_621_16
  linear_combination hr

theorem publicBatchWrapper86_f8684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 71) = a (.wire 38 51) * a (.virt 7210) := by
  have c39177 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.1
  have c39178 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39179 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_17
  simp only [← c39177, ← c39178, ← c39179] at e_621_17
  have hr := e_621_17
  linear_combination hr

theorem publicBatchWrapper86_f8685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 75) = a (.wire 38 51) * a (.virt 7211) := by
  have c39180 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39181 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39182 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_18
  simp only [← c39180, ← c39181, ← c39182] at e_621_18
  have hr := e_621_18
  linear_combination hr

theorem publicBatchWrapper86_f8686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 621 79) = a (.wire 38 51) * a (.virt 7212) := by
  have c39183 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39184 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39185 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_621_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row621 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_621_19
  simp only [← c39183, ← c39184, ← c39185] at e_621_19
  have hr := e_621_19
  linear_combination hr

theorem publicBatchWrapper86_f8687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 3) = a (.wire 38 51) * a (.virt 7213) := by
  have c39186 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39187 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39188 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_0
  simp only [← c39186, ← c39187, ← c39188] at e_622_0
  have hr := e_622_0
  linear_combination hr

theorem publicBatchWrapper86_f8688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 7) = a (.wire 38 51) * a (.virt 7214) := by
  have c39189 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39190 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39191 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_1
  simp only [← c39189, ← c39190, ← c39191] at e_622_1
  have hr := e_622_1
  linear_combination hr

theorem publicBatchWrapper86_f8689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 11) = a (.wire 38 51) * a (.virt 7215) := by
  have c39192 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39193 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39194 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_2
  simp only [← c39192, ← c39193, ← c39194] at e_622_2
  have hr := e_622_2
  linear_combination hr

theorem publicBatchWrapper86_f8690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 15) = a (.wire 38 51) * a (.virt 7216) := by
  have c39195 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39196 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39197 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_3
  simp only [← c39195, ← c39196, ← c39197] at e_622_3
  have hr := e_622_3
  linear_combination hr

theorem publicBatchWrapper86_f8691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 19) = a (.wire 38 51) * a (.virt 7217) := by
  have c39198 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39199 := (publicBatchWrapper86_copies1224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39200 := (publicBatchWrapper86_copies1225 a h).1
  have e_622_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_4
  simp only [← c39198, ← c39199, ← c39200] at e_622_4
  have hr := e_622_4
  linear_combination hr

theorem publicBatchWrapper86_f8692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 23) = a (.wire 38 51) * a (.virt 7218) := by
  have c39201 := (publicBatchWrapper86_copies1225 a h).2.1
  have c39202 := (publicBatchWrapper86_copies1225 a h).2.2.1
  have c39203 := (publicBatchWrapper86_copies1225 a h).2.2.2.1
  have e_622_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_5
  simp only [← c39201, ← c39202, ← c39203] at e_622_5
  have hr := e_622_5
  linear_combination hr

theorem publicBatchWrapper86_f8693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 27) = a (.wire 38 51) * a (.virt 7219) := by
  have c39204 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.1
  have c39205 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.1
  have c39206 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.1
  have e_622_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_6
  simp only [← c39204, ← c39205, ← c39206] at e_622_6
  have hr := e_622_6
  linear_combination hr

theorem publicBatchWrapper86_f8694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 31) = a (.wire 38 51) * a (.virt 7220) := by
  have c39207 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.1
  have c39208 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.1
  have c39209 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.1
  have e_622_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_7
  simp only [← c39207, ← c39208, ← c39209] at e_622_7
  have hr := e_622_7
  linear_combination hr

theorem publicBatchWrapper86_f8695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 35) = a (.wire 38 51) * a (.virt 7221) := by
  have c39210 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39211 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39212 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_8
  simp only [← c39210, ← c39211, ← c39212] at e_622_8
  have hr := e_622_8
  linear_combination hr

theorem publicBatchWrapper86_f8696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 39) = a (.wire 38 51) * a (.virt 7222) := by
  have c39213 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39214 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39215 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_9
  simp only [← c39213, ← c39214, ← c39215] at e_622_9
  have hr := e_622_9
  linear_combination hr

theorem publicBatchWrapper86_f8697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 43) = a (.wire 38 51) * a (.virt 7223) := by
  have c39216 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39217 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39218 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_10
  simp only [← c39216, ← c39217, ← c39218] at e_622_10
  have hr := e_622_10
  linear_combination hr

theorem publicBatchWrapper86_f8698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 47) = a (.wire 38 51) * a (.virt 7224) := by
  have c39219 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39220 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39221 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_11
  simp only [← c39219, ← c39220, ← c39221] at e_622_11
  have hr := e_622_11
  linear_combination hr

theorem publicBatchWrapper86_f8699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 51) = a (.wire 38 51) * a (.virt 7225) := by
  have c39222 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39223 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39224 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_12
  simp only [← c39222, ← c39223, ← c39224] at e_622_12
  have hr := e_622_12
  linear_combination hr

theorem publicBatchWrapper86_f8700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 55) = a (.wire 38 51) * a (.virt 7226) := by
  have c39225 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39226 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39227 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_13
  simp only [← c39225, ← c39226, ← c39227] at e_622_13
  have hr := e_622_13
  linear_combination hr

theorem publicBatchWrapper86_f8701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 59) = a (.wire 38 51) * a (.virt 7227) := by
  have c39228 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39229 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39230 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_14
  simp only [← c39228, ← c39229, ← c39230] at e_622_14
  have hr := e_622_14
  linear_combination hr

theorem publicBatchWrapper86_f8702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 63) = a (.wire 38 51) * a (.virt 7228) := by
  have c39231 := (publicBatchWrapper86_copies1225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39232 := (publicBatchWrapper86_copies1226 a h).1
  have c39233 := (publicBatchWrapper86_copies1226 a h).2.1
  have e_622_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_15
  simp only [← c39231, ← c39232, ← c39233] at e_622_15
  have hr := e_622_15
  linear_combination hr

theorem publicBatchWrapper86_f8703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 67) = a (.wire 38 51) * a (.virt 7229) := by
  have c39234 := (publicBatchWrapper86_copies1226 a h).2.2.1
  have c39235 := (publicBatchWrapper86_copies1226 a h).2.2.2.1
  have c39236 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.1
  have e_622_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_16
  simp only [← c39234, ← c39235, ← c39236] at e_622_16
  have hr := e_622_16
  linear_combination hr

theorem publicBatchWrapper86_f8704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 71) = a (.wire 38 51) * a (.virt 7230) := by
  have c39237 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.1
  have c39238 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.1
  have c39239 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.1
  have e_622_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_17
  simp only [← c39237, ← c39238, ← c39239] at e_622_17
  have hr := e_622_17
  linear_combination hr

theorem publicBatchWrapper86_f8705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 75) = a (.wire 38 51) * a (.virt 7231) := by
  have c39240 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.1
  have c39241 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.1
  have c39242 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_622_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_18
  simp only [← c39240, ← c39241, ← c39242] at e_622_18
  have hr := e_622_18
  linear_combination hr

theorem publicBatchWrapper86_f8706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 622 79) = a (.wire 38 51) * a (.virt 7232) := by
  have c39243 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39244 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39245 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_622_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row622 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_622_19
  simp only [← c39243, ← c39244, ← c39245] at e_622_19
  have hr := e_622_19
  linear_combination hr

theorem publicBatchWrapper86_f8707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 3) = a (.wire 38 51) * a (.virt 7233) := by
  have c39246 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39247 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39248 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_0
  simp only [← c39246, ← c39247, ← c39248] at e_623_0
  have hr := e_623_0
  linear_combination hr

theorem publicBatchWrapper86_f8708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 7) = a (.wire 38 51) * a (.virt 7234) := by
  have c39249 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39250 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39251 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_1
  simp only [← c39249, ← c39250, ← c39251] at e_623_1
  have hr := e_623_1
  linear_combination hr

theorem publicBatchWrapper86_f8709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 11) = a (.wire 38 51) * a (.virt 7235) := by
  have c39252 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39253 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39254 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_2
  simp only [← c39252, ← c39253, ← c39254] at e_623_2
  have hr := e_623_2
  linear_combination hr

theorem publicBatchWrapper86_f8710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 15) = a (.wire 38 51) * a (.virt 7236) := by
  have c39255 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39256 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39257 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_3
  simp only [← c39255, ← c39256, ← c39257] at e_623_3
  have hr := e_623_3
  linear_combination hr

theorem publicBatchWrapper86_f8711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 19) = a (.wire 38 51) * a (.virt 7237) := by
  have c39258 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39259 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39260 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_4
  simp only [← c39258, ← c39259, ← c39260] at e_623_4
  have hr := e_623_4
  linear_combination hr

theorem publicBatchWrapper86_f8712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 23) = a (.wire 38 51) * a (.virt 7238) := by
  have c39261 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39262 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39263 := (publicBatchWrapper86_copies1226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_623_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_5
  simp only [← c39261, ← c39262, ← c39263] at e_623_5
  have hr := e_623_5
  linear_combination hr

theorem publicBatchWrapper86_f8713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 27) = a (.wire 38 51) * a (.virt 7239) := by
  have c39264 := (publicBatchWrapper86_copies1227 a h).1
  have c39265 := (publicBatchWrapper86_copies1227 a h).2.1
  have c39266 := (publicBatchWrapper86_copies1227 a h).2.2.1
  have e_623_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_6
  simp only [← c39264, ← c39265, ← c39266] at e_623_6
  have hr := e_623_6
  linear_combination hr

theorem publicBatchWrapper86_f8714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 31) = a (.wire 38 51) * a (.virt 7240) := by
  have c39267 := (publicBatchWrapper86_copies1227 a h).2.2.2.1
  have c39268 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.1
  have c39269 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.1
  have e_623_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_7
  simp only [← c39267, ← c39268, ← c39269] at e_623_7
  have hr := e_623_7
  linear_combination hr

theorem publicBatchWrapper86_f8715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 35) = a (.wire 38 51) * a (.virt 7241) := by
  have c39270 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.1
  have c39271 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.1
  have c39272 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.1
  have e_623_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_8
  simp only [← c39270, ← c39271, ← c39272] at e_623_8
  have hr := e_623_8
  linear_combination hr

theorem publicBatchWrapper86_f8716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 39) = a (.wire 38 51) * a (.virt 7242) := by
  have c39273 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.1
  have c39274 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39275 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_9
  simp only [← c39273, ← c39274, ← c39275] at e_623_9
  have hr := e_623_9
  linear_combination hr

theorem publicBatchWrapper86_f8717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 43) = a (.wire 38 51) * a (.virt 7243) := by
  have c39276 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39277 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39278 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_10
  simp only [← c39276, ← c39277, ← c39278] at e_623_10
  have hr := e_623_10
  linear_combination hr

theorem publicBatchWrapper86_f8718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 47) = a (.wire 38 51) * a (.virt 7244) := by
  have c39279 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39280 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39281 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_11
  simp only [← c39279, ← c39280, ← c39281] at e_623_11
  have hr := e_623_11
  linear_combination hr

theorem publicBatchWrapper86_f8719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 51) = a (.wire 38 51) * a (.virt 7245) := by
  have c39282 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39283 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39284 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_12
  simp only [← c39282, ← c39283, ← c39284] at e_623_12
  have hr := e_623_12
  linear_combination hr

theorem publicBatchWrapper86_f8720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 55) = a (.wire 38 51) * a (.virt 7246) := by
  have c39285 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39286 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39287 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_13
  simp only [← c39285, ← c39286, ← c39287] at e_623_13
  have hr := e_623_13
  linear_combination hr

theorem publicBatchWrapper86_f8721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 59) = a (.wire 38 51) * a (.virt 7247) := by
  have c39288 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39289 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39290 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_14
  simp only [← c39288, ← c39289, ← c39290] at e_623_14
  have hr := e_623_14
  linear_combination hr

theorem publicBatchWrapper86_f8722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 63) = a (.wire 38 51) * a (.virt 7248) := by
  have c39291 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39292 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39293 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_623_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_15
  simp only [← c39291, ← c39292, ← c39293] at e_623_15
  have hr := e_623_15
  linear_combination hr

theorem publicBatchWrapper86_f8723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 67) = a (.wire 38 51) * a (.virt 7249) := by
  have c39294 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39295 := (publicBatchWrapper86_copies1227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39296 := (publicBatchWrapper86_copies1228 a h).1
  have e_623_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_16
  simp only [← c39294, ← c39295, ← c39296] at e_623_16
  have hr := e_623_16
  linear_combination hr

theorem publicBatchWrapper86_f8724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 71) = a (.wire 38 51) * a (.virt 7250) := by
  have c39297 := (publicBatchWrapper86_copies1228 a h).2.1
  have c39298 := (publicBatchWrapper86_copies1228 a h).2.2.1
  have c39299 := (publicBatchWrapper86_copies1228 a h).2.2.2.1
  have e_623_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_17
  simp only [← c39297, ← c39298, ← c39299] at e_623_17
  have hr := e_623_17
  linear_combination hr

theorem publicBatchWrapper86_f8725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 75) = a (.wire 38 51) * a (.virt 7251) := by
  have c39300 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.1
  have c39301 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.1
  have c39302 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.1
  have e_623_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_18
  simp only [← c39300, ← c39301, ← c39302] at e_623_18
  have hr := e_623_18
  linear_combination hr

theorem publicBatchWrapper86_f8726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 623 79) = a (.wire 38 51) * a (.virt 7252) := by
  have c39303 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.1
  have c39304 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.1
  have c39305 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.1
  have e_623_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row623 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_623_19
  simp only [← c39303, ← c39304, ← c39305] at e_623_19
  have hr := e_623_19
  linear_combination hr

theorem publicBatchWrapper86_f8727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 3) = a (.wire 38 51) * a (.virt 7253) := by
  have c39306 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39307 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39308 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_0
  simp only [← c39306, ← c39307, ← c39308] at e_624_0
  have hr := e_624_0
  linear_combination hr

theorem publicBatchWrapper86_f8728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 7) = a (.wire 38 51) * a (.virt 7254) := by
  have c39309 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39310 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39311 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_1
  simp only [← c39309, ← c39310, ← c39311] at e_624_1
  have hr := e_624_1
  linear_combination hr

theorem publicBatchWrapper86_f8729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 11) = a (.wire 38 51) * a (.virt 7255) := by
  have c39312 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39313 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39314 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_2
  simp only [← c39312, ← c39313, ← c39314] at e_624_2
  have hr := e_624_2
  linear_combination hr

theorem publicBatchWrapper86_f8730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 15) = a (.wire 38 51) * a (.virt 7256) := by
  have c39315 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39316 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39317 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_3
  simp only [← c39315, ← c39316, ← c39317] at e_624_3
  have hr := e_624_3
  linear_combination hr

theorem publicBatchWrapper86_f8731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 19) = a (.wire 38 51) * a (.virt 7257) := by
  have c39318 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39319 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39320 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_4
  simp only [← c39318, ← c39319, ← c39320] at e_624_4
  have hr := e_624_4
  linear_combination hr

theorem publicBatchWrapper86_f8732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 23) = a (.wire 38 51) * a (.virt 7258) := by
  have c39321 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39322 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39323 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_5
  simp only [← c39321, ← c39322, ← c39323] at e_624_5
  have hr := e_624_5
  linear_combination hr

theorem publicBatchWrapper86_f8733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 27) = a (.wire 38 51) * a (.virt 7259) := by
  have c39324 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39325 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39326 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_6
  simp only [← c39324, ← c39325, ← c39326] at e_624_6
  have hr := e_624_6
  linear_combination hr

theorem publicBatchWrapper86_f8734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 31) = a (.wire 38 51) * a (.virt 7260) := by
  have c39327 := (publicBatchWrapper86_copies1228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39328 := (publicBatchWrapper86_copies1229 a h).1
  have c39329 := (publicBatchWrapper86_copies1229 a h).2.1
  have e_624_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_7
  simp only [← c39327, ← c39328, ← c39329] at e_624_7
  have hr := e_624_7
  linear_combination hr

theorem publicBatchWrapper86_f8735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 35) = a (.wire 38 51) * a (.virt 7261) := by
  have c39330 := (publicBatchWrapper86_copies1229 a h).2.2.1
  have c39331 := (publicBatchWrapper86_copies1229 a h).2.2.2.1
  have c39332 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.1
  have e_624_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_8
  simp only [← c39330, ← c39331, ← c39332] at e_624_8
  have hr := e_624_8
  linear_combination hr

theorem publicBatchWrapper86_f8736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 39) = a (.wire 38 51) * a (.virt 7262) := by
  have c39333 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.1
  have c39334 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.1
  have c39335 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.1
  have e_624_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_9
  simp only [← c39333, ← c39334, ← c39335] at e_624_9
  have hr := e_624_9
  linear_combination hr

theorem publicBatchWrapper86_f8737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 43) = a (.wire 38 51) * a (.virt 7263) := by
  have c39336 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.1
  have c39337 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.1
  have c39338 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_624_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_10
  simp only [← c39336, ← c39337, ← c39338] at e_624_10
  have hr := e_624_10
  linear_combination hr

theorem publicBatchWrapper86_f8738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 47) = a (.wire 38 51) * a (.virt 7264) := by
  have c39339 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39340 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39341 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_11
  simp only [← c39339, ← c39340, ← c39341] at e_624_11
  have hr := e_624_11
  linear_combination hr

theorem publicBatchWrapper86_f8739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 51) = a (.wire 38 51) * a (.virt 7265) := by
  have c39342 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39343 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39344 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_12
  simp only [← c39342, ← c39343, ← c39344] at e_624_12
  have hr := e_624_12
  linear_combination hr

theorem publicBatchWrapper86_f8740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 55) = a (.wire 38 51) * a (.virt 7266) := by
  have c39345 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39346 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39347 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_13
  simp only [← c39345, ← c39346, ← c39347] at e_624_13
  have hr := e_624_13
  linear_combination hr

theorem publicBatchWrapper86_f8741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 59) = a (.wire 38 51) * a (.virt 7267) := by
  have c39348 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39349 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39350 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_14
  simp only [← c39348, ← c39349, ← c39350] at e_624_14
  have hr := e_624_14
  linear_combination hr

theorem publicBatchWrapper86_f8742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 63) = a (.wire 38 51) * a (.virt 7268) := by
  have c39351 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39352 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39353 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_15
  simp only [← c39351, ← c39352, ← c39353] at e_624_15
  have hr := e_624_15
  linear_combination hr

theorem publicBatchWrapper86_f8743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 67) = a (.wire 38 51) * a (.virt 7269) := by
  have c39354 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39355 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39356 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_624_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_16
  simp only [← c39354, ← c39355, ← c39356] at e_624_16
  have hr := e_624_16
  linear_combination hr

theorem publicBatchWrapper86_f8744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 71) = a (.wire 38 51) * a (.virt 7270) := by
  have c39357 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39358 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39359 := (publicBatchWrapper86_copies1229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_624_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_17
  simp only [← c39357, ← c39358, ← c39359] at e_624_17
  have hr := e_624_17
  linear_combination hr

theorem publicBatchWrapper86_f8745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 75) = a (.wire 38 51) * a (.virt 7271) := by
  have c39360 := (publicBatchWrapper86_copies1230 a h).1
  have c39361 := (publicBatchWrapper86_copies1230 a h).2.1
  have c39362 := (publicBatchWrapper86_copies1230 a h).2.2.1
  have e_624_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_18
  simp only [← c39360, ← c39361, ← c39362] at e_624_18
  have hr := e_624_18
  linear_combination hr

theorem publicBatchWrapper86_f8746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 624 79) = a (.wire 38 51) * a (.virt 7272) := by
  have c39363 := (publicBatchWrapper86_copies1230 a h).2.2.2.1
  have c39364 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.1
  have c39365 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.1
  have e_624_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row624 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_624_19
  simp only [← c39363, ← c39364, ← c39365] at e_624_19
  have hr := e_624_19
  linear_combination hr

theorem publicBatchWrapper86_f8747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 3) = a (.wire 38 51) * a (.virt 7273) := by
  have c39366 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.1
  have c39367 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.1
  have c39368 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.1
  have e_625_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_0
  simp only [← c39366, ← c39367, ← c39368] at e_625_0
  have hr := e_625_0
  linear_combination hr

theorem publicBatchWrapper86_f8748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 7) = a (.wire 38 51) * a (.virt 7274) := by
  have c39369 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.1
  have c39370 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39371 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_1
  simp only [← c39369, ← c39370, ← c39371] at e_625_1
  have hr := e_625_1
  linear_combination hr

theorem publicBatchWrapper86_f8749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 11) = a (.wire 38 51) * a (.virt 7275) := by
  have c39372 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39373 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39374 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_2
  simp only [← c39372, ← c39373, ← c39374] at e_625_2
  have hr := e_625_2
  linear_combination hr

theorem publicBatchWrapper86_f8750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 15) = a (.wire 38 51) * a (.virt 7276) := by
  have c39375 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39376 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39377 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_3
  simp only [← c39375, ← c39376, ← c39377] at e_625_3
  have hr := e_625_3
  linear_combination hr

theorem publicBatchWrapper86_f8751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 19) = a (.wire 38 51) * a (.virt 7277) := by
  have c39378 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39379 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39380 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_4
  simp only [← c39378, ← c39379, ← c39380] at e_625_4
  have hr := e_625_4
  linear_combination hr

theorem publicBatchWrapper86_f8752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 23) = a (.wire 38 51) * a (.virt 7278) := by
  have c39381 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39382 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39383 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_5
  simp only [← c39381, ← c39382, ← c39383] at e_625_5
  have hr := e_625_5
  linear_combination hr

theorem publicBatchWrapper86_f8753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 27) = a (.wire 38 51) * a (.virt 7279) := by
  have c39384 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39385 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39386 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_6
  simp only [← c39384, ← c39385, ← c39386] at e_625_6
  have hr := e_625_6
  linear_combination hr

theorem publicBatchWrapper86_f8754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 31) = a (.wire 38 51) * a (.virt 7280) := by
  have c39387 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39388 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39389 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_7
  simp only [← c39387, ← c39388, ← c39389] at e_625_7
  have hr := e_625_7
  linear_combination hr

theorem publicBatchWrapper86_f8755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 35) = a (.wire 38 51) * a (.virt 7281) := by
  have c39390 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39391 := (publicBatchWrapper86_copies1230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39392 := (publicBatchWrapper86_copies1231 a h).1
  have e_625_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_8
  simp only [← c39390, ← c39391, ← c39392] at e_625_8
  have hr := e_625_8
  linear_combination hr

theorem publicBatchWrapper86_f8756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 39) = a (.wire 38 51) * a (.virt 7282) := by
  have c39393 := (publicBatchWrapper86_copies1231 a h).2.1
  have c39394 := (publicBatchWrapper86_copies1231 a h).2.2.1
  have c39395 := (publicBatchWrapper86_copies1231 a h).2.2.2.1
  have e_625_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_9
  simp only [← c39393, ← c39394, ← c39395] at e_625_9
  have hr := e_625_9
  linear_combination hr

theorem publicBatchWrapper86_f8757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 43) = a (.wire 38 51) * a (.virt 7283) := by
  have c39396 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.1
  have c39397 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.1
  have c39398 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.1
  have e_625_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_10
  simp only [← c39396, ← c39397, ← c39398] at e_625_10
  have hr := e_625_10
  linear_combination hr

theorem publicBatchWrapper86_f8758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 47) = a (.wire 38 51) * a (.virt 7284) := by
  have c39399 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.1
  have c39400 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.1
  have c39401 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.1
  have e_625_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_11
  simp only [← c39399, ← c39400, ← c39401] at e_625_11
  have hr := e_625_11
  linear_combination hr

theorem publicBatchWrapper86_f8759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 51) = a (.wire 38 51) * a (.virt 7285) := by
  have c39402 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39403 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39404 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_12
  simp only [← c39402, ← c39403, ← c39404] at e_625_12
  have hr := e_625_12
  linear_combination hr

theorem publicBatchWrapper86_f8760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 55) = a (.wire 38 51) * a (.virt 7286) := by
  have c39405 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39406 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39407 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_13
  simp only [← c39405, ← c39406, ← c39407] at e_625_13
  have hr := e_625_13
  linear_combination hr

theorem publicBatchWrapper86_f8761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 59) = a (.wire 38 51) * a (.virt 7287) := by
  have c39408 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39409 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39410 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_14
  simp only [← c39408, ← c39409, ← c39410] at e_625_14
  have hr := e_625_14
  linear_combination hr

theorem publicBatchWrapper86_f8762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 63) = a (.wire 38 51) * a (.virt 7288) := by
  have c39411 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39412 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39413 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_15
  simp only [← c39411, ← c39412, ← c39413] at e_625_15
  have hr := e_625_15
  linear_combination hr

theorem publicBatchWrapper86_f8763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 67) = a (.wire 38 51) * a (.virt 7289) := by
  have c39414 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39415 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39416 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_16
  simp only [← c39414, ← c39415, ← c39416] at e_625_16
  have hr := e_625_16
  linear_combination hr

theorem publicBatchWrapper86_f8764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 71) = a (.wire 38 51) * a (.virt 7290) := by
  have c39417 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39418 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39419 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_17
  simp only [← c39417, ← c39418, ← c39419] at e_625_17
  have hr := e_625_17
  linear_combination hr

theorem publicBatchWrapper86_f8765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 75) = a (.wire 38 51) * a (.virt 7291) := by
  have c39420 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39421 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39422 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_625_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_18
  simp only [← c39420, ← c39421, ← c39422] at e_625_18
  have hr := e_625_18
  linear_combination hr

theorem publicBatchWrapper86_f8766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 625 79) = a (.wire 38 51) * a (.virt 7292) := by
  have c39423 := (publicBatchWrapper86_copies1231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39424 := (publicBatchWrapper86_copies1232 a h).1
  have c39425 := (publicBatchWrapper86_copies1232 a h).2.1
  have e_625_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row625 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_625_19
  simp only [← c39423, ← c39424, ← c39425] at e_625_19
  have hr := e_625_19
  linear_combination hr

theorem publicBatchWrapper86_f8767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 3) = a (.wire 38 51) * a (.virt 7293) := by
  have c39426 := (publicBatchWrapper86_copies1232 a h).2.2.1
  have c39427 := (publicBatchWrapper86_copies1232 a h).2.2.2.1
  have c39428 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.1
  have e_626_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_0
  simp only [← c39426, ← c39427, ← c39428] at e_626_0
  have hr := e_626_0
  linear_combination hr

theorem publicBatchWrapper86_f8768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 7) = a (.wire 38 51) * a (.virt 7294) := by
  have c39429 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.1
  have c39430 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.1
  have c39431 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.1
  have e_626_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_1
  simp only [← c39429, ← c39430, ← c39431] at e_626_1
  have hr := e_626_1
  linear_combination hr

theorem publicBatchWrapper86_f8769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 11) = a (.wire 38 51) * a (.virt 7295) := by
  have c39432 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.1
  have c39433 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.1
  have c39434 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_626_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_2
  simp only [← c39432, ← c39433, ← c39434] at e_626_2
  have hr := e_626_2
  linear_combination hr

theorem publicBatchWrapper86_f8770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 15) = a (.wire 38 51) * a (.virt 7296) := by
  have c39435 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39436 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39437 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_3
  simp only [← c39435, ← c39436, ← c39437] at e_626_3
  have hr := e_626_3
  linear_combination hr

theorem publicBatchWrapper86_f8771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 19) = a (.wire 38 51) * a (.virt 7297) := by
  have c39438 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39439 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39440 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_4
  simp only [← c39438, ← c39439, ← c39440] at e_626_4
  have hr := e_626_4
  linear_combination hr

theorem publicBatchWrapper86_f8772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 23) = a (.wire 38 51) * a (.virt 7298) := by
  have c39441 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39442 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39443 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_5
  simp only [← c39441, ← c39442, ← c39443] at e_626_5
  have hr := e_626_5
  linear_combination hr

theorem publicBatchWrapper86_f8773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 27) = a (.wire 38 51) * a (.virt 7299) := by
  have c39444 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39445 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39446 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_6
  simp only [← c39444, ← c39445, ← c39446] at e_626_6
  have hr := e_626_6
  linear_combination hr

theorem publicBatchWrapper86_f8774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 31) = a (.wire 38 51) * a (.virt 7300) := by
  have c39447 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39448 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39449 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_7
  simp only [← c39447, ← c39448, ← c39449] at e_626_7
  have hr := e_626_7
  linear_combination hr

theorem publicBatchWrapper86_f8775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 35) = a (.wire 38 51) * a (.virt 7301) := by
  have c39450 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39451 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39452 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_8
  simp only [← c39450, ← c39451, ← c39452] at e_626_8
  have hr := e_626_8
  linear_combination hr

theorem publicBatchWrapper86_f8776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 39) = a (.wire 38 51) * a (.virt 7302) := by
  have c39453 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39454 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39455 := (publicBatchWrapper86_copies1232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_626_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_9
  simp only [← c39453, ← c39454, ← c39455] at e_626_9
  have hr := e_626_9
  linear_combination hr

theorem publicBatchWrapper86_f8777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 43) = a (.wire 38 51) * a (.virt 7303) := by
  have c39456 := (publicBatchWrapper86_copies1233 a h).1
  have c39457 := (publicBatchWrapper86_copies1233 a h).2.1
  have c39458 := (publicBatchWrapper86_copies1233 a h).2.2.1
  have e_626_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_10
  simp only [← c39456, ← c39457, ← c39458] at e_626_10
  have hr := e_626_10
  linear_combination hr

theorem publicBatchWrapper86_f8778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 47) = a (.wire 38 51) * a (.virt 7304) := by
  have c39459 := (publicBatchWrapper86_copies1233 a h).2.2.2.1
  have c39460 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.1
  have c39461 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.1
  have e_626_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_11
  simp only [← c39459, ← c39460, ← c39461] at e_626_11
  have hr := e_626_11
  linear_combination hr

theorem publicBatchWrapper86_f8779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 51) = a (.wire 38 51) * a (.virt 7305) := by
  have c39462 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.1
  have c39463 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.1
  have c39464 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.1
  have e_626_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_12
  simp only [← c39462, ← c39463, ← c39464] at e_626_12
  have hr := e_626_12
  linear_combination hr

theorem publicBatchWrapper86_f8780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 55) = a (.wire 38 51) * a (.virt 7306) := by
  have c39465 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.1
  have c39466 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39467 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_13
  simp only [← c39465, ← c39466, ← c39467] at e_626_13
  have hr := e_626_13
  linear_combination hr

theorem publicBatchWrapper86_f8781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 59) = a (.wire 38 51) * a (.virt 7307) := by
  have c39468 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39469 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39470 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_14
  simp only [← c39468, ← c39469, ← c39470] at e_626_14
  have hr := e_626_14
  linear_combination hr

theorem publicBatchWrapper86_f8782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 63) = a (.wire 38 51) * a (.virt 7308) := by
  have c39471 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39472 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39473 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_15
  simp only [← c39471, ← c39472, ← c39473] at e_626_15
  have hr := e_626_15
  linear_combination hr

theorem publicBatchWrapper86_f8783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 67) = a (.wire 38 51) * a (.virt 7309) := by
  have c39474 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39475 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39476 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_16
  simp only [← c39474, ← c39475, ← c39476] at e_626_16
  have hr := e_626_16
  linear_combination hr

theorem publicBatchWrapper86_f8784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 71) = a (.wire 38 51) * a (.virt 7310) := by
  have c39477 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39478 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39479 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_17
  simp only [← c39477, ← c39478, ← c39479] at e_626_17
  have hr := e_626_17
  linear_combination hr

theorem publicBatchWrapper86_f8785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 75) = a (.wire 38 51) * a (.virt 7311) := by
  have c39480 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39481 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39482 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_18
  simp only [← c39480, ← c39481, ← c39482] at e_626_18
  have hr := e_626_18
  linear_combination hr

theorem publicBatchWrapper86_f8786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 626 79) = a (.wire 38 51) * a (.virt 7312) := by
  have c39483 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39484 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39485 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_626_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row626 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_626_19
  simp only [← c39483, ← c39484, ← c39485] at e_626_19
  have hr := e_626_19
  linear_combination hr

theorem publicBatchWrapper86_f8787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 3) = a (.wire 38 51) * a (.virt 7313) := by
  have c39486 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39487 := (publicBatchWrapper86_copies1233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39488 := (publicBatchWrapper86_copies1234 a h).1
  have e_627_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_0
  simp only [← c39486, ← c39487, ← c39488] at e_627_0
  have hr := e_627_0
  linear_combination hr

theorem publicBatchWrapper86_f8788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 7) = a (.wire 38 51) * a (.virt 7314) := by
  have c39489 := (publicBatchWrapper86_copies1234 a h).2.1
  have c39490 := (publicBatchWrapper86_copies1234 a h).2.2.1
  have c39491 := (publicBatchWrapper86_copies1234 a h).2.2.2.1
  have e_627_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_1
  simp only [← c39489, ← c39490, ← c39491] at e_627_1
  have hr := e_627_1
  linear_combination hr

theorem publicBatchWrapper86_f8789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 11) = a (.wire 38 51) * a (.virt 7315) := by
  have c39492 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.1
  have c39493 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.1
  have c39494 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.1
  have e_627_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_2
  simp only [← c39492, ← c39493, ← c39494] at e_627_2
  have hr := e_627_2
  linear_combination hr

theorem publicBatchWrapper86_f8790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 15) = a (.wire 38 51) * a (.virt 7316) := by
  have c39495 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.1
  have c39496 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.1
  have c39497 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.1
  have e_627_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_3
  simp only [← c39495, ← c39496, ← c39497] at e_627_3
  have hr := e_627_3
  linear_combination hr

theorem publicBatchWrapper86_f8791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 19) = a (.wire 38 51) * a (.virt 7317) := by
  have c39498 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39499 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39500 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_4
  simp only [← c39498, ← c39499, ← c39500] at e_627_4
  have hr := e_627_4
  linear_combination hr

theorem publicBatchWrapper86_f8792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 23) = a (.wire 38 51) * a (.virt 7318) := by
  have c39501 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39502 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39503 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_5
  simp only [← c39501, ← c39502, ← c39503] at e_627_5
  have hr := e_627_5
  linear_combination hr

theorem publicBatchWrapper86_f8793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 27) = a (.wire 38 51) * a (.virt 7319) := by
  have c39504 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39505 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39506 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_6
  simp only [← c39504, ← c39505, ← c39506] at e_627_6
  have hr := e_627_6
  linear_combination hr

theorem publicBatchWrapper86_f8794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 31) = a (.wire 38 51) * a (.virt 7320) := by
  have c39507 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39508 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39509 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_7
  simp only [← c39507, ← c39508, ← c39509] at e_627_7
  have hr := e_627_7
  linear_combination hr

theorem publicBatchWrapper86_f8795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 35) = a (.wire 38 51) * a (.virt 7321) := by
  have c39510 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39511 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39512 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_8
  simp only [← c39510, ← c39511, ← c39512] at e_627_8
  have hr := e_627_8
  linear_combination hr

theorem publicBatchWrapper86_f8796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 39) = a (.wire 38 51) * a (.virt 7322) := by
  have c39513 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39514 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39515 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_9
  simp only [← c39513, ← c39514, ← c39515] at e_627_9
  have hr := e_627_9
  linear_combination hr

theorem publicBatchWrapper86_f8797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 43) = a (.wire 38 51) * a (.virt 7323) := by
  have c39516 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39517 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39518 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_10
  simp only [← c39516, ← c39517, ← c39518] at e_627_10
  have hr := e_627_10
  linear_combination hr

theorem publicBatchWrapper86_f8798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 47) = a (.wire 38 51) * a (.virt 7324) := by
  have c39519 := (publicBatchWrapper86_copies1234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39520 := (publicBatchWrapper86_copies1235 a h).1
  have c39521 := (publicBatchWrapper86_copies1235 a h).2.1
  have e_627_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_11
  simp only [← c39519, ← c39520, ← c39521] at e_627_11
  have hr := e_627_11
  linear_combination hr

theorem publicBatchWrapper86_f8799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 51) = a (.wire 38 51) * a (.virt 7325) := by
  have c39522 := (publicBatchWrapper86_copies1235 a h).2.2.1
  have c39523 := (publicBatchWrapper86_copies1235 a h).2.2.2.1
  have c39524 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.1
  have e_627_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_12
  simp only [← c39522, ← c39523, ← c39524] at e_627_12
  have hr := e_627_12
  linear_combination hr

theorem publicBatchWrapper86_f8800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 55) = a (.wire 38 51) * a (.virt 7326) := by
  have c39525 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.1
  have c39526 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.1
  have c39527 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.1
  have e_627_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_13
  simp only [← c39525, ← c39526, ← c39527] at e_627_13
  have hr := e_627_13
  linear_combination hr

theorem publicBatchWrapper86_f8801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 59) = a (.wire 38 51) * a (.virt 7327) := by
  have c39528 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.1
  have c39529 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.1
  have c39530 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_627_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_14
  simp only [← c39528, ← c39529, ← c39530] at e_627_14
  have hr := e_627_14
  linear_combination hr

theorem publicBatchWrapper86_f8802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 63) = a (.wire 38 51) * a (.virt 7328) := by
  have c39531 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39532 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39533 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_15
  simp only [← c39531, ← c39532, ← c39533] at e_627_15
  have hr := e_627_15
  linear_combination hr

theorem publicBatchWrapper86_f8803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 67) = a (.wire 38 51) * a (.virt 7329) := by
  have c39534 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39535 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39536 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_16
  simp only [← c39534, ← c39535, ← c39536] at e_627_16
  have hr := e_627_16
  linear_combination hr

theorem publicBatchWrapper86_f8804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 71) = a (.wire 38 51) * a (.virt 7330) := by
  have c39537 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39538 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39539 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_17
  simp only [← c39537, ← c39538, ← c39539] at e_627_17
  have hr := e_627_17
  linear_combination hr

theorem publicBatchWrapper86_f8805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 75) = a (.wire 38 51) * a (.virt 7331) := by
  have c39540 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39541 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39542 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_18
  simp only [← c39540, ← c39541, ← c39542] at e_627_18
  have hr := e_627_18
  linear_combination hr

theorem publicBatchWrapper86_f8806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 627 79) = a (.wire 38 51) * a (.virt 7332) := by
  have c39543 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39544 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39545 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_627_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row627 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_627_19
  simp only [← c39543, ← c39544, ← c39545] at e_627_19
  have hr := e_627_19
  linear_combination hr

theorem publicBatchWrapper86_f8807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 3) = a (.wire 38 51) * a (.virt 7333) := by
  have c39546 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39547 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39548 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_0
  simp only [← c39546, ← c39547, ← c39548] at e_628_0
  have hr := e_628_0
  linear_combination hr

theorem publicBatchWrapper86_f8808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 7) = a (.wire 38 51) * a (.virt 7334) := by
  have c39549 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39550 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39551 := (publicBatchWrapper86_copies1235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_628_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_1
  simp only [← c39549, ← c39550, ← c39551] at e_628_1
  have hr := e_628_1
  linear_combination hr

theorem publicBatchWrapper86_f8809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 11) = a (.wire 38 51) * a (.virt 7335) := by
  have c39552 := (publicBatchWrapper86_copies1236 a h).1
  have c39553 := (publicBatchWrapper86_copies1236 a h).2.1
  have c39554 := (publicBatchWrapper86_copies1236 a h).2.2.1
  have e_628_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_2
  simp only [← c39552, ← c39553, ← c39554] at e_628_2
  have hr := e_628_2
  linear_combination hr

theorem publicBatchWrapper86_f8810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 15) = a (.wire 38 51) * a (.virt 7336) := by
  have c39555 := (publicBatchWrapper86_copies1236 a h).2.2.2.1
  have c39556 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.1
  have c39557 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.1
  have e_628_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_3
  simp only [← c39555, ← c39556, ← c39557] at e_628_3
  have hr := e_628_3
  linear_combination hr

theorem publicBatchWrapper86_f8811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 19) = a (.wire 38 51) * a (.virt 7337) := by
  have c39558 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.1
  have c39559 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.1
  have c39560 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.1
  have e_628_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_4
  simp only [← c39558, ← c39559, ← c39560] at e_628_4
  have hr := e_628_4
  linear_combination hr

theorem publicBatchWrapper86_f8812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 23) = a (.wire 38 51) * a (.virt 7338) := by
  have c39561 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.1
  have c39562 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39563 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_5
  simp only [← c39561, ← c39562, ← c39563] at e_628_5
  have hr := e_628_5
  linear_combination hr

theorem publicBatchWrapper86_f8813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 27) = a (.wire 38 51) * a (.virt 7339) := by
  have c39564 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39565 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39566 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_6
  simp only [← c39564, ← c39565, ← c39566] at e_628_6
  have hr := e_628_6
  linear_combination hr

theorem publicBatchWrapper86_f8814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 31) = a (.wire 38 51) * a (.virt 7340) := by
  have c39567 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39568 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39569 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_7
  simp only [← c39567, ← c39568, ← c39569] at e_628_7
  have hr := e_628_7
  linear_combination hr

theorem publicBatchWrapper86_f8815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 35) = a (.wire 38 51) * a (.virt 7341) := by
  have c39570 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39571 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39572 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_8
  simp only [← c39570, ← c39571, ← c39572] at e_628_8
  have hr := e_628_8
  linear_combination hr

theorem publicBatchWrapper86_f8816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 39) = a (.wire 38 51) * a (.virt 7342) := by
  have c39573 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39574 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39575 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_9
  simp only [← c39573, ← c39574, ← c39575] at e_628_9
  have hr := e_628_9
  linear_combination hr

theorem publicBatchWrapper86_f8817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 43) = a (.wire 38 51) * a (.virt 7343) := by
  have c39576 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39577 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39578 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_10
  simp only [← c39576, ← c39577, ← c39578] at e_628_10
  have hr := e_628_10
  linear_combination hr

theorem publicBatchWrapper86_f8818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 47) = a (.wire 38 51) * a (.virt 7344) := by
  have c39579 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39580 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39581 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_11
  simp only [← c39579, ← c39580, ← c39581] at e_628_11
  have hr := e_628_11
  linear_combination hr

theorem publicBatchWrapper86_f8819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 51) = a (.wire 38 51) * a (.virt 7345) := by
  have c39582 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39583 := (publicBatchWrapper86_copies1236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39584 := (publicBatchWrapper86_copies1237 a h).1
  have e_628_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_12
  simp only [← c39582, ← c39583, ← c39584] at e_628_12
  have hr := e_628_12
  linear_combination hr

theorem publicBatchWrapper86_f8820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 55) = a (.wire 38 51) * a (.virt 7346) := by
  have c39585 := (publicBatchWrapper86_copies1237 a h).2.1
  have c39586 := (publicBatchWrapper86_copies1237 a h).2.2.1
  have c39587 := (publicBatchWrapper86_copies1237 a h).2.2.2.1
  have e_628_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_13
  simp only [← c39585, ← c39586, ← c39587] at e_628_13
  have hr := e_628_13
  linear_combination hr

theorem publicBatchWrapper86_f8821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 59) = a (.wire 38 51) * a (.virt 7347) := by
  have c39588 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.1
  have c39589 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.1
  have c39590 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.1
  have e_628_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_14
  simp only [← c39588, ← c39589, ← c39590] at e_628_14
  have hr := e_628_14
  linear_combination hr

theorem publicBatchWrapper86_f8822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 63) = a (.wire 38 51) * a (.virt 7348) := by
  have c39591 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.1
  have c39592 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.1
  have c39593 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.1
  have e_628_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_15
  simp only [← c39591, ← c39592, ← c39593] at e_628_15
  have hr := e_628_15
  linear_combination hr

theorem publicBatchWrapper86_f8823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 67) = a (.wire 38 51) * a (.virt 7349) := by
  have c39594 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39595 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39596 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_16
  simp only [← c39594, ← c39595, ← c39596] at e_628_16
  have hr := e_628_16
  linear_combination hr

theorem publicBatchWrapper86_f8824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 71) = a (.wire 38 51) * a (.virt 7350) := by
  have c39597 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39598 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39599 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_17
  simp only [← c39597, ← c39598, ← c39599] at e_628_17
  have hr := e_628_17
  linear_combination hr

theorem publicBatchWrapper86_f8825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 75) = a (.wire 38 51) * a (.virt 7351) := by
  have c39600 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39601 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39602 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_18
  simp only [← c39600, ← c39601, ← c39602] at e_628_18
  have hr := e_628_18
  linear_combination hr

end Plonky2Spec.Generated
